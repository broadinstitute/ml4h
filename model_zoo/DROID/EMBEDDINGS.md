# Foundation-model embeddings for DROID echo clips

Seven embedding pipelines run over the same LMDB echo clips, wide file and splits as
`echo_supervised_inference_recipe.py`. Each writes one fixed-length vector per clip:

| model | script | embedding | clip (frames × stride) | input | framework |
|---|---|---:|---|---|---|
| Plain MoViNet-A2 (Kinetics-600, not echo-tuned) | `movinet_embeddings/movinet_embedding_inference.py` | 640 | 16 × 4 | 224, [0, 1] | TensorFlow (XLA, float16) |
| Image ViT on one frame: DINOv3 ViT-B/16 (default), DINOv2 ViT-B/14, CLIP ViT-B/16, or any timm model | `image_vit_embeddings/image_vit_embedding_inference.py` | 768 (CLIP 512) | 1 frame | 224 | PyTorch |
| V-JEPA 2.1 ViT-B/16 (or ViT-L) | `vjepa_embeddings/vjepa_embedding_inference.py` | 768 (1024) | 16 × 2 | 224 | PyTorch |
| VideoPrism v1 base (or large) | `videoprism_embeddings/videoprism_embedding_inference.py` | 768 (1024) | 16 × 2 | 216, [0, 1] | JAX |
| EchoPrime video encoder | `echoprime_embeddings/echoprime_embedding_inference.py` | 512 | 16 × 2 | 224, 10% crop | PyTorch |
| PanEcho backbone | `panecho_embeddings/panecho_embedding_inference.py` | 768 | 16 × 1 | 224, 6.25% crop | PyTorch |
| EchoCLIP (or EchoCLIP-R), frames averaged | `echoclip_embeddings/echoclip_embedding_inference.py` | 512 | 16 × 2 | 224, 10% crop | PyTorch |

Each model's own size is used; none of them is exactly 512 except EchoPrime, EchoCLIP and CLIP.
Projecting to a common size (PCA, or a learned layer downstream) is left to the analysis.
Preprocessing follows each model's own release (crop, mean/std, frame stride), which the script
docstrings describe, except resolution: every model runs at the LMDB's 224 x 224, or for
VideoPrism at 216, the largest multiple of its 18-pixel patch not above 224, rather than
upsampling the frames to its training size. Upsampling adds no detail, but makes each patch
cover the same fraction of the image as in training, at several times the compute
(`--resolution 384` for V-JEPA 2.1, `--resolution 288` for VideoPrism, `--resolution 256` for
DINOv3); which is better for echo is worth checking on a downstream task. EchoPrime, EchoCLIP
and PanEcho still crop a border (`--crop_zoom`) and resize back to 224, as their authors do.
Every default can be overridden (`--n_input_frames`, `--skip_modulo`, `--crop_zoom`,
`--resolution`, ...). Run any script with `--help`.

## Running

Everything runs in the `droid-embeddings` image ([docker/droid-embeddings](../../docker/droid-embeddings/README.md)),
from this directory:

```bash
python echoprime_embeddings/echoprime_embedding_inference.py \
    --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json \
    -v A4C -v A2C -v PLAX \
    --output_dir OUT --batch_size 32
```

- `--splits_file` selects patients exactly as the recipe does (an LMDB folder named `*trainvalid*`
  gives training + validation + internal test patients, any other gives `patient_test`). Without it,
  every clip in the wide file is embedded. `-v/-d/-q/-c` filter on predicted view, doppler,
  quality and canonical class (default: no filter).
- `--split_idx`/`--n_splits` divide the clips; on a multi-GPU host split *k* uses GPU *k* modulo
  the GPU count, so splits can run side by side.
- Weights download on first use into `$TORCH_HOME` / `$HF_HOME` (`/cache/...` in the image: mount
  a host folder there). `--random_weights` skips them, to test the pipeline.

Outputs go to `OUT/embeddings_<model>_<views>_<lmdb>_<splits>_<start frame>/`:

| file | contents |
|---|---|
| `embedding_<split>.pq` | `sample_id`, `embedding_0` ... `embedding_<D-1>` (float32): one row per clip |
| `skipped_<split>.csv` | clips whose video could not be read, with the error |
| `embedding_info_<split>.json` | model, weights, preprocessing, precision, versions, arguments, throughput |
| `embedding_<split>.log` | everything the run printed |
| `wide_df_selected.csv` | the wide-file rows left after the filters |

## How the pipeline is shared

`embedding_pipeline.py` does everything that does not depend on the model, reusing the recipe's
code: sample selection and the Parquet writer (`inference_common.py`, which the recipe now uses
too), the parallel loader (`data_descriptions/echo_dataset.make_inference_dataset`: JPEGs decoded
in the tf.data graph, uint8 grayscale batches, unreadable clips skipped), and logging
(`run_logging.py`). A model script only defines an *embedder*, which turns a uint8 batch
`(B, T, 224, 224, 1)` into `(B, D)`. PyTorch embedders use `torch_embedding.py`: the batch is
copied to the GPU from pinned memory, then scaled, cropped, resized, tiled to RGB and normalised
there, and the model runs under float16 autocast. The loop keeps one batch on the GPU while the
next is loaded, and pads a final partial batch so compiled models (XLA, JAX) see one shape.

In the PyTorch and JAX scripts TensorFlow only runs the loader, on the CPU: `configure_devices`
hides the GPU from it.

## Testing, batch size and GPU utilisation

`benchmark_embeddings.py` tests every pipeline end to end on synthetic clips and measures, per
model and batch size: the loader alone, the model alone (the GPU's ceiling), and the real script
end to end, with nvidia-smi GPU utilisation, peak GPU memory and the fraction of time the
inference loop waited for the loader. It steps up the batch size until one runs out of memory,
checks the outputs (row count, dimension, finite, consistent across batch sizes, float16 against
float32), and prints the largest batch that fits, the fastest batch size and the bottleneck. On
the T4:

```bash
python make_synthetic_inference_data.py --output /data/droid-synth --studies 128 --views 8
python benchmark_embeddings.py --data_dir /data/droid-synth --output /data/emb-bench
```

Reading the bottleneck column: *GPU-bound* means the loader keeps up and a faster GPU (or float16,
smaller inputs) is the lever; *loader-bound* means the GPU waits on data: add CPUs or
`--loader_workers`, or for the single-frame models, which read one JPEG per clip, expect the GPU to
outrun the loader. Synthetic clips are in the page cache, so this measures decode, not disk: on
real LMDBs, cold reads can be slower still.

`test_embedding_pipeline.py` checks the shared pipeline on the CPU with dummy models
(`TF_USE_LEGACY_KERAS=1 python -m pytest -q test_embedding_pipeline.py`).

## Licenses of the weights

The scripts download the weights; none are stored in this repository. MoViNet, V-JEPA 2.1
(MIT) and VideoPrism (Apache 2.0 code; see its model card for the weights) are open. DINOv3 is
under Meta's DINOv3 license. EchoPrime's code and weights (Cedars-Sinai academic license) and
PanEcho's weights (CC BY-NC-SA 4.0) are for non-commercial research. EchoCLIP's code is under the
Cedars-Sinai academic license and its model card says MIT. PanEcho's and V-JEPA's model code is
used from their own repositories (cloned at pinned commits in the image), not copied here.
