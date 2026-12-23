# DROID training/inference speed-up: to-do list

Working list for the `maa-droid-optimization` branch. Tick items off as they land and
note measured results next to them. Numbers quoted under "why" come from synthetic
224×224 MJPEG AVIs on a 14-core ARM sandbox (no GPU): ratios should carry over,
absolute numbers will not.

## 0. Baseline on the GPU VM (do first; decides what matters)

- [x] Confirm past training/inference runs actually used the GPU. The V100 VM had no
      NVIDIA driver installed, so they may have run on CPU. Check a past run's startup log
      for the GPUs TensorFlow found. Assumed yes: past runs weren't on the V100 VM and
      trained at a reasonable rate.
- [x] Run `benchmark_inference.py` on the T4 (old vs fast recipe): see step 1.
- [x] Fix CUDA libraries in the image. `droid-tf-2-19` has the system cuDNN 9.18.1 (from
      the unpinned `apt-get install cudnn` in `docker/vm_boot_images/config/ubuntu.sh`),
      which can't find a matching cuBLASLt, so every convolution crashes. Workaround on the
      VM: a derived image that adds `tensorflow[and-cuda]==2.19.0` and puts the pip cuDNN and
      cuBLAS folders on `LD_LIBRARY_PATH`. Permanent fix belongs in the repo Dockerfiles.
      Fixed in `docker/droid/Dockerfile` (`ba6a9b6a`). Verified on the T4 with
      `droid-tf-2-19:rebuilt`: `benchmark_inference.py` ran on the GPU without crashing,
      512 synthetic clips, 9.8 clips/s, GPU util 45%. Not yet compared with the 18.0 clips/s
      above, which used 1,600 clips: rerun with `--studies 200 --views 8` before replacing
      `:latest` in Artifact Registry.
- [ ] Run `benchmark_dataloader.py` in the container on the real LMDBs, workers 2/4/8,
      with a sample larger than host RAM (cold reads). Record clips/s.
- [ ] During a real training run, watch `iostat -x 1` and `top`:
      high disk await + idle CPUs means I/O-bound; about one busy core means GIL-bound.
- [ ] Check the TensorBoard profile already captured at batches 20–30
      (`model_descriptions/echo.py`): time in `IteratorGetNext` vs device compute.
- [ ] Confirm `tf.io.decode_jpeg` decodes packets from a few production AVIs
      (some MJPEG writers omit Huffman tables). Needed before step 2.

## 1. Inference: compiled model call + buffered Parquet writes

Files: `echo_supervised_inference_recipe.py`, `benchmark_inference.py`,
`make_synthetic_inference_data.py`.

Cause of the slowdown: commit `9029cba3` ("Stream DROID inference predictions") replaced
`model.predict` (compiled graph) with eager per-batch `model(images)` calls.

Result on a T4 (1,600 synthetic clips, batch 16, 4 loader workers, embeddings on, warm
page cache): eager 0.6 clips/s with GPU util 3%; compiled 18.0 clips/s with GPU util 69%
(about 30x). Outputs identical (PASS). A second eager run was just as slow, so not a warm-up effect.

- [x] Wrap the forward pass in one `tf.function` (was eager, op by op from Python).
- [x] Buffer Parquet rows (`--write_rows`, default 4096) instead of one row group per batch.
- [x] Synthetic dataset + DROID-MVP run directory generator.
- [x] Benchmark script; outputs identical to the old recipe locally (CPU only).
- [x] Benchmark on the T4 and record the speedup here.
- [x] Fold the changes into `echo_supervised_inference_recipe.py` and delete the `_fast` copy.
- [ ] Optional: spread consecutive IDs across studies so loader workers don't queue
      on the same study's LMDB lock (inference IDs are sorted, so neighbours share a study).

## 1b. Inference: XLA and float16 encoder

GPU utilisation with the compiled model on the T4 is now 70–98%, so the forward pass is the
main limit. Variants: `echo_supervised_inference_recipe_xla.py` (`jit_compile=True`) and
`echo_supervised_inference_recipe_mixed_precision.py` (MoViNet encoder under `mixed_float16`,
heads float32). Compare with `benchmark_inference_variants.py`. Whichever helps gets folded into
`echo_supervised_inference_recipe.py` as the default (no flag), and the copies are deleted.

- [x] Both variants written; outputs checked against the baseline on CPU (12 clips): XLA max diff
      1.8e-06, float16 max diff 4e-04 on probabilities and 9e-04 on embeddings, no label changes.
- [x] float16 needs MoViNet's `GlobalAveragePool3D` to sum in float32: its float16 sum over
      frames × pixels overflows to inf and every output becomes NaN. Patched in the variant;
      the patch has to come along if float16 is folded in.
- [ ] Run `benchmark_inference_variants.py` on the T4 (1,600 clips) and record speedups here.
- [x] Combined variant `echo_supervised_inference_recipe_xla_mixed_precision.py` (XLA + float16),
      included in `benchmark_inference_variants.py`. The CPU check of float16 above already ran
      it compiled with XLA, so the combination's outputs were the ones checked.
- [ ] Fold the helpful ones into the recipe.

## 2. Dataloader: decode JPEGs in the tf.data graph, keep clips uint8 grayscale

GPU utilisation is 69% with the compiled model, so the loader is now the next limit.

Why: PyAV decode runs under the GIL and stops scaling at about 4 threads (231 clips/s,
then 89 at 8 threads). Graph `tf.io.decode_jpeg(channels=1)` scaled to 1,230 clips/s at
8 threads. The videos are grayscale stored as RGB (Y plane identical to R), and float32
RGB is 12× the bytes of uint8 gray (294 MB vs 24 MB per batch of 16).

Files: `data_descriptions/video_io.py`, `data_descriptions/echo.py`,
`data_descriptions/echo_dataset.py`.

- [ ] Python step returns only the selected frames' JPEG packet bytes (`tf.string`
      vector), keeping the existing frame-index logic (random start, stride, cyclic padding).
- [ ] Decode with `tf.io.decode_jpeg(channels=1)` in a parallel `map`; batch as uint8 `(B, T, H, W)`.
- [ ] Fallback to the current PyAV path for non-MJPEG / non-AVI files.
- [ ] Cast, scale to [0, 1] and tile to 3 channels on the GPU (first layer of the model
      or a small `tf.function` before it), for both training and inference.
- [ ] Tests: frame selection matches the current decoder; pixels within ±1 level.
- [ ] Benchmark loader alone and end to end; record here.
- [ ] Note for users: predictions will not be bit-identical to earlier runs (±1 level).
- Quick interim option if needed: keep PyAV but return the Y plane as uint8
  (about 2× per thread; still collapses past 4 threads).

## 3. Augmentations on the GPU, per batch

Why: transforms run eagerly per clip inside `py_function` (`echo.py:75-77`), holding the
GIL and producing another float32 copy.

- [ ] Rewrite `data_descriptions/transforms.py` to operate on a batch `(B, T, H, W, C)`
      with per-clip parameters, inside a `tf.function` on the GPU.
- [ ] Keep the same distributions and the shared-across-frames behaviour; extend
      `test_transforms.py` to cover the batched versions.

## 4. tf.data pipeline settings

- [ ] Training: `deterministic=False` so one slow read doesn't stall the batch
      (validation/inference stay deterministic).
- [ ] Prefetch more than one batch once batches are uint8 (cheap at 24 MB).
- [ ] Re-tune `--loader_workers` after step 2; consider re-enabling autotune.

## 5. Training

- [ ] Mixed precision (`mixed_float16`) with float32 output heads; T4 and V100 both
      have tensor cores. Measure speed and check metrics are unchanged.
      Variants `echo_supervised_training_recipe_{xla,mixed_precision,xla_mixed_precision}.py`
      (float16 adds a `LossScaleOptimizer`) and `benchmark_training_variants.py`, which trains each
      for 2 epochs on the synthetic data with random labels and reports clips/s, GPU util,
      memory bandwidth and GPU memory. Ran on CPU (48 clips, 8 frames): baseline, XLA and
      XLA + float16 all train, last-epoch losses 1.54 / 1.52 / 1.54. float16 without XLA has no
      CPU kernel, so it is first tested on the T4.
- [ ] Run `benchmark_training_variants.py` on the T4 and record speedups and memory here.
      If float16 fits a larger batch, try `--batch_size 32`.
- [ ] `--fine_tune` (frozen backbone): option to compute embeddings once and train
      heads on the cache (trade-off: no random start frames or augmentation).
- [ ] `SurvivalMetricsCallback` repeats the whole validation set every 5 epochs, and
      `--run_validation_inference` does it again at the end: reuse predictions or make
      them cheaper.

## 6. Storage (only if step 0 shows cold reads dominate)

Warm-cache read + demux is about 5% of clip time, so this is last.

- [ ] Increase block-device readahead on the persistent disk.
- [ ] Stage the working set on a local SSD.
- [ ] Repack into a few large shards with a per-frame index, so a clip reads only its frames.
