# DROID embeddings Docker image

One image runs all seven foundation-model embedding pipelines in `model_zoo/DROID/*_embeddings`
(see [model_zoo/DROID/EMBEDDINGS.md](../../model_zoo/DROID/EMBEDDINGS.md)), plus the DROID
loader they share:

| framework | CUDA | used by |
|---|---|---|
| TensorFlow 2.19 + tf-models-official | 12 (pip wheels) | the video loader; plain MoViNet |
| PyTorch 2.16, timm, open_clip | 13 (pip wheels) | image ViTs, V-JEPA 2.1, EchoPrime, PanEcho, EchoCLIP |
| JAX 0.10 + Flax | 13 (pip wheels) | VideoPrism |

**The host's NVIDIA driver must be 580 or newer** (CUDA 13), as on the T4 inference VM. The image
holds every CUDA library; the host provides only the driver (NVIDIA container toolkit).

## Build

From the repository root:

```bash
docker build -f docker/droid-embeddings/Dockerfile -t droid-embeddings:latest .
```

The build fails rather than the first GPU job if a framework does not import, PyTorch lacks the
T4's `sm_75` kernels, or the cuDNN layout below is wrong. Only `model_zoo/DROID` and
`model_zoo/DROID-MVP` (the MoViNet checkpoint) are copied in.

## Run

```bash
docker run --gpus all --rm -it \
    -v /data:/data \
    -v /data/model_cache:/cache \
    droid-embeddings:latest \
    python benchmark_embeddings.py --data_dir /data/droid-synth --output /data/emb-bench
```

The working directory is `/ml4h/model_zoo/DROID`. Weights download on first use into `/cache`
(`TORCH_HOME=/cache/torch`, `HF_HOME=/cache/huggingface`): mount a host folder there so each is
downloaded once. Add `-v $PWD:/ml4h` to run a checkout's code without rebuilding.
Downloads come from `huggingface.co` (with its Xet/LFS CDNs), `dl.fbaipublicfiles.com` and
GitHub releases. Without network access, copy a populated cache folder.

## Why it is put together this way

- **Not built on the ml4h base image.** That image pins NumPy 1.26, and JAX's CUDA 13 builds need
  NumPy 2. TensorFlow 2.19 accepts NumPy 2.1, so everything runs on NumPy 2.1.3.
- **CUDA 12 for TensorFlow, CUDA 13 for PyTorch/JAX, side by side.** TensorFlow 2.19 is built for
  CUDA 12, and current PyTorch and JAX for CUDA 13. Most CUDA 13 wheels install under
  `nvidia/cu13/`, apart from the CUDA 12 ones, but both cuDNN wheels install `nvidia/cudnn/lib/libcudnn.so.9`
  (NCCL likewise). The lock therefore leaves out the CUDA 12 cuDNN and NCCL, and the Dockerfile
  installs TensorFlow's cuDNN 9.3 separately as `nvidia/cudnn_cu12`. `model_zoo/DROID/tensorflow_cudnn.py`
  loads it in processes where TensorFlow uses the GPU (MoViNet), before TensorFlow opens cuDNN.
  Single-GPU TensorFlow does not use NCCL. PyTorch and JAX find their CUDA 13 cuDNN as usual.
- **Model code from pinned commits.** VideoPrism is pip-installed from git (`--no-deps`: it asks
  for `tensorflow-cpu`). V-JEPA 2.1 and PanEcho are cloned to `/opt/vjepa2` and `/opt/PanEcho`
  (`VJEPA2_REPO`, `PANECHO_REPO`); their scripts import the model code from there.

The DROID training and inference recipes keep using [docker/droid](../droid/README.md); this image
is for the embedding pipelines. MoViNet embeddings also run in the docker/droid image if needed.

## Updating the pins

`requirements.in` lists the top-level packages; `requirements.lock.txt` pins all of them for
Python 3.11 on x86_64 Linux. After editing `requirements.in`, regenerate the lock with the command
at its top (`uv pip compile ...`, run from the repository root), keeping the two
`--no-emit-package` options. Then rebuild, which re-runs the import checks, and run
`benchmark_embeddings.py` on the GPU.
