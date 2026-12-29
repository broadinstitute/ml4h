# syntax=docker/dockerfile:1
# One image for all seven DROID foundation-model embedding pipelines (model_zoo/DROID/*_embeddings):
#   TensorFlow 2.19 on CUDA 12   DROID's video loader, plain MoViNet
#   PyTorch 2.16 on CUDA 13      image ViTs (DINOv3/DINOv2/CLIP), V-JEPA 2.1, EchoPrime, PanEcho, EchoCLIP
#   JAX 0.10 on CUDA 13          VideoPrism
# Every CUDA library comes from pip wheels; the host supplies only the NVIDIA driver, which must be
# >= 580 for CUDA 13 (nvidia-smi's top line). Built from a plain Python image rather than the ml4h
# base: that base pins NumPy 1.26 and JAX's CUDA 13 builds need NumPy 2.
FROM python:3.11-slim-bookworm

LABEL maintainer="Broad Institute ML4H"
LABEL org.opencontainers.image.description="DROID foundation-model embedding pipelines (TensorFlow + PyTorch + JAX)"

# git: the pinned model repositories below and ml4ht.
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# TF_USE_LEGACY_KERAS: DROID uses the legacy tf.keras stack (MoViNet via tf-models-official).
# NVIDIA_*: the NVIDIA container runtime mounts the driver (compute) and nvidia-smi (utility).
# TORCH_HOME/HF_HOME: downloaded weights; mount a host directory on /cache to keep them between runs.
# PANECHO_REPO/VJEPA2_REPO: the model code checkouts made below.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_USE_LEGACY_KERAS=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/huggingface \
    PANECHO_REPO=/opt/PanEcho \
    VJEPA2_REPO=/opt/vjepa2

# Every Python package, pinned (see requirements.in for the top-level list and how to regenerate).
# --no-deps installs exactly these versions.
COPY docker/droid-embeddings/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-deps -r /tmp/requirements.lock.txt

# TensorFlow's CUDA 12 cuDNN. The CUDA 12 and CUDA 13 cuDNN wheels both install into
# site-packages/nvidia/cudnn, so the lock leaves the CUDA 12 one out (and NCCL, which single-GPU
# TensorFlow does not load) and it goes to nvidia/cudnn_cu12 instead. Its libraries find each other
# and cuBLAS through relative paths, which still hold there. model_zoo/DROID/tensorflow_cudnn.py
# loads it in processes where TensorFlow uses the GPU (MoViNet).
RUN SITE="$(python -c 'import site; print(site.getsitepackages()[0])')" \
    && pip install --no-deps --target /tmp/cudnn-cu12 nvidia-cudnn-cu12==9.3.0.75 \
    && mv /tmp/cudnn-cu12/nvidia/cudnn "$SITE/nvidia/cudnn_cu12" \
    && rm -rf /tmp/cudnn-cu12

# Model code used from its own repositories at pinned commits (not copied into ml4h: PanEcho is
# AGPL-3.0). VideoPrism's requirements are in the lock (it lists tensorflow-cpu, hence --no-deps).
ARG VIDEOPRISM_COMMIT=2914d9ad355027d71627db14aa021646efeeaf9b
ARG VJEPA2_COMMIT=204698b45b3712590f06245fbfba32d3be539812
ARG PANECHO_COMMIT=836c46ef6bc4eace50b7dc36704ecef2d33affde
RUN pip install --no-deps "git+https://github.com/google-deepmind/videoprism.git@${VIDEOPRISM_COMMIT}" \
    && for spec in "facebookresearch/vjepa2 ${VJEPA2_COMMIT} /opt/vjepa2" "CarDS-Yale/PanEcho ${PANECHO_COMMIT} /opt/PanEcho"; do \
         set -- $spec; \
         git init -q "$3" && git -C "$3" fetch -q --depth 1 "https://github.com/$1.git" "$2" \
         && git -C "$3" checkout -q FETCH_HEAD && rm -rf "$3/.git" || exit 1; \
       done

# Fail the build, rather than the first GPU job, if a framework is missing, built for the wrong
# CUDA, lacks the T4's architecture (sm_75), or the cuDNN layout above is wrong. No GPU is needed.
RUN python - <<'EOF'
import os, site
import tensorflow as tf, tf_keras, torch, torchvision, timm, open_clip, jax, flax, av, lmdb, ml4ht
from official.projects.movinet.modeling import movinet
from videoprism import models as vp
build = tf.sysconfig.get_build_info()
assert build.get('is_cuda_build') and build['cuda_version'].startswith('12'), f'TensorFlow is not a CUDA 12 build: {build}'
assert torch.version.cuda.startswith('13'), torch.version.cuda
arch = torch._C._cuda_getArchFlags()
assert 'sm_75' in arch.split(), f'PyTorch {torch.__version__} has no T4 (sm_75) kernels: {arch}'
nvidia = os.path.join(site.getsitepackages()[0], 'nvidia')
version = lambda d: open(os.path.join(nvidia, d, 'include', 'cudnn_version.h')).read()
assert '#define CUDNN_MINOR 3' in version('cudnn_cu12'), 'TensorFlow cuDNN is not 9.3'
assert os.path.isfile(os.path.join(nvidia, 'cudnn', 'lib', 'libcudnn.so.9'))
for repo, path in (('vjepa2', '/opt/vjepa2/app/vjepa_2_1/models/vision_transformer.py'),
                   ('PanEcho', '/opt/PanEcho/src/models.py')):
    assert os.path.isfile(path), f'{repo} checkout is missing {path}'
print('TensorFlow', tf.__version__, 'CUDA', build['cuda_version'], 'cuDNN', build['cudnn_version'])
print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'archs', arch)
print('JAX', jax.__version__, 'timm', timm.__version__, 'open_clip', open_clip.__version__)
EOF

# The DROID code and the MoViNet / DROID-MVP checkpoints, last so code changes don't invalidate the
# layers above. Mount a checkout over /ml4h to run edited code without rebuilding.
COPY model_zoo/DROID /ml4h/model_zoo/DROID
COPY model_zoo/DROID-MVP /ml4h/model_zoo/DROID-MVP
WORKDIR /ml4h/model_zoo/DROID
