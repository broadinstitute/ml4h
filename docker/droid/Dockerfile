ARG BASE_IMAGE=ghcr.io/broadinstitute/ml4h:tf2.19-latest-gpu
FROM ${BASE_IMAGE}

LABEL maintainer="Broad Institute ML4H"
LABEL org.opencontainers.image.description="DROID runtime layered on top of the official ml4h TensorFlow 2.19 image"

# TensorFlow 2.19 defaults to Keras 3. DROID relies on tf.keras-era behavior
# through tf-models-official, so keep the runtime on the legacy tf.keras stack.
ENV TF_USE_LEGACY_KERAS=1
ENV PYTHONPATH=/ml4h
WORKDIR /ml4h

# The ml4h base image runs an unpinned `apt-get install cudnn`, which now resolves to
# cuDNN 9 built for CUDA 13 (cudnn9-cuda-13). TensorFlow 2.19 is built for CUDA 12; when it
# loads that cuDNN, every convolution aborts with "Cannot load symbol cublasLtGetVersion".
# Remove it so TensorFlow uses the CUDA 12 cuDNN 9.3 pip wheel installed below.
RUN pkgs="$(dpkg-query -W -f='${Package} ${Status}\n' 2>/dev/null | awk '$NF == "installed" && \
        ($1 == "cudnn" || $1 == "cudnn9" || $1 == "libcudnn9-samples" || ($1 ~ /cudnn/ && $1 ~ /-cuda-13/)) {print $1}')" \
    && if [ -n "$pkgs" ]; then echo "Removing $pkgs" && apt-get remove -y $pkgs; fi

# Exact Python package versions of the working DROID image, including the CUDA 12 wheels
# TensorFlow 2.19 is built against (tensorflow[and-cuda]==2.19.0). --no-deps keeps these
# versions as listed: torch 2.2.2 pins older CUDA wheels, so the resolver would refuse them.
COPY docker/droid/requirements.lock.txt /tmp/droid-requirements.lock.txt
RUN pip install --no-cache-dir --no-deps -r /tmp/droid-requirements.lock.txt

# Load the pip cuDNN and cuBLAS ahead of any system copies.
ENV NVIDIA_PIP_LIBS=/usr/local/lib/python3.11/dist-packages/nvidia
ENV LD_LIBRARY_PATH=${NVIDIA_PIP_LIBS}/cudnn/lib:${NVIDIA_PIP_LIBS}/cublas/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

# Fail the build, rather than the first GPU job, if the CUDA libraries or DROID's imports are wrong.
RUN test -f ${NVIDIA_PIP_LIBS}/cudnn/lib/libcudnn.so.9 \
    && test -f ${NVIDIA_PIP_LIBS}/cublas/lib/libcublasLt.so.12 \
    && if ls /usr/lib/x86_64-linux-gnu/libcudnn.so.9* >/dev/null 2>&1; then \
         echo "A system cuDNN 9 is still installed" && exit 1; fi \
    && python -c "import tensorflow as tf, tf_keras, av, lmdb, ml4ht, sksurv.metrics; \
from official.projects.movinet.modeling import movinet; \
build = tf.sysconfig.get_build_info(); \
print('TensorFlow', tf.__version__, 'CUDA', build['cuda_version'], 'cuDNN', build['cudnn_version'])"

# Copy the repo in last so code changes don't invalidate the layers above.
COPY . /ml4h
