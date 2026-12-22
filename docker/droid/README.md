# DROID Docker

This image layers the DROID model zoo code on top of the official `ml4h`
TensorFlow 2.19 image instead of using the legacy `alalusim/droid` container.

## Build

From the repository root:

```commandline
docker build \
  -f docker/droid/Dockerfile \
  -t ml4h-droid:tf2.19 \
  .
```

To build from a different official `ml4h` base tag, override `BASE_IMAGE`:

```commandline
docker build \
  -f docker/droid/Dockerfile \
  --build-arg BASE_IMAGE=ghcr.io/broadinstitute/ml4h:tf2.19-latest-cpu \
  -t ml4h-droid:tf2.19-cpu \
  .
```

## Python packages and CUDA libraries

`requirements.lock.txt` pins every Python package to the versions of a known-working
DROID image and is installed with `pip install --no-deps`, so rebuilds don't drift. It also
adds `scikit-survival`, which the survival AUC metric needs; that requires
`scikit-learn==1.7.2`, because releases supporting scikit-learn 1.8 need NumPy 2. Its
`nvidia-*` wheels are the CUDA 12.5 / cuDNN 9.3 libraries TensorFlow 2.19 is built against.
`torch==2.2.2` (from the ml4h base) pins older CUDA wheels, so `pip check` reports a conflict
for torch; DROID does not use PyTorch.

The ml4h base image's unpinned `apt-get install cudnn` now installs cuDNN 9 for CUDA 13,
which makes every TensorFlow convolution abort ("Cannot load symbol cublasLtGetVersion").
The Dockerfile removes those packages and puts the pip cuDNN and cuBLAS first on
`LD_LIBRARY_PATH`. The build fails if a system cuDNN 9 remains or DROID's imports break.

To update the pins, run `pip list --format=freeze` in a working container and replace the
package lines in `requirements.lock.txt` (leave out `pip` and Ubuntu's apt-installed packages
such as `python-apt`, `PyGObject` and `dbus-python`).

## Run

The image contains the `ml4h` checkout at `/ml4h` and sets
`TF_USE_LEGACY_KERAS=1` so DROID continues to run against the legacy
`tf.keras` stack required by the MoViNet dependencies in TensorFlow 2.19.

```commandline
docker run -it --rm -v {PATH_TO_CLONED_ML4H}:/ml4h ml4h-droid:tf2.19 /bin/bash
```

Example inference:

```commandline
cd /ml4h/model_zoo/DROID-MVP
python droid_mvp_inference.py
```
