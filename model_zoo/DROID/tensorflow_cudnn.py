"""Give TensorFlow its CUDA 12 cuDNN in the droid-embeddings image, which also holds PyTorch's
and JAX's CUDA 13 cuDNN.

Both cuDNN wheels install ``nvidia/cudnn/lib/libcudnn.so.9``, so only one can live there: the
image keeps the CUDA 13 build there (PyTorch, JAX) and moves TensorFlow 2.19's (CUDA 12, 9.3) to
``nvidia/cudnn_cu12/lib``. ``preload()`` loads that copy by full path; when TensorFlow later opens
``libcudnn.so.9`` by name, the dynamic linker returns the library already loaded, whose
sub-libraries resolve next to it (``$ORIGIN``). Call it before TensorFlow first uses the GPU, and
only in processes where TensorFlow runs on the GPU: PyTorch or JAX in the same process need the
CUDA 13 build. Outside that image (no ``cudnn_cu12`` directory) it does nothing.
"""

import ctypes
import os
import sys

_loaded = None


def cudnn_cu12_dir():
    for entry in sys.path:
        candidate = os.path.join(entry, 'nvidia', 'cudnn_cu12', 'lib')
        if os.path.isfile(os.path.join(candidate, 'libcudnn.so.9')):
            return candidate
    return None


def preload():
    """Load the CUDA 12 cuDNN if the image provides one; return its directory (or None)."""
    global _loaded
    if _loaded is None:
        folder = cudnn_cu12_dir()
        if folder:
            ctypes.CDLL(os.path.join(folder, 'libcudnn.so.9'), mode=ctypes.RTLD_GLOBAL)
        _loaded = folder or ''
    return _loaded or None
