import gzip
import h5py
import numpy as np
from typing import Dict

from PIL import Image
from scipy.signal import convolve2d
from scipy.ndimage import median_filter
from scipy.ndimage.interpolation import rotate

from ml4h.TensorMap import TensorMap
from ml4h.normalizer import Standardize, ZeroMeanStd1
from ml4h.tensormap.general import pad_or_crop_array_to_shape


def _decode_image(hd5: h5py.File) -> np.ndarray:
    compressed = hd5["image"][:].tobytes()
    shape = tuple(hd5.attrs["shape"])
    return np.frombuffer(gzip.decompress(compressed), dtype=np.uint8).reshape(shape)


def image_from_hd5(tm: TensorMap, hd5: h5py.File, dependents: Dict = {}) -> np.ndarray:
    arr = _decode_image(hd5).astype(np.float32)
    return pad_or_crop_array_to_shape(tm.shape, arr)


def _resized_image_from_hd5(tm: TensorMap, hd5: h5py.File, dependents: Dict = {}) -> np.ndarray:
    image = _decode_image(hd5)
    if image.shape == tm.shape:
        return image.astype(np.float32)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    height, width, _ = tm.shape
    resized = Image.fromarray(image).convert("RGB").resize(
        (width, height), Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.float32)


def age_from_hd5(tm: TensorMap, hd5: h5py.File, dependents: Dict = {}) -> np.ndarray:
    return np.array([hd5["age"][()]], dtype=np.float32)


face_image = TensorMap('face_image', shape=(200, 200, 3), tensor_from_file=image_from_hd5)
face_age = TensorMap('face_age', shape=(1,), tensor_from_file=age_from_hd5)

face_image_norm = TensorMap('face_image', shape=(200, 200, 3), tensor_from_file=image_from_hd5, normalization=ZeroMeanStd1())
face_age_norm = TensorMap('face_age', shape=(1,), tensor_from_file=age_from_hd5, normalization=Standardize(mean=45, std=20))

face_image_norm_192 = TensorMap('face_image_192', shape=(192, 192, 3), tensor_from_file=image_from_hd5, normalization=ZeroMeanStd1())
face_image_std_192 = TensorMap('face_image_192', shape=(192, 192, 3), tensor_from_file=_resized_image_from_hd5, 
                               normalization=Standardize(mean=127.5, std=127.5))

face_image_norm_224 = TensorMap('face_image_224', shape=(224, 224, 3), tensor_from_file=image_from_hd5, normalization=ZeroMeanStd1())
face_image_std_224 = TensorMap(
    'face_image_224', shape=(224, 224, 3), tensor_from_file=_resized_image_from_hd5,
    normalization=Standardize(mean=127.5, std=127.5),
)
face_image_norm_256 = TensorMap('face_image_256', shape=(256, 256, 3), tensor_from_file=image_from_hd5, normalization=ZeroMeanStd1())
face_image_std_256 = TensorMap('face_image_256', shape=(256, 256, 3), tensor_from_file=image_from_hd5, 
                                normalization=Standardize(mean=127.5, std=127.5))


face_image_norm_1024 = TensorMap('face_image_1024', shape=(1024, 1024, 3), tensor_from_file=image_from_hd5, normalization=ZeroMeanStd1())

sharp_kernel = np.c_[
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
]


def _sharpen(img):
    if np.random.rand() > 0.5:
        img = img.copy()
        img[..., 0] = convolve2d(img[..., 0], sharp_kernel, mode="same", boundary="symm")
        img[..., 1] = convolve2d(img[..., 1], sharp_kernel, mode="same", boundary="symm")
        img[..., 2] = convolve2d(img[..., 2], sharp_kernel, mode="same", boundary="symm")
    return img


def _median_filter(img):
    window_size = np.random.randint(1, 15)
    return np.expand_dims(median_filter(img[..., :], size=(window_size, window_size)), axis=-1)

def _make_rotate(min: float, max: float):
    def _rotate(img):
        angle = np.random.randint(min, max)
        return rotate(img, angle=angle, reshape=False)
    return _rotate

def _gaussian_noise(img, mean=0, sigma=0.05):
    img = img.copy()
    noise = np.random.normal(mean, sigma, img.shape)
    img += noise
    return img

face_image_norm_192_gaussian = TensorMap('face_image_192', shape=(192, 192, 3), tensor_from_file=image_from_hd5,
                                        normalization=ZeroMeanStd1(),
                                        augmentations=[_gaussian_noise, ])
face_image_norm_192_sharpen = TensorMap('face_image_192', shape=(192, 192, 3), tensor_from_file=image_from_hd5,
                                        normalization=ZeroMeanStd1(),
                                        augmentations=[_sharpen, ])
face_image_norm_192_rotate = TensorMap('face_image_192', shape=(192, 192, 3), tensor_from_file=image_from_hd5,
                                        normalization=ZeroMeanStd1(),
                                        augmentations=[_make_rotate(-15, 15), ])
face_image_norm_192_augment = TensorMap('face_image_192', shape=(192, 192, 3), tensor_from_file=image_from_hd5,
                                        normalization=ZeroMeanStd1(),
                                        augmentations=[_gaussian_noise, _sharpen, _make_rotate(-15, 15), ])
face_image_norm_1024_augment = TensorMap('face_image_1024', shape=(1024, 1024, 3), tensor_from_file=image_from_hd5,
                                        normalization=ZeroMeanStd1(),
                                        augmentations=[_gaussian_noise, _sharpen, _make_rotate(-15, 15), ])
