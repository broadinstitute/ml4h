"""Put this directory on PYTHONPATH and use --tensormap_prefix nih14_tensormaps."""



import gzip
import math

import numpy as np
from PIL import Image

from ml4h.TensorMap import Interpretation, TensorMap

SCHEMA = "nih_chestxray14_image_v1"
FINDINGS = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
)
FINDING_INDEX = {name: i for i, name in enumerate(FINDINGS)}


def encode_findings(text):
    labels = {label.strip() for label in text.split("|")}
    vector = np.zeros(len(FINDINGS), dtype=np.uint8)
    if labels == {"No Finding"}:
        return vector
    if not labels <= FINDING_INDEX.keys():
        raise ValueError(f"Invalid or contradictory NIH finding labels: {text!r}")
    for label in labels:
        vector[FINDING_INDEX[label]] = 1
    return vector


def read_pixels(hd5):
    """Exact stored grayscale pixels, uint8 HWC. Works with the gzip-bytes reader."""
    shape = tuple(int(n) for n in hd5.attrs["shape"])
    if len(shape) != 3 or shape[2] != 1 or min(shape) <= 0:
        raise ValueError(f"Invalid stored image shape {shape}")
    raw = gzip.decompress(hd5["image"][:].tobytes())
    if len(raw) != math.prod(shape):
        raise ValueError(f"Expected {math.prod(shape)} pixel bytes, found {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


def image_from_file(tm, hd5, dependents=None):
    """Resize the entire image to the TensorMap grid and map [0,255] to [0,1]."""
    height, width, channels = tm.shape
    if channels != 1:
        raise ValueError(f"Expected a single-channel image TensorMap, got {tm.shape}")
    image = read_pixels(hd5)[..., 0]
    if image.shape != (height, width):
        image = np.asarray(Image.fromarray(image).resize(
            (width, height), Image.Resampling.LANCZOS))
    return image[..., None].astype(np.float32) / np.float32(255)


def findings_from_file(tm, hd5, dependents=None):
    """Fourteen independent indicators in FINDINGS order."""
    dataset = hd5["labels"]
    names = tuple(n.decode() if isinstance(n, bytes) else str(n) for n in dataset.attrs["names"])
    if names != FINDINGS or dataset.shape != (len(FINDINGS),) or tuple(tm.shape) != dataset.shape:
        raise ValueError(f"Incompatible NIH label vector in {hd5.filename}")
    return np.asarray(dataset, dtype=np.float32)



def make_cxr_map(size):
    return TensorMap(
        f"nih_cxr_{size}", interpretation=Interpretation.CONTINUOUS,
        shape=(size, size, 1), tensor_from_file=image_from_file, cacheable=False,
    )


nih_cxr_224 = make_cxr_map(224)
nih_cxr_256 = make_cxr_map(256)

nih_findings_14 = TensorMap(
    "nih_findings_14", interpretation=Interpretation.CATEGORICAL,
    shape=(len(FINDING_INDEX),), channel_map=FINDING_INDEX.copy(),
    activation="sigmoid", loss="binary_crossentropy", metrics=["binary_accuracy"],
    tensor_from_file=findings_from_file,
)
