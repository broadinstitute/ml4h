"""Put this directory on PYTHONPATH and use --tensormap_prefix nih14_tensormaps."""
from ml4h.TensorMap import Interpretation, TensorMap

from nih14_io import FINDING_INDEX, findings_from_file, image_from_file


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
