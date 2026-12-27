"""Train on uint8 grayscale clips, scaling, tiling and augmenting them on the device.

``model.fit`` is given batches straight from tf.data: uint8 luma ``(B, T, H, W, 1)``, a twelfth of the
bytes of the float32 RGB the model takes. ``train_on_uint8_clips`` makes the start of the model's
train step turn them into that and apply the augmentations, inside the same compiled (XLA) graph,
so none of it runs on the CPU or crosses the host-device link as float32.
"""

from data_descriptions.echo_dataset import to_model_input


def train_on_uint8_clips(model, transforms=()):
    """Make ``model.fit`` accept uint8 grayscale clips and augment them with ``transforms``.

    ``transforms`` are ``data_descriptions.transforms`` objects, applied in order to every training
    batch with per-clip random parameters. Validation and prediction are untouched: they take
    float32 RGB as before. Batches that already are float32 skip the scaling but are still augmented.

    The train step is replaced on this model instance only, so saved weights and checkpoints keep
    their structure. Call it before the first ``fit`` (after ``compile`` is fine).
    """
    transforms = tuple(transforms)
    train_step = model.train_step

    def train_step_on_clips(data):
        clips, *rest = data
        if clips.dtype.is_integer:
            clips = to_model_input(clips)
        for transform in transforms:
            clips = transform.apply_batch(clips)
        return train_step((clips, *rest))

    model.train_step = train_step_on_clips
    return model
