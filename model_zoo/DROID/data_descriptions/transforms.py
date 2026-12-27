"""Video data-augmentation transforms for the echo data descriptions.

Contract
--------
Every transform works on a *batch* of clips, ``(B, T, H, W, C)`` float32 in ``[0, 1]``, with
parameters sampled independently for every clip, and is built from XLA-compatible TF ops so it
can run inside the compiled training step on the GPU (``droid_model.train_on_uint8_clips``).

* ``transform.apply_batch(videos)`` is the batch entry point.
* ``transform(video, loading_option=None)`` keeps the original per-clip signature: a single
  ``(T, H, W, C)`` clip goes through the same code as a batch of one, so ``LmdbEchoStudyVideoDataDescription``
  can still apply transforms eagerly on the CPU. A 5-D input is treated as a batch.

Augmentations that must be consistent across time (jitter, rotation, flips, optionally the mask
sector, brightness/contrast) share one set of sampled parameters across the frames of a clip.
Each transform is applied to a clip with probability ``p``, decided per clip.

Random numbers come from TensorFlow's global generator, so ``tf.random.set_seed`` seeds them.
"""

import numpy as np
import tensorflow as tf

__all__ = [
    'VideoTransform',
    'RandomJitterRotate',
    'RandomSectorMask',
    'RandomFlip',
    'RandomGaussianNoise',
    'RandomBrightnessContrast',
    'AUGMENTATIONS',
]


def _per_clip(mask):
    """``(B,)`` mask shaped to broadcast against ``(B, T, H, W, C)``."""
    return mask[:, None, None, None, None]


def warp_bilinear(videos, a0, a1, a2, b0, b1, b2):
    """Resample every clip through its own affine map, bilinear, zero outside the frame.

    Output pixel ``(x, y)`` of clip ``i`` takes the input at
    ``(a0 x + a1 y + a2, b0 x + b1 y + b2)`` (each argument is ``(B,)``), the convention of
    ``tf.raw_ops.ImageProjectiveTransformV3`` with ``fill_mode='CONSTANT'``, which has no XLA
    kernel. One gather per bilinear corner moves whole ``T*C`` pixel columns, because every
    frame of a clip shares the map.
    """
    shape = tf.shape(videos)
    b, t, h, w, c = shape[0], shape[1], shape[2], shape[3], shape[4]
    ys, xs = tf.meshgrid(tf.range(h, dtype=tf.float32), tf.range(w, dtype=tf.float32), indexing='ij')
    col = lambda v: v[:, None, None]
    in_x = col(a0) * xs + col(a1) * ys + col(a2)  # (B, H, W)
    in_y = col(b0) * xs + col(b1) * ys + col(b2)
    x0, y0 = tf.floor(in_x), tf.floor(in_y)
    frac_x, frac_y = in_x - x0, in_y - y0
    # (B, H*W, T*C): one row per pixel position, holding that pixel in every frame and channel.
    pixels = tf.reshape(tf.transpose(videos, [0, 2, 3, 1, 4]), [b, h * w, t * c])
    last_x, last_y = tf.cast(w - 1, tf.float32), tf.cast(h - 1, tf.float32)

    def corner(x, y, weight):
        inside = (x >= 0) & (x <= last_x) & (y >= 0) & (y <= last_y)
        flat = tf.cast(tf.clip_by_value(y, 0.0, last_y) * tf.cast(w, tf.float32)
                       + tf.clip_by_value(x, 0.0, last_x), tf.int32)
        values = tf.gather(pixels, tf.reshape(flat, [b, h * w]), batch_dims=1)
        return values * tf.reshape(tf.where(inside, weight, 0.0), [b, h * w, 1])

    out = (corner(x0, y0, (1 - frac_x) * (1 - frac_y)) + corner(x0 + 1, y0, frac_x * (1 - frac_y))
           + corner(x0, y0 + 1, (1 - frac_x) * frac_y) + corner(x0 + 1, y0 + 1, frac_x * frac_y))
    return tf.transpose(tf.reshape(out, [b, h, w, t, c]), [0, 3, 1, 2, 4])


class VideoTransform:
    """Base class: gating with ``self.p`` and the clip/batch entry points.

    Parameters
    ----------
    p : float
        Probability that the transform is applied to a given clip. With probability
        ``1 - p`` the clip is returned unchanged (identity). Defaults to 1.0.
    """

    def __init__(self, p: float = 1.0):
        self.p = p

    def __call__(self, video, loading_option=None):
        video = tf.convert_to_tensor(video, dtype=tf.float32)
        if len(video.shape) == 4:  # one (T, H, W, C) clip
            return self.apply_batch(video[None])[0]
        return self.apply_batch(video)

    def apply_batch(self, videos):
        """Transform a ``(B, T, H, W, C)`` float32 batch, each clip with its own random parameters."""
        videos = tf.convert_to_tensor(videos, dtype=tf.float32)
        if self.p <= 0.0:
            return videos
        out = self._apply_batch(videos)
        if self.p >= 1.0:
            return out
        applied = tf.random.uniform((tf.shape(videos)[0],)) < self.p
        return tf.where(_per_clip(applied), out, videos)

    def _apply_batch(self, videos):
        raise NotImplementedError


class RandomJitterRotate(VideoTransform):
    """Shift and rotate every frame by the same randomly sampled amount.

    A single translation ``(tx, ty)`` (up to ``max_shift`` of the frame width/height)
    and rotation angle (uniform in ``[-max_angle_deg, +max_angle_deg]``) are sampled
    once per clip and applied identically to all its frames, simulating probe/camera motion that
    is coherent across the clip. Uncovered pixels are filled with 0 (black).

    ``warp_bilinear`` applies the same map as ``tf.raw_ops.ImageProjectiveTransformV3`` (the op behind
    ``tf.keras.layers.RandomRotation`` / ``RandomTranslation``) with XLA-compatible gathers.
    """

    def __init__(self, max_shift: float = 0.2, max_angle_deg: float = 90.0, p: float = 1.0):
        super().__init__(p)
        self.max_shift = max_shift
        self.max_angle = max_angle_deg * np.pi / 180.0

    def _apply_batch(self, videos):
        shape = tf.shape(videos)
        b = shape[0]
        h = tf.cast(shape[2], tf.float32)
        w = tf.cast(shape[3], tf.float32)

        angle = tf.random.uniform((b,), -self.max_angle, self.max_angle)
        tx = tf.random.uniform((b,), -self.max_shift, self.max_shift) * w
        ty = tf.random.uniform((b,), -self.max_shift, self.max_shift) * h

        cos, sin = tf.cos(angle), tf.sin(angle)
        # Rotation about the frame center, in the op's output->input convention
        # (matches tf.keras get_rotation_matrix), then the translation: rotation @ translation.
        x_off = ((w - 1.0) - (cos * (w - 1.0) - sin * (h - 1.0))) / 2.0
        y_off = ((h - 1.0) - (sin * (w - 1.0) + cos * (h - 1.0))) / 2.0
        return warp_bilinear(
            videos,
            cos, -sin, -cos * tx + sin * ty + x_off,
            sin, cos, -sin * tx - cos * ty + y_off,
        )


class RandomSectorMask(VideoTransform):
    """Zero out a random rectangular sector of the clip.

    The rectangle has height uniform in ``[0, max_frac * H]`` and width uniform in
    ``[0, max_frac * W]``, positioned uniformly so it fits inside the frame. With
    probability ``same_across_frames_prob`` (decided per clip) the identical sector is masked in
    every frame; otherwise an independent sector is masked per frame.
    """

    def __init__(self, max_frac: float = 0.5, same_across_frames_prob: float = 0.5, p: float = 1.0):
        super().__init__(p)
        self.max_frac = max_frac
        self.same_across_frames_prob = same_across_frames_prob

    def _apply_batch(self, videos):
        shape = tf.shape(videos)
        b, t, h, w = shape[0], shape[1], shape[2], shape[3]
        hf = tf.cast(h, tf.float32)
        wf = tf.cast(w, tf.float32)

        rect_h = tf.random.uniform((b, t), 0.0, self.max_frac) * hf
        rect_w = tf.random.uniform((b, t), 0.0, self.max_frac) * wf
        top = tf.random.uniform((b, t)) * (hf - rect_h)
        left = tf.random.uniform((b, t)) * (wf - rect_w)
        # Clips with one shared sector reuse their first frame's rectangle in every frame.
        same = tf.random.uniform((b, 1)) < self.same_across_frames_prob
        top, left, rect_h, rect_w = (tf.where(same, x[:, :1] + tf.zeros_like(x), x)
                                     for x in (top, left, rect_h, rect_w))

        rows = tf.cast(tf.range(h), tf.float32)  # (H,)
        cols = tf.cast(tf.range(w), tf.float32)  # (W,)
        row_in = ((rows >= top[:, :, None]) & (rows < (top + rect_h)[:, :, None]))  # (B, T, H)
        col_in = ((cols >= left[:, :, None]) & (cols < (left + rect_w)[:, :, None]))  # (B, T, W)
        inside = row_in[:, :, :, None] & col_in[:, :, None, :]  # (B, T, H, W)
        return videos * tf.cast(tf.logical_not(inside), videos.dtype)[..., None]


class RandomFlip(VideoTransform):
    """Randomly flip the clip horizontally and/or vertically.

    Each axis is flipped independently with its own probability, and the flip is
    applied to the whole clip so all frames stay consistent.
    """

    def __init__(self, horizontal_prob: float = 0.5, vertical_prob: float = 0.5, p: float = 1.0):
        super().__init__(p)
        self.horizontal_prob = horizontal_prob
        self.vertical_prob = vertical_prob

    def _apply_batch(self, videos):
        b = tf.shape(videos)[0]
        horizontal = tf.random.uniform((b,)) < self.horizontal_prob
        vertical = tf.random.uniform((b,)) < self.vertical_prob
        videos = tf.where(_per_clip(horizontal), tf.reverse(videos, [3]), videos)
        return tf.where(_per_clip(vertical), tf.reverse(videos, [2]), videos)


class RandomGaussianNoise(VideoTransform):
    """Add independent Gaussian noise to each frame.

    For each frame a noise standard deviation is drawn uniformly in
    ``[0, max_fraction * max_pixel_value_of_that_frame]`` and fresh noise is drawn
    per pixel, so every frame gets a different noise field but all channels within
    a frame share the same scale. Output is clipped to ``[0, 1]``.
    """

    def __init__(self, max_fraction: float = 0.2, p: float = 1.0):
        super().__init__(p)
        self.max_fraction = max_fraction

    def _apply_batch(self, videos):
        shape = tf.shape(videos)
        frame_max = tf.reduce_max(videos, axis=[2, 3, 4], keepdims=True)  # (B, T, 1, 1, 1)
        std = tf.random.uniform(tf.stack([shape[0], shape[1], 1, 1, 1]), 0.0, self.max_fraction) * frame_max
        noise = tf.random.normal(shape) * std
        return tf.clip_by_value(videos + noise, 0.0, 1.0)


class RandomBrightnessContrast(VideoTransform):
    """Randomly adjust brightness and/or contrast for the whole clip.

    A brightness delta ``~ N(0, std)`` and/or a contrast adjustment (factor
    ``= 1 + N(0, std)``) are sampled once per clip and applied to every frame, keeping the
    color shift coherent across the clip. With probability ``per_channel_prob`` the
    adjustment is drawn independently per channel; otherwise a single value is
    shared across channels. Contrast uses the standard
    ``(x - channel_mean) * factor + channel_mean`` formulation. Output is clipped
    to ``[0, 1]``.
    """

    def __init__(self, std: float = 0.2, brightness_prob: float = 0.5,
                 contrast_prob: float = 0.5, per_channel_prob: float = 0.5, p: float = 1.0):
        super().__init__(p)
        self.std = std
        self.brightness_prob = brightness_prob
        self.contrast_prob = contrast_prob
        self.per_channel_prob = per_channel_prob

    def _apply_batch(self, videos):
        shape = tf.shape(videos)
        b, c = shape[0], shape[4]

        # Once per clip, for brightness and contrast alike: one value per channel, or one shared.
        per_channel = tf.random.uniform((b, 1)) < self.per_channel_prob

        def draw():
            values = tf.random.normal((b, c), mean=0.0, stddev=self.std)
            values = tf.where(per_channel, values, values[:, :1] + tf.zeros_like(values))
            return values[:, None, None, None, :]  # (B, 1, 1, 1, C)

        brightness = tf.random.uniform((b,)) < self.brightness_prob
        out = videos + tf.where(_per_clip(brightness), draw(), 0.0)
        contrast = tf.random.uniform((b,)) < self.contrast_prob
        factor = tf.where(_per_clip(contrast), 1.0 + draw(), 1.0)
        mean = tf.reduce_mean(out, axis=[1, 2, 3], keepdims=True)  # (B, 1, 1, 1, C)
        out = (out - mean) * factor + mean
        return tf.clip_by_value(out, 0.0, 1.0)


# Convenience registry for wiring augmentations from a config/recipe.
AUGMENTATIONS = {
    'jitter_rotate': RandomJitterRotate,
    'sector_mask': RandomSectorMask,
    'flip': RandomFlip,
    'gaussian_noise': RandomGaussianNoise,
    'brightness_contrast': RandomBrightnessContrast,
}
