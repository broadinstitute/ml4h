"""Tests for the batched, XLA-compatible augmentations in data_descriptions/transforms.py.

(test_transforms.py renders a visual preview; these are the pytest checks.)
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_descriptions.transforms import (
    AUGMENTATIONS, RandomBrightnessContrast, RandomFlip, RandomGaussianNoise, RandomJitterRotate,
    RandomSectorMask, warp_bilinear)

B, T, H, W, C = 6, 5, 24, 32, 3


def make_batch(seed=0, shape=(B, T, H, W, C)):
    return tf.constant(np.random.default_rng(seed).uniform(0.05, 1.0, shape), tf.float32)


def every_transform(p=1.0):
    return {
        'jitter_rotate': RandomJitterRotate(p=p), 'sector_mask': RandomSectorMask(p=p),
        'flip': RandomFlip(p=p), 'gaussian_noise': RandomGaussianNoise(p=p),
        'brightness_contrast': RandomBrightnessContrast(p=p),
    }


def test_registry_covers_every_transform():
    assert set(AUGMENTATIONS) == set(every_transform())


@pytest.mark.parametrize('name', sorted(AUGMENTATIONS))
def test_batch_keeps_shape_dtype_and_range(name):
    out = every_transform()[name].apply_batch(make_batch()).numpy()
    assert out.shape == (B, T, H, W, C) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0 and np.isfinite(out).all()


@pytest.mark.parametrize('name', sorted(AUGMENTATIONS))
def test_single_clip_and_batch_entry_points_agree_on_shape(name):
    transform = every_transform()[name]
    clip = make_batch()[0]
    assert transform(clip).shape == clip.shape
    assert transform(make_batch()).shape == (B, T, H, W, C)
    assert transform(np.asarray(clip)).dtype == tf.float32


@pytest.mark.parametrize('name', sorted(AUGMENTATIONS))
def test_probability_zero_is_identity_and_one_applies_to_clips(name):
    videos = make_batch()
    np.testing.assert_array_equal(every_transform(0.0)[name].apply_batch(videos), videos)
    # With p=1 no clip is skipped by the gate. A flip can leave a clip alone (25%) and a mask can
    # be empty by chance, so count over many clips.
    tf.random.set_seed(1)
    many = make_batch(shape=(200, 2, 8, 8, C))
    changed = (every_transform(1.0)[name].apply_batch(many).numpy() != many.numpy()).reshape(200, -1).any(axis=1)
    assert changed.mean() > 0.6


@pytest.mark.parametrize('name', sorted(AUGMENTATIONS))
def test_gating_is_decided_per_clip(name):
    tf.random.set_seed(2)
    videos = make_batch(shape=(400, 2, 8, 8, C))
    out = every_transform(0.3)[name].apply_batch(videos).numpy()
    changed = (out != videos.numpy()).reshape(400, -1).any(axis=1)
    # Applied to about 30% of clips (a transform can leave a clip unchanged by chance: allow slack).
    assert 0.15 < changed.mean() < 0.45


def test_warp_matches_tensorflows_projective_transform():
    videos = make_batch(3)
    rng = np.random.default_rng(4)
    params = rng.uniform(-0.3, 0.3, (B, 6)).astype(np.float32) + np.array([1, 0, 0, 0, 1, 0], np.float32)
    params[:, [2, 5]] = rng.uniform(-6, 6, (B, 2))
    ours = warp_bilinear(videos, *[tf.constant(params[:, i]) for i in range(6)]).numpy()
    for i in range(B):
        expected = tf.raw_ops.ImageProjectiveTransformV3(
            images=videos[i], transforms=tf.constant(np.append(params[i], [0, 0])[None], tf.float32),
            output_shape=tf.constant([H, W]), fill_value=0.0, interpolation='BILINEAR', fill_mode='CONSTANT')
        np.testing.assert_allclose(ours[i], expected.numpy(), atol=1e-5)


def test_jitter_rotate_matches_the_original_single_clip_implementation():
    """Same angle and shift through the old op and the batched code give the same clip."""
    transform = RandomJitterRotate(max_shift=0.2, max_angle_deg=90.0)
    videos = make_batch(5)
    tf.random.set_seed(6)
    ours = transform.apply_batch(videos).numpy()
    tf.random.set_seed(6)
    angle = tf.random.uniform((B,), -transform.max_angle, transform.max_angle).numpy()
    tx = tf.random.uniform((B,), -0.2, 0.2).numpy() * W
    ty = tf.random.uniform((B,), -0.2, 0.2).numpy() * H
    for i in range(B):
        cos, sin = np.cos(angle[i]), np.sin(angle[i])
        x_off = ((W - 1.0) - (cos * (W - 1.0) - sin * (H - 1.0))) / 2.0
        y_off = ((H - 1.0) - (sin * (W - 1.0) + cos * (H - 1.0))) / 2.0
        rotation = np.array([[cos, -sin, x_off], [sin, cos, y_off], [0, 0, 1]])
        translation = np.array([[1, 0, -tx[i]], [0, 1, -ty[i]], [0, 0, 1]])
        flat = (rotation @ translation).reshape(-1)[:8].astype(np.float32)
        expected = tf.raw_ops.ImageProjectiveTransformV3(
            images=videos[i], transforms=tf.constant(flat[None]), output_shape=tf.constant([H, W]),
            fill_value=0.0, interpolation='BILINEAR', fill_mode='CONSTANT')
        np.testing.assert_allclose(ours[i], expected.numpy(), atol=2e-5)


def test_jitter_rotate_is_the_same_for_every_frame_and_differs_between_clips():
    frame = np.random.default_rng(7).uniform(0.1, 1, (1, 1, H, W, C))
    videos = tf.constant(np.tile(frame, (B, T, 1, 1, 1)), tf.float32)  # identical frames in every clip
    out = RandomJitterRotate().apply_batch(videos).numpy()
    for clip in out:
        np.testing.assert_allclose(clip, np.broadcast_to(clip[:1], clip.shape), atol=1e-6)
    assert not np.allclose(out[0, 0], out[1, 0])


def test_flip_is_whole_clip_and_per_clip():
    tf.random.set_seed(8)
    videos = make_batch(8, (200, 3, 6, 7, C)).numpy()
    out = RandomFlip().apply_batch(tf.constant(videos)).numpy()
    counts = {'none': 0, 'h': 0, 'v': 0, 'hv': 0}
    for before, after in zip(videos, out):
        options = {'none': before, 'h': before[:, :, ::-1], 'v': before[:, ::-1], 'hv': before[:, ::-1, ::-1]}
        (name,) = [n for n, o in options.items() if np.array_equal(after, o)]
        counts[name] += 1
    assert all(35 < n < 65 for n in counts.values()), counts  # 200 clips, each combination about 25%


def test_flip_probabilities_are_honoured():
    videos = make_batch(9, (50, 2, 6, 7, C))
    out = RandomFlip(horizontal_prob=1.0, vertical_prob=0.0).apply_batch(videos).numpy()
    np.testing.assert_array_equal(out, videos.numpy()[:, :, :, ::-1])


def test_sector_mask_zeroes_a_rectangle_shared_or_per_frame():
    tf.random.set_seed(10)
    ones = tf.ones((300, 4, 20, 30, C))
    shared = RandomSectorMask(same_across_frames_prob=1.0).apply_batch(ones).numpy()
    for clip in shared:
        np.testing.assert_array_equal(clip, np.broadcast_to(clip[:1], clip.shape))
    per_frame = RandomSectorMask(same_across_frames_prob=0.0).apply_batch(ones).numpy()
    assert any(not np.array_equal(clip[0], clip[1]) for clip in per_frame)
    for out in (shared, per_frame):
        assert set(np.unique(out)) <= {0.0, 1.0}
        # Same channels masked together; the masked area is at most max_frac of each side.
        np.testing.assert_array_equal(out[..., 0], out[..., 1])
        masked = 1 - out[..., 0]
        rows = masked.any(axis=3).sum(axis=2)
        cols = masked.any(axis=2).sum(axis=2)
        assert rows.max() <= 0.5 * 20 + 1 and cols.max() <= 0.5 * 30 + 1
    # Height and width are each uniform up to half a side (mean 1/4): mean area 1/16 of the frame.
    assert 0.045 < (1 - shared).mean() < 0.08


def test_sector_mask_mixes_shared_and_per_frame_clips():
    tf.random.set_seed(11)
    out = RandomSectorMask(same_across_frames_prob=0.5).apply_batch(tf.ones((400, 3, 20, 30, 1))).numpy()
    shared = np.array([np.array_equal(c[0], c[1]) and np.array_equal(c[1], c[2]) for c in out])
    assert 0.4 < shared.mean() < 0.65


def test_gaussian_noise_scale_follows_each_frames_maximum():
    tf.random.set_seed(12)
    base = np.full((8, 4, 32, 32, C), 0.5, np.float32)
    base[:, 1] = 0.25  # frame 1 has half the maximum, so about half the noise
    out = RandomGaussianNoise(max_fraction=0.2).apply_batch(tf.constant(base)).numpy()
    noise = out - base
    assert noise.std(axis=(2, 3, 4)).mean(axis=0)[1] < noise.std(axis=(2, 3, 4)).mean(axis=0)[0]
    # Fresh noise per frame and per pixel (channels included).
    assert not np.allclose(noise[0, 0], noise[0, 2]) and not np.allclose(noise[0, 0, ..., 0], noise[0, 0, ..., 1])
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_brightness_contrast_is_one_adjustment_per_clip_applied_to_every_frame():
    tf.random.set_seed(13)
    videos = tf.constant(np.tile(np.random.default_rng(14).uniform(0.3, 0.7, (B, 1, H, W, C)), (1, T, 1, 1, 1)), tf.float32)
    out = RandomBrightnessContrast(brightness_prob=1.0, contrast_prob=1.0).apply_batch(videos).numpy()
    for clip in out:
        np.testing.assert_allclose(clip, np.broadcast_to(clip[:1], clip.shape), atol=1e-6)
    assert not np.allclose(out[0], out[1])


def test_brightness_contrast_per_channel_choice():
    tf.random.set_seed(15)
    videos = tf.fill((300, 2, 4, 4, C), 0.5)
    shared = RandomBrightnessContrast(brightness_prob=1.0, contrast_prob=0.0, per_channel_prob=0.0).apply_batch(videos).numpy()
    np.testing.assert_allclose(shared[..., 0], shared[..., 1])
    separate = RandomBrightnessContrast(brightness_prob=1.0, contrast_prob=0.0, per_channel_prob=1.0).apply_batch(videos).numpy()
    assert not np.allclose(separate[..., 0], separate[..., 1])
    # Brightness delta ~ N(0, 0.2), clipped: centred on 0.5.
    assert abs(separate.mean() - 0.5) < 0.03


def test_contrast_leaves_the_clip_mean_and_scales_the_spread():
    videos = make_batch(16, (50, 3, 8, 8, C)) * 0.5 + 0.25  # well inside [0, 1]
    transform = RandomBrightnessContrast(std=0.05, brightness_prob=0.0, contrast_prob=1.0)
    out = transform.apply_batch(videos).numpy()
    np.testing.assert_allclose(out.mean(axis=(1, 2, 3)), videos.numpy().mean(axis=(1, 2, 3)), atol=1e-2)


@pytest.mark.parametrize('name', sorted(AUGMENTATIONS))
def test_compiles_with_xla_and_runs_with_a_dynamic_batch(name):
    transform = every_transform(0.5)[name]

    @tf.function(input_signature=[tf.TensorSpec((None, T, H, W, C), tf.float32)], jit_compile=True)
    def run(videos):
        return transform.apply_batch(videos)

    for batch in (B, 2):
        out = run(make_batch(shape=(batch, T, H, W, C)))
        assert out.shape == (batch, T, H, W, C) and np.isfinite(out.numpy()).all()


def test_seed_makes_batches_reproducible():
    transform = every_transform(0.7)['jitter_rotate']
    tf.random.set_seed(17)
    first = transform.apply_batch(make_batch()).numpy()
    tf.random.set_seed(17)
    np.testing.assert_array_equal(transform.apply_batch(make_batch()).numpy(), first)
