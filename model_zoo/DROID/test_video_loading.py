"""Synthetic integration tests: frame equivalence, finite datasets, and resources."""

from concurrent.futures import ThreadPoolExecutor
import gc
import io
from pathlib import Path
import sys

import av
import lmdb
import numpy as np
import pandas as pd
import psutil
import pytest
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_reference import ReferenceVideoDescription
from data_descriptions.echo import LmdbEchoStudyVideoDataDescription
from data_descriptions.echo_dataset import make_dataset, make_inference_dataset, to_model_input
from data_descriptions.video_io import (
    decode_clip, is_self_contained_jpeg, read_video_bytes, rgb_to_gray_uint8, select_mjpeg_packets)
from data_descriptions.wide_file import EcholabDataDescription
from data_descriptions.transforms import AUGMENTATIONS, RandomFlip, VideoTransform
from model_descriptions.clip_input import train_on_uint8_clips
from synthetic_lmdb import generate, make_avi


# Graph JPEG decoding (libjpeg) and PyAV (FFmpeg) round differently: at most one level of 255.
ONE_LEVEL = 1 / 255 + 1e-6


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp('echo') / 'synthetic'
    rows = generate(root, studies=3, views=3, frames=17, size=32)
    return root, [row['sample_id'] for row in rows]


@pytest.mark.parametrize('frames,stride,start', [(1, 1, 0), (8, 1, 0), (12, 3, 4), (32, 4, 31)])
def test_matches_current_loader(data, frames, stride, start):
    root, ids = data
    options = dict(nframes=frames, skip_modulo=stride, start_frame=start)
    reference = ReferenceVideoDescription(str(root / 'lmdb'), 'ref', **options)
    optimized = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'fast', **options)
    expected = reference.get_raw_data(ids[0]).reshape(frames, 32, 32, 3)
    actual = optimized.get_raw_data(ids[0].encode())
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32


def test_random_crop_matches_current_loader(data):
    root, ids = data
    options = dict(nframes=3, skip_modulo=2, randomize_start_frame=True)
    reference = ReferenceVideoDescription(str(root / 'lmdb'), 'ref', **options)
    optimized = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'fast', **options)
    for seed in range(5):
        np.random.seed(seed)
        expected = reference.get_raw_data(ids[0])
        np.random.seed(seed)
        np.testing.assert_array_equal(optimized.get_raw_data(ids[0]), expected)
    assert optimized.start_frame == 0


@pytest.mark.parametrize('codec', ['mjpeg', 'mpeg4'])
def test_random_start_and_interframe_fallback(codec):
    avi = make_avi(45, 32, codec=codec)
    np.random.seed(123)
    reference = decode_clip(avi, 8, 3, randomize_start_frame=True, mode='sequential')
    np.random.seed(123)
    optimized = decode_clip(avi, 8, 3, randomize_start_frame=True)
    np.testing.assert_array_equal(optimized, reference)


def test_production_opencv_mjpeg_encoding(tmp_path):
    cv2 = pytest.importorskip('cv2')
    path = tmp_path / 'opencv.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 30, (224, 224))
    assert writer.isOpened()
    rng = np.random.default_rng(42)
    try:
        for _ in range(37):
            gray = rng.integers(0, 256, (224, 224), dtype=np.uint8)
            writer.write(cv2.merge([gray, gray, gray]))
    finally:
        writer.release()
    avi = path.read_bytes()
    expected = decode_clip(avi, 32, 4, 5, mode='sequential', decode_threads=0)
    np.testing.assert_array_equal(decode_clip(avi, 32, 4, 5), expected)
    # OpenCV's writer is the production one: its packets must take the graph-decode path too.
    packets = select_mjpeg_packets(avi, 32, 4, 5)
    assert packets is not None
    decoded = np.stack([tf.io.decode_jpeg(p, channels=1, dct_method='INTEGER_ACCURATE').numpy() for p in packets])
    assert np.abs(decoded.astype(int) - rgb_to_gray_uint8(expected).astype(int)).max() <= 1


def test_mjpeg_decodes_only_selected_frames(monkeypatch):
    avi = make_avi(60, 32)
    count = []

    class CountingPacket:
        def __init__(self, packet):
            self.packet = packet

        def __getattr__(self, name):
            return getattr(self.packet, name)

        def decode(self):
            count.append(self.packet)
            return self.packet.decode()

    class CountingContainer:
        def __init__(self, *args, **kwargs):
            self.container = av.open(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.container.close()

        def __getattr__(self, name):
            return getattr(self.container, name)

        def demux(self, stream):
            return (CountingPacket(packet) for packet in self.container.demux(stream))

    # Extension types cannot be monkeypatched directly. Count actual packet
    # decoding through a wrapper without replacing FFmpeg or its metadata.
    from types import SimpleNamespace
    import data_descriptions.video_io as video_io
    monkeypatch.setattr(video_io, 'av', SimpleNamespace(
        open=CountingContainer,
    ))
    decode_clip(avi, 8, 4, 9)
    assert len(count) == 8


def test_missing_and_corrupt_records_close_environments(data):
    root, ids = data
    folder = root / 'lmdb'
    with pytest.raises(KeyError, match='missing'):
        read_video_bytes(folder, '100000_200000_absent')
    # Opening immediately again is invalid if a prior environment leaked.
    assert read_video_bytes(folder, ids[0])
    with pytest.raises(av.error.FFmpegError):
        decode_clip(b'not a video', 4)
    with pytest.raises(lmdb.Error):
        read_video_bytes(folder, '100000_999999_absent')
    assert not (folder / '999999.lmdb').exists()


def test_same_study_concurrent_reads_and_no_fd_growth(data):
    root, ids = data
    loader = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'test', nframes=8, skip_modulo=3)
    expected = loader.get_raw_data(ids[0])
    process = psutil.Process()
    before = process.num_fds()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for actual in pool.map(loader.get_raw_data, [ids[0]] * 80):
            np.testing.assert_array_equal(actual, expected)
    gc.collect()
    assert process.num_fds() <= before + 2


def build_dataset(data, multi=False, shuffle=False, transforms=None):
    root, ids = data
    loader = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'test',
                                             transforms=transforms, nframes=8, skip_modulo=3)
    df = pd.read_parquet(root / 'wide.pq')
    # Use a unique target to verify video/label alignment even after shuffling.
    df['synthetic_target'] = np.arange(len(df))
    output = EcholabDataDescription(df, 'sample_id', ['synthetic_target'], 'targets',
        cls_categories_map={'synthetic_class': {0: 0, 1: 1}, 'cls_output_order': ['synthetic_class']}
        if multi else None,
        survival_task_configs=[dict(event_column='synthetic_event',
            follow_up_days_column='synthetic_follow_up_days', intervals=3,
            days_window=365, blanking_days=0)] if multi else None)
    specs = [tf.TensorSpec((2, 1), tf.float32)]
    if multi:
        specs.extend([tf.TensorSpec((2, 2), tf.float32), tf.TensorSpec((2, 6), tf.float32)])
    signature = (tf.TensorSpec((2, 8, 32, 32, 3), tf.float32), tuple(specs) if multi else specs[0])
    return make_dataset(loader, output, ids, 2, signature, shuffle, workers=4, seed=42), loader, ids


@pytest.mark.parametrize('multi', [False, True])
def test_finite_validation_and_label_alignment(data, multi):
    dataset, loader, ids = build_dataset(data, multi)
    assert int(dataset.cardinality()) == len(ids) // 2
    for _ in range(3):
        seen = []
        for videos, targets in dataset.as_numpy_iterator():
            labels = targets[0] if multi else targets
            assert labels.shape == (2, 1)  # single regression must keep its head dimension
            if multi:
                assert targets[1].shape == (2, 2)
                assert targets[2].shape == (2, 6)
            for video, label in zip(videos, labels):
                index = int(label[0])
                np.testing.assert_allclose(video, loader.get_raw_data(ids[index]), atol=ONE_LEVEL)
                seen.append(index)
        assert seen == list(range(8))  # drop_remainder agrees with recipe step counts


def test_inference_dataset_keeps_order_and_partial_batch(data):
    root, ids = data
    loader = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'test', nframes=8, skip_modulo=2)
    dataset = make_inference_dataset(loader, ids, 4, (8, 32, 32, 3), workers=4)
    batches = list(dataset.as_numpy_iterator())
    assert [len(videos) for _, videos in batches] == [4, 4, 1]
    assert all(videos.dtype == np.uint8 and videos.shape[1:] == (8, 32, 32, 1) for _, videos in batches)
    batch_ids = [s.decode() for sample_ids, _ in batches for s in sample_ids]
    assert batch_ids == list(ids)
    for video, sample_id in zip(np.concatenate([videos for _, videos in batches]), ids):
        np.testing.assert_allclose(to_model_input(video), loader.get_raw_data(sample_id), atol=ONE_LEVEL)


def test_inference_dataset_skips_unreadable_samples(data):
    root, ids = data
    loader = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'test', nframes=8, skip_modulo=2)
    study = ids[0].split('_')[1]
    missing_key = f'1_{study}_missing.avi'
    missing_lmdb = '1_999999999_view.avi'
    requested = [ids[0], missing_key, ids[1], missing_lmdb, *ids[2:]]
    errors = {}
    dataset = make_inference_dataset(loader, requested, 4, (8, 32, 32, 3), workers=4,
                                     on_error=lambda sample_id, error: errors.update({sample_id: error}))
    batches = list(dataset.as_numpy_iterator())
    assert [s.decode() for sample_ids, _ in batches for s in sample_ids] == list(ids)
    assert set(errors) == {missing_key, missing_lmdb}
    assert isinstance(errors[missing_key], KeyError)
    for video, sample_id in zip(np.concatenate([videos for _, videos in batches]), ids):
        np.testing.assert_allclose(to_model_input(video), loader.get_raw_data(sample_id), atol=ONE_LEVEL)

    with pytest.raises(tf.errors.OpError):
        list(make_inference_dataset(loader, requested, 4, (8, 32, 32, 3)).as_numpy_iterator())


def test_shuffle_repeat_and_cpu_augmentation(data):
    transform = RandomFlip(horizontal_prob=1, vertical_prob=0, p=1)
    dataset, loader, ids = build_dataset(data, shuffle=True, transforms=[transform])
    epochs = []
    for _ in range(2):
        order = []
        for videos, labels in dataset.as_numpy_iterator():
            for video, label in zip(videos, labels):
                index = int(label[0])
                # The transform is deterministic (always flips), so compare with the flipped clip.
                expected = loader.get_raw_data(ids[index])
                np.testing.assert_allclose(video, expected, atol=ONE_LEVEL)
                order.append(index)
        assert len(set(order)) == 8
        epochs.append(order)
    assert epochs[0] != epochs[1]
    assert len(list(dataset.repeat().take(9))) == 9


def test_keras_training_and_finite_validation(data):
    train, _, _ = build_dataset(data)
    valid, _, _ = build_dataset(data)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((8, 32, 32, 3)),
        tf.keras.layers.GlobalAveragePooling3D(), tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse')
    history = model.fit(train.repeat().prefetch(1), validation_data=valid.prefetch(1),
                        steps_per_epoch=4, validation_steps=4, epochs=3, verbose=0)
    assert len(history.history['val_loss']) == 3
    assert np.isfinite(history.history['val_loss']).all()


def test_to_model_input_scales_and_tiles_clips_and_batches():
    video = np.array([0, 1, 128, 255], np.uint8).reshape(1, 2, 2, 1)
    for shaped in (video, video[None]):
        out = to_model_input(shaped).numpy()
        assert out.dtype == np.float32 and out.shape == (*shaped.shape[:-1], 3)
        np.testing.assert_array_equal(out[..., 0], out[..., 2])
        np.testing.assert_array_equal(out[..., 1].ravel(), np.float32([0, 1, 128, 255]) / np.float32(255))


@pytest.mark.parametrize('frames,stride,start', [(1, 1, 0), (8, 1, 0), (12, 3, 4), (32, 4, 31)])
def test_selected_packets_decode_to_the_same_frames(data, frames, stride, start):
    root, ids = data
    video_bytes = read_video_bytes(str(root / 'lmdb'), ids[0])
    packets = select_mjpeg_packets(video_bytes, frames, stride, start)
    assert len(packets) == frames and all(is_self_contained_jpeg(p) for p in packets)
    decoded = np.stack([tf.io.decode_jpeg(p, channels=1, dct_method='INTEGER_ACCURATE').numpy() for p in packets])
    expected = rgb_to_gray_uint8(decode_clip(video_bytes, frames, stride, start))
    assert decoded.shape == expected.shape
    assert np.abs(decoded.astype(int) - expected.astype(int)).max() <= 1


def test_selected_packets_draw_the_same_random_start(data):
    root, ids = data
    video_bytes = read_video_bytes(str(root / 'lmdb'), ids[0])
    for seed in range(5):
        np.random.seed(seed)
        packets = select_mjpeg_packets(video_bytes, 3, 2, randomize_start_frame=True)
        next_draw = np.random.randint(1 << 30)
        np.random.seed(seed)
        expected = rgb_to_gray_uint8(decode_clip(video_bytes, 3, 2, randomize_start_frame=True))
        assert np.random.randint(1 << 30) == next_draw  # one draw each: same start, same RNG stream
        decoded = np.stack([tf.io.decode_jpeg(p, channels=1, dct_method='INTEGER_ACCURATE').numpy() for p in packets])
        assert np.abs(decoded.astype(int) - expected.astype(int)).max() <= 1


def test_non_mjpeg_clips_are_not_packet_selected_and_use_pyav_pixels(tmp_path):
    avi = make_avi(30, 32, codec='mpeg4')
    assert select_mjpeg_packets(avi, 4, 2) is None
    root = tmp_path / 'lmdb' / '7.lmdb'
    root.parent.mkdir()
    with lmdb.open(str(root), map_size=2**26) as env:
        with env.begin(write=True) as txn:
            txn.put(b'a.dcm', avi)
    loader = LmdbEchoStudyVideoDataDescription(str(tmp_path / 'lmdb'), 'test', nframes=4, skip_modulo=2)
    packets, pixels = loader.get_encoded_clip('1_7_a.dcm')
    assert packets is None and pixels.dtype == np.uint8 and pixels.shape == (4, 32, 32, 1)
    (_, video), = make_inference_dataset(loader, ['1_7_a.dcm'], 1, (4, 32, 32)).as_numpy_iterator()
    np.testing.assert_array_equal(video[0], pixels)


def test_sequential_mode_never_selects_packets(data):
    root, ids = data
    loader = LmdbEchoStudyVideoDataDescription(
        str(root / 'lmdb'), 'test', nframes=4, skip_modulo=2, decode_mode='sequential')
    packets, pixels = loader.get_encoded_clip(ids[0])
    assert packets is None and pixels.shape == (4, 32, 32, 1)


def test_jpeg_without_huffman_tables_is_not_self_contained():
    avi = make_avi(3, 32)
    with av.open(io.BytesIO(avi)) as container:
        jpeg = bytes(next(p for p in container.demux(container.streams.video[0]) if p.size))
    assert is_self_contained_jpeg(jpeg)
    stripped = jpeg
    while b'\xff\xc4' in stripped:  # cut every define-Huffman-table segment: marker, 2-byte length, payload
        start = stripped.index(b'\xff\xc4')
        stripped = stripped[:start] + stripped[start + 2 + int.from_bytes(stripped[start + 2:start + 4], 'big'):]
    assert len(stripped) < len(jpeg) and not is_self_contained_jpeg(stripped)
    assert not is_self_contained_jpeg(jpeg[2:])
    assert not is_self_contained_jpeg(jpeg[:-10])  # truncated
    assert is_self_contained_jpeg(jpeg + b'\x00\x00')  # zero padding after the end marker


def test_uint8_clips_are_the_float_batches_before_conversion(data):
    float_ds, loader, ids = build_dataset(data)
    root, _ = data
    df = pd.read_parquet(root / 'wide.pq')
    df['synthetic_target'] = np.arange(len(df))
    output = EcholabDataDescription(df, 'sample_id', ['synthetic_target'], 'targets')
    signature = (tf.TensorSpec((2, 8, 32, 32, 3), tf.float32), tf.TensorSpec((2, 1), tf.float32))
    uint8_ds = make_dataset(loader, output, ids, 2, signature, False, workers=4, uint8_clips=True)
    for (clips, labels), (video, same_labels) in zip(uint8_ds.as_numpy_iterator(), float_ds.as_numpy_iterator()):
        assert clips.dtype == np.uint8 and clips.shape == (2, 8, 32, 32, 1)
        np.testing.assert_array_equal(to_model_input(clips).numpy(), video)
        np.testing.assert_array_equal(labels, same_labels)
    loader.transforms = [RandomFlip()]
    with pytest.raises(ValueError, match='train_on_uint8_clips'):
        make_dataset(loader, output, ids, 2, signature, False, uint8_clips=True)


class AddConstant(VideoTransform):
    def __init__(self, amount):
        super().__init__(1.0)
        self.amount = amount

    def _apply_batch(self, videos):
        return videos + self.amount


@pytest.mark.parametrize('jit_compile', [False, True])
def test_train_step_scales_tiles_and_augments_uint8_clips(jit_compile):
    """The model's loss is its mean output, so it reveals what reached the model: 255 -> 1.0, +0.25 -> 1.25."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input((2, 4, 4, 3)), tf.keras.layers.GlobalAveragePooling3D(),
        tf.keras.layers.Dense(1, use_bias=False, kernel_initializer='ones')])
    model.compile(optimizer=tf.keras.optimizers.SGD(0.0), loss=lambda y_true, y_pred: tf.reduce_mean(y_pred) / 3,
                  jit_compile=jit_compile)
    train_on_uint8_clips(model, [AddConstant(0.25), RandomFlip(p=1)])
    clips = tf.fill((4, 2, 4, 4, 1), tf.constant(255, tf.uint8))
    dataset = tf.data.Dataset.from_tensor_slices((clips, tf.zeros((4, 1)))).batch(2)
    history = model.fit(dataset, epochs=1, verbose=0)
    assert history.history['loss'][0] == pytest.approx(1.25, abs=1e-5)  # (1.0 + 0.25) per channel, mean over 3
    # float32 RGB batches skip the scaling but are still augmented.
    float_ds = tf.data.Dataset.from_tensor_slices((tf.ones((4, 2, 4, 4, 3)), tf.zeros((4, 1)))).batch(2)
    assert model.fit(float_ds, epochs=1, verbose=0).history['loss'][0] == pytest.approx(1.25, abs=1e-5)
    # Validation is untouched: float32 in, no augmentation.
    assert model.evaluate(float_ds, verbose=0) == pytest.approx(1.0, abs=1e-5)


def test_recipe_style_training_with_every_gpu_augmentation(data):
    """uint8 loader -> all five augmentations in the train step -> XLA + float16 + loss scaling, as the recipe."""
    root, ids = data
    loader = LmdbEchoStudyVideoDataDescription(str(root / 'lmdb'), 'test', nframes=8, skip_modulo=3,
                                             randomize_start_frame=True)
    df = pd.read_parquet(root / 'wide.pq')
    df['synthetic_target'] = np.arange(len(df)) / len(df)
    output = EcholabDataDescription(df, 'sample_id', ['synthetic_target'], 'targets')
    signature = (tf.TensorSpec((2, 8, 32, 32, 3), tf.float32), tf.TensorSpec((2, 1), tf.float32))
    train = make_dataset(loader, output, ids, 2, signature, True, workers=4, seed=1, uint8_clips=True)
    valid = make_dataset(loader, output, ids, 2, signature, False, workers=4)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    try:
        model = tf.keras.Sequential([
            tf.keras.layers.Input((8, 32, 32, 3)), tf.keras.layers.Conv3D(4, 3, activation='relu'),
            tf.keras.layers.GlobalAveragePooling3D(), tf.keras.layers.Dense(1, dtype='float32')])
    finally:
        tf.keras.mixed_precision.set_global_policy('float32')
    model.compile(optimizer=tf.keras.mixed_precision.LossScaleOptimizer(tf.keras.optimizers.Adam(1e-2)),
                  loss='mse', jit_compile=True)
    train_on_uint8_clips(model, [cls(p=1.0) for cls in AUGMENTATIONS.values()])
    before = [w.numpy().copy() for w in model.trainable_weights]
    history = model.fit(train.repeat().prefetch(1), validation_data=valid.prefetch(1), steps_per_epoch=4,
                        validation_steps=4, epochs=2, verbose=0)
    assert np.isfinite(history.history['loss']).all() and np.isfinite(history.history['val_loss']).all()
    assert any(not np.array_equal(a, w.numpy()) for a, w in zip(before, model.trainable_weights))
