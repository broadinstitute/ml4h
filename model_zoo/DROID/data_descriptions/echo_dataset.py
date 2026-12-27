"""Parallel, finite DROID input datasets with bounded video buffers."""

import numpy as np
import tensorflow as tf


def to_model_input(video):
    """uint8 luma ``(..., H, W, 1)`` to the float32 RGB in [0, 1] the model takes.

    The videos are grayscale stored as RGB, so the three channels are copies. Elementwise, so
    it runs on one clip or a batch, on the CPU in tf.data or inside a compiled function on the GPU.
    """
    video = tf.cast(video, tf.float32) / 255.0
    return tf.tile(video, [1] * (len(video.shape) - 1) + [3])


def _decode_jpegs(packets, pixels, clip_shape):
    """The clip as uint8 ``(T, H, W, 1)``: decode ``packets`` in the graph, or use ``pixels`` if given.

    ``INTEGER_ACCURATE`` rather than TensorFlow's default fast IDCT: it matches FFmpeg's decoder
    to within 1 level (the fast one is off by up to 2).
    """
    def decode():
        return tf.map_fn(
            lambda jpeg: tf.io.decode_jpeg(jpeg, channels=1, dct_method='INTEGER_ACCURATE'),
            packets, fn_output_signature=tf.uint8, parallel_iterations=clip_shape[0])

    video = tf.cond(tf.size(packets) > 0, decode, lambda: pixels)
    return tf.ensure_shape(video, (*clip_shape[:3], 1))


def _read_packets(input_dd, sample_id, clip_shape, on_error=None):
    """Python step: ``(packets, pixels, loaded)`` for one sample ID, with no decoding of JPEGs.

    ``packets`` holds the selected frames' JPEG bytes, or is empty when PyAV decoded the clip
    (not an indexed MJPEG AVI) into ``pixels``, uint8 ``(T, H, W, 1)``. With ``on_error``, a clip
    that fails to load calls it and comes back with ``loaded`` False.
    """
    height, width = clip_shape[1:3]

    @tf.autograph.experimental.do_not_convert
    def read(sample_id):
        # Built here, in the eager step: tensors made while tracing the map cannot be returned from it.
        no_packets, no_pixels = tf.constant([], tf.string), tf.zeros((0, height, width, 1), tf.uint8)
        sample_id = sample_id.numpy()
        try:
            packets, pixels = input_dd.get_encoded_clip(sample_id)
        except Exception as error:
            if on_error is None:
                raise
            on_error(sample_id.decode('utf-8'), error)
            return no_packets, no_pixels, False
        if packets is None:
            return no_packets, tf.constant(pixels), True
        return tf.constant(packets, tf.string), no_pixels, True

    packets, pixels, loaded = tf.py_function(read, [sample_id], Tout=[tf.string, tf.uint8, tf.bool])
    packets.set_shape([None])
    pixels.set_shape([None, height, width, 1])
    loaded.set_shape(())
    return packets, pixels, loaded


# Python reader threads. They only read an LMDB value and demux, a few hundred microseconds
# each, but py_function calls contend for the GIL: on a 14-core machine, 8 readers delivered a
# tenth of what 1-2 did, while the graph JPEG decode kept scaling past 8 threads. Two readers
# overlap one's disk wait with the other's work.
READ_WORKERS = 2


def make_dataset(input_dd, output_dd, sample_ids, batch_size, output_signature,
                 shuffle, workers=4, seed=None, read_workers=READ_WORKERS, uint8_clips=False):
    """Load clips in parallel; prepare immutable label tensors once.

    Shuffle IDs/labels before decoding. Never cache decoded clips, open LMDB
    environments or randomized augmentations. Validation stays finite; callers
    may repeat the training dataset and prefetch an explicit number of batches.

    Clips are decoded in the graph, then converted to the float32 RGB the model takes in the same
    parallel step (one thread per clip: a batch-wide conversion would run on a single thread).

    With ``uint8_clips`` the batches stay uint8 grayscale ``(B, T, H, W, 1)``, 12x smaller, for
    ``model_descriptions.clip_input.train_on_uint8_clips`` to scale and augment on the device.
    ``input_dd`` must then have no transforms: give them to that function instead.
    """
    if workers < 1 or batch_size < 1:
        raise ValueError('workers and batch_size must be positive')
    if getattr(output_dd, 'transforms', None):
        raise ValueError('Precomputed labels require an output description without transforms')
    sample_ids = list(sample_ids)
    if len(sample_ids) < batch_size:
        raise ValueError('Dataset needs at least one full batch')
    image_spec, label_spec = output_signature
    multiple_outputs = isinstance(label_spec, (list, tuple))
    specs = list(label_spec) if multiple_outputs else [label_spec]
    labels = [np.empty((len(sample_ids), *spec.shape[1:]), np.float32) for spec in specs]
    for row, sample_id in enumerate(sample_ids):
        values = output_dd.get_raw_data(sample_id)
        values = list(values) if isinstance(values, (tuple, list)) else [values]
        if len(values) != len(labels):
            raise ValueError(f'Expected {len(labels)} label heads, got {len(values)}')
        for target, value in zip(labels, values):
            target[row] = np.asarray(value, dtype=np.float32).reshape(target.shape[1:])

    clip_shape = tuple(image_spec.shape[1:])
    transforms = getattr(input_dd, 'transforms', None)
    if uint8_clips and transforms:
        raise ValueError('uint8_clips leaves augmentation to the device: pass the transforms to '
                         'train_on_uint8_clips, not the input description')

    @tf.autograph.experimental.do_not_convert
    def transform_clip(video):
        # Existing augmentation classes are eager and share parameters across
        # the frames of each clip. Keep their work off the training GPU.
        with tf.device('/CPU:0'):
            return input_dd.apply_transforms(video)

    def read(sample_id, targets):
        packets, pixels, _ = _read_packets(input_dd, sample_id, clip_shape)
        return packets, pixels, targets

    def decode(packets, pixels, targets):
        video = _decode_jpegs(packets, pixels, clip_shape)
        return (video if uint8_clips else to_model_input(video)), targets

    def transform(video, targets):
        video = tf.py_function(transform_clip, [video], Tout=tf.float32)
        video.set_shape(clip_shape)
        return video, targets

    with tf.device('/CPU:0'):
        targets = tuple(labels) if multiple_outputs else labels[0]
        dataset = tf.data.Dataset.from_tensor_slices((sample_ids, targets))
        if shuffle:
            dataset = dataset.shuffle(len(sample_ids), seed=seed, reshuffle_each_iteration=True)
        dataset = dataset.map(read, num_parallel_calls=min(workers, read_workers), deterministic=True)
        dataset = dataset.map(decode, num_parallel_calls=workers, deterministic=True)
        if transforms:
            dataset = dataset.map(transform, num_parallel_calls=workers, deterministic=True)
        dataset = dataset.batch(batch_size, drop_remainder=True)
    return _with_bounded_threads(dataset, workers)


def make_inference_dataset(input_dd, sample_ids, batch_size, clip_shape, workers=4, on_error=None,
                           read_workers=READ_WORKERS):
    """Load unlabeled clips in parallel, in ``sample_ids`` order, keeping the final partial batch.

    Yields ``(sample_ids, videos)`` batches, ``sample_ids`` as bytes and ``videos`` as uint8 luma
    ``(B, T, H, W, 1)``: run ``to_model_input`` on them where the model is (on the GPU).
    ``clip_shape`` is ``(T, H, W)``; a trailing channel dimension is ignored.

    Without ``on_error``, a clip that fails to load (missing LMDB, missing video key, undecodable
    video) stops iteration. With it, ``on_error(sample_id, exception)`` is called (from a loader
    thread) and the sample is dropped, so later batches hold only the clips that loaded. A
    truncated or table-less JPEG is sent to PyAV, which reports it there. JPEG data corrupted
    inside a frame is only found by the graph decode, which cannot say which sample it was:
    that still stops iteration.
    """
    if workers < 1 or batch_size < 1:
        raise ValueError('workers and batch_size must be positive')
    clip_shape = tuple(clip_shape[:3])

    def read(sample_id):
        return (sample_id, *_read_packets(input_dd, sample_id, clip_shape, on_error))

    def decode(sample_id, packets, pixels, loaded):
        return sample_id, _decode_jpegs(packets, pixels, clip_shape)

    with tf.device('/CPU:0'):
        dataset = tf.data.Dataset.from_tensor_slices(list(sample_ids))
        dataset = dataset.map(read, num_parallel_calls=min(workers, read_workers), deterministic=True)
        # Failed clips are dropped before decoding, which then sees only real packets.
        dataset = dataset.filter(lambda sample_id, packets, pixels, loaded: loaded)
        dataset = dataset.map(decode, num_parallel_calls=workers, deterministic=True)
        dataset = dataset.batch(batch_size, drop_remainder=False)
    return _with_bounded_threads(dataset, workers)


def _with_bounded_threads(dataset, workers):
    options = tf.data.Options()
    options.threading.private_threadpool_size = workers
    options.threading.max_intra_op_parallelism = 1
    options.autotune.enabled = False
    options.experimental_optimization.inject_prefetch = False
    return dataset.with_options(options)
