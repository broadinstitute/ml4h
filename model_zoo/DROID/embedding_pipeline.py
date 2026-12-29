"""Shared inference pipeline for the DROID foundation-model embedding scripts.

Each ``<model>_embeddings/<model>_embedding_inference.py`` script defines only its model: an
*embedder* that turns a batch of clips into one vector per clip. Everything else is here and is
the same for every model, and the same as ``echo_supervised_inference_recipe.py`` where they
overlap:

* clips are chosen from the wide file (optional view/doppler/quality/canonical filters) and the
  splits file (optional), and divided into ``--n_splits`` parts (``inference_common``);
* clips load through the parallel loader (``data_descriptions.echo_dataset.make_inference_dataset``)
  as uint8 grayscale ``(B, T, 224, 224, 1)``, JPEGs decoded in the tf.data graph; clips that
  cannot be read are skipped and listed in ``skipped_<split>.csv``;
* each embedder scales, crops, resizes, tiles to RGB and normalises the uint8 batch on the GPU;
* embeddings go to ``embedding_<split>.pq`` (``sample_id``, ``embedding_0`` ... ``embedding_<D-1>``,
  float32, the column layout of the recipe's ``--extract_embeddings``), with
  ``embedding_info_<split>.json`` recording the model, preprocessing and throughput, and
  ``embedding_<split>.log`` the console output.

An embedder is any object with:

  name          short tag used in the output folder name, e.g. ``echoprime``
  dim           embedding size
  n_frames      frames per clip to load (1 for image models)
  embed(clips)  start embedding a uint8 batch ``(B, n_frames, 224, 224, 1)`` (numpy array or
                TensorFlow tensor) and return a device result without waiting for it
  to_numpy(r)   wait for a result of ``embed`` and return float32 ``(B, dim)``
  info()        dict describing the model and preprocessing, saved with the embeddings
  peak_memory_mib()  peak device memory the framework allocated, or None

``embed`` returning before the GPU finishes lets the loop fetch and copy the next batch while
the current one runs. Final partial batches are padded to ``--batch_size`` so that compiled
(XLA/JAX) forward passes see one shape.

TensorFlow is always loaded, for the loader. In PyTorch and JAX scripts it must not take the
GPU: call ``configure_devices(args, tensorflow_gpu=False)`` before anything touches a device.
"""

import argparse
import json
import logging
import os
import platform
import sys
import time
from contextlib import ExitStack

import numpy as np
import pandas as pd
import tensorflow as tf

from data_descriptions.echo import LmdbEchoStudyVideoDataDescription
from data_descriptions.echo_dataset import make_inference_dataset
from echo_defines import category_dictionaries
from inference_common import (
    ParquetBatchWriter, inference_patients, inference_sample_ids, select_rows, split_sample_ids,
)
from model_descriptions.droid_model import read_json
import run_logging
import tensorflow_cudnn

FRAME_SIZE = 224  # the LMDB AVIs are 224 x 224 (echo_to_lmdb.py)
WARMUP_BATCHES = 1  # embed_batches runs the first (compiling) batch alone; throughput is measured after it


def add_arguments(parser, n_frames, skip_modulo, batch_size, precision='float16'):
    """The arguments every embedding script takes, with that model's defaults."""
    data = parser.add_argument_group('data (as in echo_supervised_inference_recipe.py)')
    data.add_argument('--wide_file', required=True, help='Parquet with sample_id and the *_prediction columns.')
    data.add_argument('--lmdb_folder', required=True, help='Folder of <study>.lmdb directories.')
    data.add_argument('--splits_file', help='Splits JSON. Without it, every sample in the wide file '
                                            '(after the filters) is embedded.')
    data.add_argument('-n', '--n_train_patients', default='all')
    for flag, column in (('-v', 'view'), ('-d', 'doppler'), ('-q', 'quality'), ('-c', 'canonical')):
        data.add_argument(flag, f'--selected_{column}' + ('s' if column == 'view' else ''), action='append',
                          choices=category_dictionaries[column].keys(),
                          help=f'Keep only these predicted {column} classes (repeatable; default: all).')
    data.add_argument('--split_idx', type=int, default=0)
    data.add_argument('--n_splits', type=int, default=1)
    data.add_argument('--max_samples', type=int, default=0,
                      help='Embed only the first N samples of this split (0 = all). For testing.')
    data.add_argument('--output_dir', required=True)

    clip = parser.add_argument_group('clip sampling')
    clip.add_argument('--n_input_frames', type=int, default=n_frames, help=f'Frames per clip (default {n_frames}).')
    clip.add_argument('--skip_modulo', type=int, default=skip_modulo,
                      help=f'Frame stride (default {skip_modulo}).')
    clip.add_argument('--start_frame', '--start_beat', type=int, default=0, dest='start_frame',
                      help='First frame of the clip.')

    run = parser.add_argument_group('inference')
    run.add_argument('--batch_size', type=int, default=batch_size)
    run.add_argument('--precision', choices=['float16', 'float32'], default=precision,
                     help='float16 uses the T4 tensor cores; embeddings are returned as float32.')
    run.add_argument('--loader_workers', type=int, default=4, help='Parallel clip decoders.')
    run.add_argument('--video_decode_mode', choices=['auto', 'sequential'], default='auto')
    run.add_argument('--video_decode_threads', type=int, default=1)
    run.add_argument('--prefetch_batches', type=int, default=2, help='Batches the loader keeps ready.')
    run.add_argument('--write_rows', type=int, default=4096, help='Rows per Parquet row group.')
    run.add_argument('--random_weights', action='store_true',
                     help='Skip downloading weights and use random ones: tests the pipeline only; '
                          'the embeddings are meaningless.')
    # Used by benchmark_embeddings.py.
    run.add_argument('--model_seconds', type=float, default=15.0, help=argparse.SUPPRESS)
    run.add_argument('--skip_model_timing', action='store_true', help=argparse.SUPPRESS)
    run.add_argument('--skip_e2e', action='store_true', help=argparse.SUPPRESS)
    return parser


def configure_devices(args, tensorflow_gpu):
    """Pick this split's GPU and keep TensorFlow off the GPU unless it runs the model.

    Returns the index of the GPU to use (``split_idx`` modulo the number of GPUs), so splits can
    run side by side on a multi-GPU host, or None without a GPU.
    """
    if tensorflow_gpu:
        tensorflow_cudnn.preload()
    gpus = tf.config.list_physical_devices('GPU')
    if tensorflow_gpu:
        if gpus:
            tf.config.set_visible_devices([gpus[args.split_idx % len(gpus)]], 'GPU')
    else:
        # The loader only needs the CPU. Without this TensorFlow would reserve most of the GPU.
        tf.config.set_visible_devices([], 'GPU')
    return args.split_idx % len(gpus) if gpus else None


def select_samples(args):
    """``(selected wide rows, this split's sample IDs)``."""
    wide_df = select_rows(pd.read_parquet(args.wide_file), args.selected_views, args.selected_doppler,
                          args.selected_quality, args.selected_canonical)
    patients = None
    if args.splits_file:
        patients = inference_patients(read_json(args.splits_file), args.lmdb_folder, args.n_train_patients)
    sample_ids = inference_sample_ids(wide_df['sample_id'].tolist(), patients)
    if not sample_ids:
        raise SystemExit(f'No samples left in {args.wide_file} after the filters and splits.')
    split_ids = split_sample_ids(sample_ids, args.split_idx, args.n_splits)
    if args.max_samples:
        split_ids = split_ids[:args.max_samples]
    return wide_df, split_ids


def make_loader(args, sample_ids, n_frames, on_error=None):
    """Batches of ``(sample IDs as bytes, uint8 clips (B, n_frames, 224, 224, 1))``."""
    input_dd = LmdbEchoStudyVideoDataDescription(
        args.lmdb_folder, 'image', [], n_frames, args.skip_modulo, start_frame=args.start_frame,
        decode_mode=args.video_decode_mode, decode_threads=args.video_decode_threads,
    )
    dataset = make_inference_dataset(input_dd, sample_ids, args.batch_size, (n_frames, FRAME_SIZE, FRAME_SIZE),
                                     workers=args.loader_workers, on_error=on_error)
    return dataset.prefetch(args.prefetch_batches) if args.prefetch_batches else dataset


def output_folder(args, embedder):
    views = '_'.join(args.selected_views) if args.selected_views else 'allviews'
    lmdb = args.lmdb_folder.rstrip('/').split('/')[-1]
    splits = os.path.splitext(args.splits_file.rstrip('/').split('/')[-1])[0] if args.splits_file else 'allsplits'
    return os.path.join(args.output_dir, f'embeddings_{embedder.name}_{views}_{lmdb}_{splits}_{args.start_frame}')


def _padded(clips, batch_size):
    """``clips`` as numpy, padded with zero clips to ``batch_size`` rows."""
    clips = np.asarray(clips)
    if len(clips) == batch_size:
        return clips
    padding = np.zeros((batch_size - len(clips), *clips.shape[1:]), clips.dtype)
    return np.concatenate([clips, padding])


def embed_batches(embedder, batches, batch_size):
    """Run ``embedder`` over ``(ids, clips)`` batches; yield ``(ids, float32 embeddings)``.

    One batch is in flight on the device while the next is fetched from the loader and started.
    The first batch (graph compilation) runs on its own, so nothing is in flight when it ends:
    ``Timer`` measures throughput from there.
    """
    batches = iter(batches)
    first = next(batches, None)
    if first is None:
        return
    ids, clips = first
    yield ids, embedder.to_numpy(embedder.embed(_padded(clips, batch_size)))[:len(ids)]
    pending = None
    for ids, clips in batches:
        n = len(ids)
        result = embedder.embed(_padded(clips, batch_size))
        if pending is not None:
            yield pending[0], embedder.to_numpy(pending[1])[:pending[2]]
        pending = (ids, result, n)
    if pending is not None:
        yield pending[0], embedder.to_numpy(pending[1])[:pending[2]]


class Timer:
    """Wall-clock marks for the loop: when each batch's embeddings were ready, and how long the
    loop waited for the loader."""

    def __init__(self):
        self.start = time.time()
        self.batch_ends = []  # (time, clips in the batch)
        self.loader_waits = []  # seconds blocked in next() per batch, in loader order

    def timed(self, iterable):
        iterator = iter(iterable)
        while True:
            t0 = time.time()
            try:
                item = next(iterator)
            except StopIteration:
                return
            self.loader_waits.append(time.time() - t0)
            yield item

    def batch_done(self, n):
        self.batch_ends.append((time.time(), n))

    def summary(self):
        """Throughput after the first batch (graph compilation), which ``embed_batches`` runs on
        its own: every later batch is fetched, embedded and written between its end and the last
        batch's end."""
        out = dict(batches=len(self.batch_ends), clips=sum(n for _, n in self.batch_ends),
                   total_seconds=time.time() - self.start)
        if len(self.batch_ends) > WARMUP_BATCHES:
            first = self.batch_ends[WARMUP_BATCHES - 1][0]
            last = self.batch_ends[-1][0]
            clips = sum(n for _, n in self.batch_ends[WARMUP_BATCHES:])
            waits = sum(self.loader_waits[WARMUP_BATCHES:])
            window = last - first
            out.update(measured_start=first, measured_end=last, measured_clips=clips,
                       clips_per_second=clips / window if window > 0 else None,
                       loader_wait_fraction=min(1.0, waits / window) if window > 0 else None)
        return out


def run(args, embedder):
    """Embed this split's clips with ``embedder`` and write the outputs. Returns the stats dict."""
    if args.write_rows < 1 or args.batch_size < 1:
        raise ValueError('write_rows and batch_size must be positive')
    if args.loader_workers < 1 or args.video_decode_threads < 0 or args.prefetch_batches < 0:
        raise ValueError('loader_workers must be positive; decode threads/prefetch must be non-negative')
    wide_df, sample_ids = select_samples(args)
    folder = output_folder(args, embedder)
    tf.io.gfile.makedirs(folder)
    run_logging.set_destination(os.path.join(folder, f'embedding_{args.split_idx}.log'))
    with tf.io.gfile.GFile(f'{folder}/wide_df_selected.csv', 'w') as csv_file:
        wide_df.to_csv(csv_file)
    logging.info('Embedding %d samples (split %d of %d) with %s (%d-d) into %s',
                 len(sample_ids), args.split_idx, args.n_splits, embedder.name, embedder.dim, folder)

    skipped = []

    def skip_sample(sample_id, error):
        reason = f'{type(error).__name__}: {error}'
        logging.warning('Skipping %s: %s', sample_id, reason)
        skipped.append({'sample_id': sample_id, 'error': reason})

    batches = make_loader(args, sample_ids, embedder.n_frames, on_error=skip_sample)
    timer = Timer()
    columns = [f'embedding_{i}' for i in range(embedder.dim)]
    with ExitStack() as stack:
        writer = stack.enter_context(
            ParquetBatchWriter(os.path.join(folder, f'embedding_{args.split_idx}.pq'), args.write_rows))
        for ids, embeddings in embed_batches(embedder, timer.timed(batches), args.batch_size):
            if embeddings.shape[1] != embedder.dim:
                raise ValueError(f'{embedder.name} returned {embeddings.shape[1]}-d embeddings, expected {embedder.dim}')
            ids = [sample_id.decode('utf-8') for sample_id in np.asarray(ids)]
            batch = {'sample_id': ids}
            batch.update(zip(columns, embeddings.T))
            writer.write(batch)
            timer.batch_done(len(ids))
            if len(timer.batch_ends) % 50 == 0:
                logging.info('%d clips embedded', sum(n for _, n in timer.batch_ends))

    skipped_path = os.path.join(folder, f'skipped_{args.split_idx}.csv')
    with tf.io.gfile.GFile(skipped_path, 'w') as csv_file:
        pd.DataFrame(skipped, columns=['sample_id', 'error']).to_csv(csv_file, index=False)
    stats = timer.summary()
    stats.update(samples=len(sample_ids), skipped=len(skipped), peak_memory_mib=embedder.peak_memory_mib())
    info = dict(model=embedder.name, dim=embedder.dim, n_frames=embedder.n_frames, skip_modulo=args.skip_modulo,
                start_frame=args.start_frame, batch_size=args.batch_size, precision=args.precision,
                random_weights=args.random_weights, **embedder.info(), versions=versions(), stats=stats,
                arguments=vars(args))
    with tf.io.gfile.GFile(os.path.join(folder, f'embedding_info_{args.split_idx}.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    if skipped:
        logging.warning('Skipped %d of %d samples whose video could not be read; see %s',
                        len(skipped), len(sample_ids), skipped_path)
    rate = stats.get('clips_per_second')
    logging.info('Done: %d clips in %.0f s%s', stats['clips'], stats['total_seconds'],
                 f'; {rate:.1f} clips/s after the first batch, waiting for the loader '
                 f'{100 * stats["loader_wait_fraction"]:.0f}% of the time' if rate else '')
    return stats


def time_model(embedder, batch_size, seconds=20.0, min_batches=5, max_batches=200):
    """GPU-only throughput: embed one random batch repeatedly, with no loader.

    The first batch (compilation) is not timed. Returns clips/s and the measured window, so a
    GPU sampler can be read over the same interval.
    """
    rng = np.random.default_rng(0)
    clips = rng.integers(0, 256, (batch_size, embedder.n_frames, FRAME_SIZE, FRAME_SIZE, 1), dtype=np.uint8)
    embedder.to_numpy(embedder.embed(clips))  # compile / warm up
    start = time.time()
    n, pending = 0, None
    while n < max_batches and (n < min_batches or time.time() - start < seconds):
        result = embedder.embed(clips)
        if pending is not None:
            embedder.to_numpy(pending)
        pending = result
        n += 1
    embedder.to_numpy(pending)
    end = time.time()
    return dict(model_clips_per_second=n * batch_size / (end - start), model_batches=n,
                model_start=start, model_end=end)


def versions():
    out = dict(python=platform.python_version(), tensorflow=tf.__version__)
    for module in ('torch', 'torchvision', 'timm', 'open_clip', 'jax', 'flax'):
        if module in sys.modules:
            out[module] = getattr(sys.modules[module], '__version__', None)
    return out


def seed_weights(seed=0):
    """Seed every framework's random number generator before a model is built, so that with
    ``--random_weights`` every process builds the same network."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if 'torch' in sys.modules:
        sys.modules['torch'].manual_seed(seed)


def main(build_parser, build_embedder, tensorflow_gpu=False):
    """Command-line entry point shared by the embedding scripts."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger().setLevel(logging.INFO)
    tf.get_logger().setLevel(logging.ERROR)
    for arg, value in sorted(vars(args).items()):
        logging.info('Argument %s: %s', arg, value)
    device = configure_devices(args, tensorflow_gpu)
    seed_weights()
    run(args, build_embedder(args, device))
