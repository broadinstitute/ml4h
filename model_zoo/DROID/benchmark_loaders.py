"""Compare the DROID video loader before and after graph JPEG decoding, at three levels.

The "old" code is a checkout of model_zoo/DROID from before the change (PyAV decodes every clip
inside a ``py_function``); the "new" code is this directory (JPEG packets decoded in the tf.data
graph, uint8 grayscale batches). Every measurement is a fresh process, and old and new runs
alternate, so neither gets a warmer page cache or a cooler machine.

  loader      the tf.data pipeline alone, clips/s at each ``--workers`` value, for training
              batches (``train``), training batches with augmentations (``train_aug``) and
              inference batches (``inference``). Nothing else runs, so this is the loader's ceiling.
              With a GPU each batch is also copied to it, and the new inference batches converted
              to float32 RGB there, as the recipe does, so the 12x smaller uint8 batches count.
  training    ``benchmark_training.py`` (the recipe's ``main``, XLA + float16) with each tree's
              recipe and loader: clips/s, step time, GPU utilisation and memory at each batch size.
  inference   each tree's ``echo_supervised_inference_recipe.main`` on the DROID-MVP weights:
              clips/s from the first batch to the last output file closed, GPU utilisation and
              memory, and how far the predictions differ between the two.

Data: a dataset from make_synthetic_inference_data.py (the same one the other benchmarks use).
Baseline: ``--baseline_dir`` (a model_zoo/DROID directory from before the change) or, if git is
available, ``--baseline_ref`` (default aee09f8f, the commit before graph decoding), exported to
``<output>/baseline``. From the repository root, in the DROID image:

  python model_zoo/DROID/benchmark_loaders.py --data_dir /data/droid-synth --output /data/droid-loader-bench

Without git in the container, export the baseline on the host first:

  mkdir -p /data/droid-old && git archive aee09f8f:model_zoo/DROID | tar -x -C /data/droid-old

and add ``--baseline_dir /data/droid-old``. ``--stages`` picks a subset (e.g. ``--stages loader``).
"""

import argparse
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import benchmark_gpu as bench  # imported before any code_dir is put on sys.path

HERE = Path(__file__).resolve().parent
DEFAULT_BASELINE_REF = 'aee09f8f'
NEW_LOADER_MARKER = 'get_encoded_clip'  # present only in the graph-decoding loader
VARIANTS = ('old', 'new')
LOADER_CASES = ('train', 'train_aug', 'inference')
AUGMENTATIONS = ('jitter_rotate', 'sector_mask', 'flip', 'gaussian_noise', 'brightness_contrast')
OOM_MARKERS = ('ResourceExhaustedError', 'OOM when allocating', 'Out of memory', 'out of memory')


# ----------------------------------------------------------------------------- baseline

def prepare_baseline(args):
    """Return the model_zoo/DROID directory holding the old loader, exporting it from git if needed."""
    if args.baseline_dir:
        old = Path(args.baseline_dir).resolve()
    else:
        git = ['git', '-c', 'safe.directory=*', '-C', str(HERE)]
        try:
            top = subprocess.run(git + ['rev-parse', '--show-toplevel'], capture_output=True, text=True,
                                 check=True).stdout.strip()
            prefix = subprocess.run(git + ['rev-parse', '--show-prefix'], capture_output=True, text=True,
                                    check=True).stdout.strip().rstrip('/')
            # From the top level: run inside a subdirectory, git archive limits itself to it.
            archive = subprocess.run(['git', '-c', 'safe.directory=*', '-C', top, 'archive', '--format=tar',
                                      f'{args.baseline_ref}:{prefix}'], capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            detail = getattr(error, 'stderr', b'') or str(error).encode()
            sys.exit(f'Cannot export {args.baseline_ref} with git ({detail.decode(errors="replace").strip()}).\n'
                     'Export it yourself (git archive aee09f8f:model_zoo/DROID | tar -x -C DIR) '
                     'and pass --baseline_dir DIR.')
        old = Path(args.output) / 'baseline'
        old.mkdir(parents=True)
        subprocess.run(['tar', '-x', '-C', str(old)], input=archive, check=True)
    echo = old / 'data_descriptions' / 'echo.py'
    if not echo.is_file():
        sys.exit(f'{old} is not a model_zoo/DROID directory (no data_descriptions/echo.py).')
    if NEW_LOADER_MARKER in echo.read_text():
        sys.exit(f'{old} already has the graph-decoding loader; the baseline must be from before it.')
    if NEW_LOADER_MARKER not in (HERE / 'data_descriptions' / 'echo.py').read_text():
        sys.exit(f'{HERE} does not have the graph-decoding loader, so there is nothing to compare.')
    return old


def code_dirs(args):
    return {'old': str(args.baseline), 'new': str(HERE)}


# ----------------------------------------------------------------------------- shared helpers

def run_child(mode, code_dir, log_path, result_path, extra):
    """Run this script as a fresh child process; returns (exit code, log text)."""
    command = [sys.executable, os.path.abspath(__file__), '--child', mode, '--code_dir', str(code_dir),
               '--child_result', result_path, *map(str, extra)]
    with open(log_path, 'w') as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(code_dir),
                              env=bench.child_environment()).returncode
    with open(log_path, errors='replace') as log:
        return code, log.read()


def fail(name, code, text):
    tail = ''.join(text.splitlines(keepends=True)[-40:])
    raise RuntimeError(f'{name} failed (exit {code}). Last log lines:\n{tail}')


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def speedup(new, old):
    return new / old if new and old else None


def fmt(value, spec='.1f', missing='n/a'):
    return format(value, spec) if value is not None else missing


# ----------------------------------------------------------------------------- loader stage

class _PeakRss:
    def __enter__(self):
        import psutil
        self.process, self.peak, self.stop = psutil.Process(), 0, threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def _child_loader(args):
    """Iterate one loader configuration and record clips/s over ``--passes`` timed passes."""
    sys.path.insert(0, args.code_dir)
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from data_descriptions import echo_dataset
    from data_descriptions.echo import LmdbEchoStudyVideoDataDescription

    train = args.case != 'inference'
    frames, skip = (args.train_frames, args.train_skip) if train else (args.inference_frames, args.inference_skip)
    batch_size = args.train_batch_size if train else args.inference_batch_size
    ids = sorted(pd.read_parquet(os.path.join(args.data_dir, 'wide.pq'), columns=['sample_id'])
                 ['sample_id'].astype(str).unique())
    if args.clips:
        ids = ids[:args.clips]
    if len(ids) < batch_size:
        raise ValueError(f'{len(ids)} clips are fewer than one batch of {batch_size}')
    transforms = []
    if args.case == 'train_aug':
        from data_descriptions.transforms import AUGMENTATIONS as available
        transforms = [available[name](p=0.5) for name in AUGMENTATIONS]
    loader = LmdbEchoStudyVideoDataDescription(
        os.path.join(args.data_dir, 'lmdb'), 'image', transforms, frames, skip,
        randomize_start_frame=train, decode_mode='auto', decode_threads=1)

    class Labels:  # a constant label: only the video side is being measured
        transforms = None

        def get_raw_data(self, sample_id):
            return np.zeros(1, np.float32)

    if train:
        signature = (tf.TensorSpec((batch_size, frames, 224, 224, 3), tf.float32),
                     tf.TensorSpec((batch_size, 1), tf.float32))
        dataset = echo_dataset.make_dataset(loader, Labels(), ids, batch_size, signature, shuffle=False,
                                            workers=args.workers).prefetch(1)
    else:
        dataset = echo_dataset.make_inference_dataset(loader, ids, batch_size, (frames, 224, 224, 3),
                                                      workers=args.workers).prefetch(1)

    gpu = bool(tf.config.list_physical_devices('GPU')) and not args.no_gpu
    to_model_input = getattr(echo_dataset, 'to_model_input', None)

    def consume(batch):
        video = batch[0] if train else batch[1]
        if gpu:
            with tf.device('/GPU:0'):
                video = tf.identity(video)
                if video.dtype == tf.uint8:  # the new inference loader: converted where the model runs
                    video = to_model_input(video)
                tf.reduce_max(video).numpy()  # wait for the copy and conversion
        return video

    def one_pass():
        start, clips = time.perf_counter(), 0
        for batch in dataset:
            clips += int(consume(batch).shape[0])
        return clips, time.perf_counter() - start

    one_pass()  # tracing, thread-pool start-up and first reads are not measured
    sample = next(iter(dataset))
    sample_video = sample[0] if train else sample[1]
    batch_bytes = int(np.prod(sample_video.shape.as_list())) * sample_video.dtype.size
    rates = []
    with _PeakRss() as memory:
        for _ in range(args.passes):
            clips, seconds = one_pass()
            rates.append(clips / seconds)
    with open(args.child_result, 'w') as f:
        json.dump(dict(clips_per_second=statistics.median(rates), rates=rates, clips=clips,
                       batch_dtype=sample_video.dtype.name, batch_mib=batch_bytes / 2 ** 20,
                       peak_rss_mib=memory.peak / 2 ** 20, gpu=gpu), f)


def run_loader_stage(args, dirs):
    work = os.path.join(args.output, 'loader')
    os.makedirs(work)
    results = []
    cases = [(case, workers) for case in args.loader_cases for workers in args.workers]
    for repeat in range(args.repeats):
        for case, workers in cases:
            order = VARIANTS if (repeat + len(results)) % 2 == 0 else VARIANTS[::-1]
            for variant in order:
                tag = f'{case}_w{workers}_{variant}_r{repeat}'
                result_path = os.path.join(work, f'{tag}.json')
                code, text = run_child('loader', dirs[variant], os.path.join(work, f'{tag}.log'), result_path, [
                    '--data_dir', args.data_dir, '--case', case, '--workers', workers, '--passes', args.passes,
                    '--clips', args.clips or 0, '--train_batch_size', args.train_batch_size,
                    '--inference_batch_size', args.inference_batch_size, '--train_frames', args.train_frames,
                    '--train_skip', args.train_skip, '--inference_frames', args.inference_frames,
                    '--inference_skip', args.inference_skip] + (['--no_gpu'] if args.no_gpu else []))
                if code:
                    fail(f'loader {tag}', code, text)
                with open(result_path) as f:
                    results.append(dict(json.load(f), case=case, workers=workers, variant=variant, repeat=repeat))
                r = results[-1]
                print(f'[loader {case} w{workers} {variant} r{repeat}] {r["clips_per_second"]:.1f} clips/s, '
                      f'{r["batch_mib"]:.0f} MiB {r["batch_dtype"]} batches, RSS {r["peak_rss_mib"]:.0f} MiB', flush=True)
    summary = []
    for case, workers in cases:
        row = dict(case=case, workers=workers)
        for variant in VARIANTS:
            runs = [r for r in results if (r['case'], r['workers'], r['variant']) == (case, workers, variant)]
            row[variant] = dict(clips_per_second=median(r['clips_per_second'] for r in runs),
                                batch_mib=runs[0]['batch_mib'], batch_dtype=runs[0]['batch_dtype'],
                                peak_rss_mib=median(r['peak_rss_mib'] for r in runs))
        row['speedup'] = speedup(row['new']['clips_per_second'], row['old']['clips_per_second'])
        summary.append(row)
    return dict(summary=summary, runs=results)


def print_loader_summary(stage):
    print('\n=== Loader alone: clips/s (median) ===')
    print(f"{'case':<11}{'workers':>8}{'old':>9}{'new':>9}{'speedup':>9}{'old batch MiB':>15}{'new batch MiB':>15}"
          f"{'old RSS MiB':>13}{'new RSS MiB':>13}")
    for row in stage['summary']:
        print(f"{row['case']:<11}{row['workers']:>8}{row['old']['clips_per_second']:>9.1f}"
              f"{row['new']['clips_per_second']:>9.1f}{fmt(row['speedup'], '.2f') + 'x':>9}"
              f"{row['old']['batch_mib']:>15.0f}{row['new']['batch_mib']:>15.0f}"
              f"{row['old']['peak_rss_mib']:>13.0f}{row['new']['peak_rss_mib']:>13.0f}")


# ----------------------------------------------------------------------------- training stage

def run_training_stage(args, dirs):
    work = os.path.join(args.output, 'training')
    os.makedirs(work)
    runs = {variant: [] for variant in VARIANTS}
    for repeat in range(args.repeats):
        for variant in (VARIANTS if repeat % 2 == 0 else VARIANTS[::-1]):
            out = os.path.join(work, f'{variant}_r{repeat}')
            command = [sys.executable, str(HERE / 'benchmark_training.py'), '--data_dir', args.data_dir,
                       '--output', out, '--batch_sizes', *map(str, args.batch_sizes), '--epochs', str(args.epochs),
                       '--loader_workers', str(args.workers[-1] if args.training_workers is None else args.training_workers),
                       '--movinet_chkp_dir', args.movinet_chkp_dir, '--code_dir', dirs[variant], '--no_warm_cache',
                       '--transform_prob', str(args.transform_prob)] + (['--transforms', *args.transforms] if args.transforms else [])
            print(f'[training {variant} r{repeat}] running benchmark_training.py', flush=True)
            log_path = os.path.join(work, f'{variant}_r{repeat}.log')
            with open(log_path, 'w') as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=bench.child_environment()).returncode
            if code:
                with open(log_path, errors='replace') as log:
                    fail(f'training {variant} r{repeat}', code, log.read())
            with open(os.path.join(out, 'results.json')) as f:
                runs[variant].append(json.load(f)['summary'])
            for batch, s in runs[variant][-1].items():
                if s['status'] == 'ok':
                    print(f"[training {variant} r{repeat}] batch {batch}: {s['clips_per_second']:.1f} clips/s"
                          f"{bench.gpu_text(s)}", flush=True)
    summary = []
    for batch in args.batch_sizes:
        row = dict(batch=batch)
        for variant in VARIANTS:
            ok = [r[str(batch)] for r in runs[variant] if r[str(batch)]['status'] == 'ok']
            row[variant] = (dict(status='ok', clips_per_second=median(s['clips_per_second'] for s in ok),
                                 step_ms=median(s['step_ms_median'] for s in ok), loss=median(s['loss'] for s in ok),
                                 **bench.median_gpu(ok)) if ok else dict(status='OOM'))
        both = row['old']['status'] == row['new']['status'] == 'ok'
        row['speedup'] = speedup(row['new']['clips_per_second'], row['old']['clips_per_second']) if both else None
        summary.append(row)
    return dict(summary=summary, runs=runs)


def print_training_summary(stage, args):
    augmentation = f', augmentations {" ".join(args.transforms)} at p={args.transform_prob}' if args.transforms else ''
    print(f'\n=== Training end to end: clips/s (median of {args.repeats}), {args.epochs} epochs, last measured{augmentation} ===')
    print(f"{'batch':<7}{'old':>8}{'new':>8}{'speedup':>9}{'old step ms':>13}{'new step ms':>13}"
          f"{'old GPU %':>11}{'new GPU %':>11}{'old loss':>10}{'new loss':>10}")
    for row in stage['summary']:
        old, new = row['old'], row['new']
        if row['speedup'] is None:
            print(f"{row['batch']:<7}{'OOM or failed: old ' + old['status'] + ', new ' + new['status']:>40}")
            continue
        print(f"{row['batch']:<7}{old['clips_per_second']:>8.1f}{new['clips_per_second']:>8.1f}"
              f"{row['speedup']:>8.2f}x{old['step_ms']:>13.0f}{new['step_ms']:>13.0f}"
              f"{fmt(old['gpu_util_mean'], '.0f'):>11}{fmt(new['gpu_util_mean'], '.0f'):>11}"
              f"{old['loss']:>10.4f}{new['loss']:>10.4f}")
    print('(Synthetic clips with random labels: losses show training works, not that it learns.)')


# ----------------------------------------------------------------------------- inference stage

def _child_inference(args):
    """Run one tree's inference recipe in this process and record when its loop starts and ends."""
    sys.path.insert(0, args.code_dir)
    import echo_supervised_inference_recipe as recipe
    marks = {}
    original_enter = recipe._ParquetBatchWriter.__enter__

    def marked_enter(self):
        # The writers open after the model is built and its weights loaded, just before the first batch.
        marks.setdefault('loop_start', time.time())
        return original_enter(self)

    recipe._ParquetBatchWriter.__enter__ = marked_enter
    data = Path(args.data_dir)
    recipe.main(
        n_input_frames=None, output_labels=None, wide_file=str(data / 'wide.pq'),
        splits_file=str(data / 'splits.json'), selected_views=None, selected_doppler=None,
        selected_quality=None, selected_canonical=None, n_train_patients='all', split_idx=0, n_splits=1,
        batch_size=args.inference_batch_size, skip_modulo=None, lmdb_folder=str(data / 'lmdb'),
        pretrained_chkp_dir=str(data / 'run' / 'model' / 'chkp'), movinet_chkp_dir=args.movinet_chkp_dir,
        output_dir=args.child_output, extract_embeddings=True, start_beat=0,
        loader_workers=args.workers, prefetch_batches=args.prefetch_batches,
    )
    marks['loop_end'] = time.time()
    import tensorflow as tf
    marks.update(gpus=len(tf.config.list_physical_devices('GPU')), tf_peak_memory_mib=bench.tf_peak_memory_mib())
    with open(args.child_result, 'w') as f:
        json.dump(marks, f)


def _prediction_files(output_dir):
    return sorted(glob.glob(os.path.join(output_dir, '*', 'prediction_0*.pq')))


def compare_predictions(old_dir, new_dir):
    """Largest absolute difference in any numeric output column and the number of changed class labels."""
    import numpy as np
    import pandas as pd
    old_files, new_files = _prediction_files(old_dir), _prediction_files(new_dir)
    rel = lambda files, root: [os.path.relpath(f, root) for f in files]
    if not old_files or rel(old_files, old_dir) != rel(new_files, new_dir):
        return dict(comparable=False, note='the two trees wrote different sets of files')
    max_diff, label_changes, rows = 0.0, 0, 0
    for old_path, new_path in zip(old_files, new_files):
        old = pd.read_parquet(old_path).sort_values('sample_id').reset_index(drop=True)
        new = pd.read_parquet(new_path).sort_values('sample_id').reset_index(drop=True)
        if list(old['sample_id']) != list(new['sample_id']) or list(old.columns) != list(new.columns):
            return dict(comparable=False, note=f'{os.path.basename(old_path)} differs in rows or columns')
        rows = max(rows, len(old))
        for column in old.columns:
            if pd.api.types.is_numeric_dtype(old[column]):
                max_diff = max(max_diff, float(np.abs(old[column].to_numpy(float) - new[column].to_numpy(float)).max()))
            elif column != 'sample_id':
                label_changes += int((old[column] != new[column]).sum())
    return dict(comparable=True, rows=rows, max_abs_diff=max_diff, label_changes=label_changes)


def run_inference_stage(args, dirs):
    work = os.path.join(args.output, 'inference')
    os.makedirs(work)
    runs = {variant: [] for variant in VARIANTS}
    with bench.GpuSampler() as sampler:
        if not sampler.available:
            print('nvidia-smi not found; GPU utilisation and memory will not be reported.')
        for repeat in range(args.repeats):
            for variant in (VARIANTS if repeat % 2 == 0 else VARIANTS[::-1]):
                tag = f'{variant}_r{repeat}'
                out, result_path = os.path.join(work, tag), os.path.join(work, f'{tag}_timing.json')
                print(f'[inference {tag}] running', flush=True)
                code, text = run_child('inference', dirs[variant], os.path.join(work, f'{tag}.log'), result_path, [
                    '--data_dir', args.data_dir, '--child_output', out, '--inference_batch_size', args.inference_batch_size,
                    '--workers', args.workers[-1] if args.inference_workers is None else args.inference_workers,
                    '--prefetch_batches', args.prefetch_batches, '--movinet_chkp_dir', args.movinet_chkp_dir])
                if code:
                    fail(f'inference {tag}', code, text)
                with open(result_path) as f:
                    marks = json.load(f)
                import pyarrow.parquet as pq
                clips = pq.ParquetFile(_prediction_files(out)[0]).metadata.num_rows
                loop = marks['loop_end'] - marks['loop_start']
                runs[variant].append(dict(
                    clips=clips, loop_seconds=loop, clips_per_second=clips / loop, output_dir=out,
                    tf_peak_memory_mib=marks.get('tf_peak_memory_mib'), gpus=marks['gpus'],
                    **sampler.summary(marks['loop_start'], marks['loop_end'])))
                print(f"[inference {tag}] {clips} clips, {clips / loop:.1f} clips/s"
                      f"{bench.gpu_text(runs[variant][-1])}", flush=True)
    summary = {}
    for variant in VARIANTS:
        summary[variant] = dict(clips_per_second=median(r['clips_per_second'] for r in runs[variant]),
                                clips=runs[variant][0]['clips'], gpus=runs[variant][0]['gpus'],
                                **bench.median_gpu(runs[variant]))
    summary['speedup'] = speedup(summary['new']['clips_per_second'], summary['old']['clips_per_second'])
    summary['outputs'] = compare_predictions(runs['old'][0]['output_dir'], runs['new'][0]['output_dir'])
    return dict(summary=summary, runs=runs)


def print_inference_summary(stage, args):
    s = stage['summary']
    print(f"\n=== Inference end to end: batch {args.inference_batch_size}, {s['old']['clips']} clips, "
          f"median of {args.repeats} ===")
    print(f"{'tree':<7}{'clips/s':>9}{'speedup':>9}{bench.GPU_HEADER}")
    for variant in VARIANTS:
        shown = f"{s['speedup']:.2f}x" if variant == 'new' and s['speedup'] else ('1.00x' if variant == 'old' else 'n/a')
        print(f"{variant:<7}{s[variant]['clips_per_second']:>9.1f}{shown:>9}{bench.gpu_columns(s[variant])}")
    out = s['outputs']
    if out['comparable']:
        print(f"Predictions, new vs old: max |difference| {out['max_abs_diff']:.2e} over {out['rows']} clips, "
              f"{out['label_changes']} class label change(s) (JPEG decoder rounding, at most 1/255 per pixel).")
    else:
        print(f"Predictions could not be compared: {out['note']}.")


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True, help='Directory written by make_synthetic_inference_data.py.')
    parser.add_argument('--output', help='New directory for logs, the exported baseline and results.json.')
    parser.add_argument('--baseline_dir', help='model_zoo/DROID from before graph decoding. Default: export '
                                               '--baseline_ref with git.')
    parser.add_argument('--baseline_ref', default=DEFAULT_BASELINE_REF)
    parser.add_argument('--stages', nargs='+', choices=['loader', 'training', 'inference'],
                        default=['loader', 'training', 'inference'])
    parser.add_argument('--repeats', type=int, default=1, help='Runs per configuration; old and new alternate.')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 8], help='Loader stage worker counts.')
    parser.add_argument('--loader_cases', nargs='+', choices=LOADER_CASES, default=list(LOADER_CASES))
    parser.add_argument('--passes', type=int, default=3, help='Timed passes over the clips per loader run.')
    parser.add_argument('--clips', type=int, default=0, help='Loader stage: use the first N clips (0: all).')
    parser.add_argument('--no_gpu', action='store_true', help='Loader stage: skip the copy to the GPU.')
    parser.add_argument('--train_batch_size', type=int, default=4)
    parser.add_argument('--train_frames', type=int, default=32)
    parser.add_argument('--train_skip', type=int, default=2)
    parser.add_argument('--inference_batch_size', type=int, default=16)
    parser.add_argument('--inference_frames', type=int, default=16, help='The synthetic checkpoint records 16.')
    parser.add_argument('--inference_skip', type=int, default=4, help='The synthetic checkpoint records 4.')
    parser.add_argument('--batch_sizes', type=int, nargs='+', default=[4], help='Training stage batch sizes.')
    parser.add_argument('--epochs', type=int, default=2, help='Training stage epochs (the last is measured).')
    parser.add_argument('--transforms', nargs='+', default=[], choices=list(AUGMENTATIONS),
                        help='Training stage augmentations: the old tree applies them per clip on the CPU, '
                             'the new one per batch on the GPU. Default: none, as in the recipe.')
    parser.add_argument('--transform_prob', type=float, default=0.5,
                        help='Chance each --transforms augmentation applies to a clip.')
    parser.add_argument('--training_workers', type=int, help='--loader_workers for training (default: largest --workers).')
    parser.add_argument('--inference_workers', type=int, help='--loader_workers for inference (default: largest --workers).')
    parser.add_argument('--prefetch_batches', type=int, default=1)
    parser.add_argument('--movinet_chkp_dir', default=str(bench.DEFAULT_MOVINET_DIR))
    parser.add_argument('--no_warm_cache', action='store_true', help='Skip reading the LMDBs before the runs.')
    for hidden in ('--child', '--code_dir', '--child_result', '--child_output', '--case'):
        parser.add_argument(hidden, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        args.workers = args.workers[0]  # a child is given one worker count
        return {'loader': _child_loader, 'inference': _child_inference}[args.child](args)
    if not args.output:
        parser.error('--output is required')
    if args.repeats < 1 or args.passes < 1 or min(args.workers) < 1 or args.epochs < 2:
        parser.error('--repeats, --passes and --workers must be positive and --epochs at least 2')
    if not os.path.isfile(os.path.join(args.data_dir, 'wide.pq')):
        parser.error(f'{args.data_dir} has no wide.pq: make it with make_synthetic_inference_data.py')

    os.makedirs(args.output, exist_ok=False)  # never mix results from different runs
    args.baseline = prepare_baseline(args)
    dirs = code_dirs(args)
    print(f'old loader: {dirs["old"]}\nnew loader: {dirs["new"]}', flush=True)
    if not args.no_warm_cache:
        print(f'Warmed page cache: {bench.warm_page_cache(os.path.join(args.data_dir, "lmdb")) / 2 ** 20:.0f} MiB',
              flush=True)

    stages = {}
    if 'loader' in args.stages:
        stages['loader'] = run_loader_stage(args, dirs)
        print_loader_summary(stages['loader'])
    if 'training' in args.stages:
        stages['training'] = run_training_stage(args, dirs)
        print_training_summary(stages['training'], args)
    if 'inference' in args.stages:
        stages['inference'] = run_inference_stage(args, dirs)
        print_inference_summary(stages['inference'], args)

    results_path = os.path.join(args.output, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(dict(arguments={k: v for k, v in vars(args).items() if k != 'baseline'},
                       old=dirs['old'], new=dirs['new'], stages=stages), f, indent=2, default=str)
    print(f'\nFull results: {results_path}')


if __name__ == '__main__':
    main()
