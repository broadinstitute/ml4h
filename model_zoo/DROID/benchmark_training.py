"""Training speed and GPU use of the DROID training recipe, at one or more batch sizes.

Each run is a fresh process that calls ``echo_supervised_training_recipe.main`` exactly as the
command line would (MoViNet backbone trained from its checkpoint with new regression +
classification heads, XLA and float16 as in the recipe, TensorBoard/checkpoint/early-stopping
callbacks included), for ``--epochs`` epochs. A callback added to ``model.fit`` records when
every training batch ends. With several ``--batch_sizes`` and ``--repeats``, runs are
interleaved and speedups are relative to the first batch size.

Reported per batch size (median over repeats):

  clips/s        training throughput in the last epoch: clips per second between the end of
                 its first and last batches. Graph compilation (epoch 1), validation and
                 checkpointing are outside it, and so is TensorBoard's profiler (training batches
                 20-30 counted across epochs) when an epoch has at least 31 batches; a warning
                 is printed when it has fewer (1,600 synthetic clips give 1,440 training clips).
  step ms        median time between consecutive training batches in that epoch.
  epoch 1 s      first epoch wall time including compilation, validation and checkpoint.
  GPU util %     mean nvidia-smi utilization.gpu during the measured epoch's batches.
  mem bw %       mean nvidia-smi utilization.memory (time device memory was being accessed).
  mem GiB        peak nvidia-smi memory.used. Children run with TF_FORCE_GPU_ALLOW_GROWTH=true,
                 so this is what the run allocated rather than the whole GPU.
  TF peak GiB    peak bytes TensorFlow's allocator had in use (tf.config.experimental.get_memory_info).
  loss           training loss of the last epoch; NaN means training broke. Without
                 ``--learning_rate`` the recipe's learning rate is 5e-5 x batch size, so losses
                 at different batch sizes are not directly comparable.

A run that runs out of GPU memory is reported as OOM and the others continue.

The dataset is one made by make_synthetic_inference_data.py; this script adds a random
regression label and a random two-class label to its clips and splits patients 90/10 into
training and validation (files written under ``--output``). The labels are noise, so losses
show that training works, not that it learns anything. The XLA and float16 comparison
(T4, batch 4: 2.4x faster, TF peak memory 10.2 -> 3.0 GiB) used benchmark_training_variants.py,
now in git history. From model_zoo/DROID:

  python benchmark_training.py --data_dir /data/droid-synth --output /data/droid-train-bench --batch_sizes 4 8 16
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import benchmark_gpu as bench

HERE = Path(__file__).resolve().parent
RECIPE = 'echo_supervised_training_recipe'
REGRESSION_LABEL, CLASS_LABEL = 'synthetic_measure', 'synthetic_class'
OOM_MARKERS = ('ResourceExhaustedError', 'OOM when allocating', 'Out of memory', 'out of memory')
PROFILER_LAST_BATCH = 30  # TensorBoard profile_batch=[20, 30] in model_descriptions/echo.py


def make_training_files(data_dir, out_dir, seed=0):
    """Add random labels to the synthetic wide file and split its patients 90/10."""
    import numpy as np
    import pandas as pd
    wide = pd.read_parquet(os.path.join(data_dir, 'wide.pq'))
    rng = np.random.default_rng(seed)
    wide[REGRESSION_LABEL] = rng.normal(size=len(wide))
    wide[CLASS_LABEL] = rng.integers(0, 2, size=len(wide))
    patients = sorted({int(s.split('_')[0]) for s in wide['sample_id']})
    n_valid = max(1, len(patients) // 10)
    os.makedirs(out_dir)
    wide_file, splits_file = os.path.join(out_dir, 'wide_train.pq'), os.path.join(out_dir, 'splits_train.json')
    wide.to_parquet(wide_file, index=False)
    patient = wide['sample_id'].map(lambda s: int(s.split('_')[0]))
    valid_patients = set(patients[:n_valid])
    n_valid_clips = int(patient.isin(valid_patients).sum())
    with open(splits_file, 'w') as f:
        json.dump(dict(patient_train=patients[n_valid:], patient_valid=patients[:n_valid], patient_test=[]), f)
    return wide_file, splits_file, len(patients) - n_valid, n_valid, len(wide) - n_valid_clips, n_valid_clips


def _child(args):
    """Train one recipe in this process, recording each training batch's end time."""
    sys.path.insert(0, args.code_dir)
    recipe = __import__(RECIPE)
    import tensorflow as tf

    epochs = []

    class BatchTimes(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            epochs.append(dict(start=time.time(), batch_ends=[]))

        def on_train_batch_end(self, batch, logs=None):
            epochs[-1]['batch_ends'].append(time.time())

        def on_epoch_end(self, epoch, logs=None):
            epochs[-1].update(end=time.time(), loss=float((logs or {}).get('loss', float('nan'))),
                              val_loss=float((logs or {}).get('val_loss', float('nan'))))

    original_fit = tf.keras.Model.fit

    def fit(self, *a, **kw):
        kw['callbacks'] = list(kw.get('callbacks') or []) + [BatchTimes()]
        return original_fit(self, *a, **kw)

    tf.keras.Model.fit = fit
    recipe.main(
        n_input_frames=args.n_input_frames,
        output_labels=[REGRESSION_LABEL, CLASS_LABEL],
        wide_file=args.wide_file,
        splits_file=args.splits_file,
        selected_views=['A4C'],
        selected_doppler=['standard'],
        selected_quality=['good'],
        selected_canonical=['on_axis'],
        n_train_patients='all',
        batch_size=args.batch_size,
        epochs=args.epochs,
        skip_modulo=args.skip_modulo,
        lmdb_folder=os.path.join(args.data_dir, 'lmdb'),
        fine_tune=False,
        model_params={},
        pretrained_chkp_dir=None,
        movinet_chkp_dir=args.movinet_chkp_dir,
        output_dir=args.child_output,
        adam=None,
        optimizer_name='adam',
        learning_rate=None,
        lr_schedule='constant',
        warmup_epochs=0.0,
        warmup_start_frac=0.0,
        alpha=0.0,
        weight_decay=0.1,
        scale_outputs=False,
        es_patience=args.epochs,
        es_loss2monitor='val_loss',
        output_labels_types='rc',
        add_separate_dense_reg=False,
        add_separate_dense_cls=False,
        loss_weights=None,
        randomize_start_frame=True,
        loader_workers=args.loader_workers,
        prefetch_batches=args.prefetch_batches,
        transforms=args.transforms or None,
        transform_prob=args.transform_prob,
    )
    with open(args.child_result, 'w') as f:
        json.dump(dict(epochs=epochs, gpus=len(tf.config.list_physical_devices('GPU')),
                       tensorflow=tf.__version__, tf_peak_memory_mib=bench.tf_peak_memory_mib()), f)


def _run(batch_size, args, repeat, sampler):
    name = f'batch{batch_size}'
    tag = f'{name}_run{repeat}'
    output_dir, result_path = os.path.join(args.output, tag), os.path.join(args.output, f'{tag}_timing.json')
    log_path = os.path.join(args.output, f'{tag}.log')
    command = [
        sys.executable, os.path.abspath(__file__), '--child', '--child_output', output_dir,
        '--child_result', result_path, '--data_dir', args.data_dir, '--wide_file', args.wide_file,
        '--splits_file', args.splits_file, '--batch_size', str(batch_size), '--epochs', str(args.epochs),
        '--n_input_frames', str(args.n_input_frames), '--skip_modulo', str(args.skip_modulo),
        '--loader_workers', str(args.loader_workers), '--prefetch_batches', str(args.prefetch_batches),
        '--movinet_chkp_dir', args.movinet_chkp_dir, '--output', args.output,
        '--code_dir', args.code_dir, '--transform_prob', str(args.transform_prob),
    ] + (['--transforms', *args.transforms] if args.transforms else [])
    print(f'[{name} run {repeat}] running (log: {log_path})', flush=True)
    start = time.time()
    with open(log_path, 'w') as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=args.code_dir,
                              env=bench.child_environment()).returncode
    total = time.time() - start
    result = dict(batch_size=batch_size, repeat=repeat, total_seconds=total, log=log_path)
    if code != 0:
        with open(log_path, errors='replace') as log:
            text = log.read()
        if any(marker in text for marker in OOM_MARKERS):
            print(f'[{name} run {repeat}] out of GPU memory (see log)', flush=True)
            return dict(result, status='OOM')
        tail = ''.join(text.splitlines(keepends=True)[-40:])
        raise RuntimeError(f'{name} training failed (exit {code}). Last log lines:\n{tail}')
    with open(result_path) as f:
        marks = json.load(f)
    first, last = marks['epochs'][0], marks['epochs'][-1]
    ends = last['batch_ends']
    if len(ends) < 2:
        raise RuntimeError(f'{name}: the last epoch has fewer than 2 batches; use more data or a smaller batch')
    window = ends[-1] - ends[0]
    steps = [b - a for a, b in zip(ends, ends[1:])]
    result.update(
        status='ok', gpus_visible=marks['gpus'], tensorflow=marks['tensorflow'],
        tf_peak_memory_mib=marks['tf_peak_memory_mib'], batches_per_epoch=len(first['batch_ends']),
        clips_per_second=batch_size * (len(ends) - 1) / window,
        step_ms_median=1000 * statistics.median(steps), steps_measured=len(steps),
        first_epoch_seconds=first['end'] - first['start'], last_epoch_seconds=last['end'] - last['start'],
        loss=last['loss'], val_loss=last['val_loss'], losses=[e['loss'] for e in marks['epochs']],
        **sampler.summary(ends[0], ends[-1]),
    )
    print(f"[{name} run {repeat}] {result['clips_per_second']:.1f} clips/s, step {result['step_ms_median']:.0f} ms, "
          f"epoch 1 {result['first_epoch_seconds']:.0f}s, loss {result['loss']:.4f}{bench.gpu_text(result)}",
          flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True, help='Directory written by make_synthetic_inference_data.py.')
    parser.add_argument('--output', required=True, help='New directory for runs, logs and results.json.')
    parser.add_argument('--batch_sizes', type=int, nargs='+', default=[4],
                        help='Batch sizes to run; speedups are relative to the first.')
    parser.add_argument('--repeats', type=int, default=1, help='Runs per batch size, interleaved.')
    parser.add_argument('--epochs', type=int, default=2, help='At least 2: the last epoch is the one measured.')
    parser.add_argument('--n_input_frames', type=int, default=32, help='Training recipe default.')
    parser.add_argument('--skip_modulo', type=int, default=2, help='Training recipe default.')
    parser.add_argument('--loader_workers', type=int, default=4)
    parser.add_argument('--prefetch_batches', type=int, default=1)
    parser.add_argument('--movinet_chkp_dir', default=str(bench.DEFAULT_MOVINET_DIR))
    parser.add_argument('--transforms', nargs='+', default=[],
                        help='Training augmentations, as the recipe\'s --transforms (default: none, as in the recipe).')
    parser.add_argument('--transform_prob', type=float, default=0.5,
                        help='Chance each --transforms augmentation applies to a clip.')
    parser.add_argument('--code_dir', default=str(HERE),
                        help='model_zoo/DROID directory whose recipe and loaders are trained (default: this one). '
                             'benchmark_loaders.py points it at an older checkout to compare loaders.')
    parser.add_argument('--no_warm_cache', action='store_true', help='Skip reading the LMDBs before the runs.')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--child_output', help=argparse.SUPPRESS)
    parser.add_argument('--child_result', help=argparse.SUPPRESS)
    parser.add_argument('--wide_file', help=argparse.SUPPRESS)
    parser.add_argument('--splits_file', help=argparse.SUPPRESS)
    parser.add_argument('--batch_size', type=int, help=argparse.SUPPRESS)  # set per child run
    args = parser.parse_args()
    if args.child:
        return _child(args)
    if args.epochs < 2 or args.repeats < 1 or min(args.batch_sizes) < 1 or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error('--epochs must be at least 2, --repeats positive and --batch_sizes positive and distinct')

    os.makedirs(args.output, exist_ok=False)  # never mix results from different runs
    args.wide_file, args.splits_file, n_train, n_valid, train_clips, valid_clips = make_training_files(
        args.data_dir, os.path.join(args.output, 'data'))
    print(f'Training labels and splits: {n_train} training / {n_valid} validation patients '
          f'({train_clips} / {valid_clips} clips) in {os.path.join(args.output, "data")}', flush=True)
    if max(args.batch_sizes) > valid_clips:
        shutil.rmtree(args.output)  # nothing ran; let the same --output be reused
        parser.error(f'--batch_sizes up to {max(args.batch_sizes)} need at least that many validation clips; '
                     f'the dataset has {valid_clips}. Make more synthetic studies.')
    if not args.no_warm_cache:
        lmdb_dir = os.path.join(args.data_dir, 'lmdb')
        print(f'Warmed page cache: {bench.warm_page_cache(lmdb_dir) / 2 ** 20:.0f} MiB', flush=True)

    results = []
    with bench.GpuSampler() as sampler:
        if not sampler.available:
            print('nvidia-smi not found; GPU utilisation and memory will not be reported.')
        for repeat in range(args.repeats):
            for batch_size in args.batch_sizes:
                results.append(_run(batch_size, args, repeat, sampler))

    summary = {}
    for batch_size in args.batch_sizes:
        runs = [r for r in results if r['batch_size'] == batch_size and r['status'] == 'ok']
        if not runs:
            summary[batch_size] = dict(status='OOM')
            continue
        median = lambda key: statistics.median(r[key] for r in runs)
        summary[batch_size] = dict(
            status='ok', runs=len(runs), batches_per_epoch=runs[0]['batches_per_epoch'],
            clips_per_second=median('clips_per_second'), step_ms_median=median('step_ms_median'),
            first_epoch_seconds=median('first_epoch_seconds'), loss=median('loss'), val_loss=median('val_loss'),
            **bench.median_gpu(runs),
        )
    base = summary[args.batch_sizes[0]]
    for s in summary.values():
        if s['status'] == 'ok' and base['status'] == 'ok':
            s['speedup'] = s['clips_per_second'] / base['clips_per_second']

    print(f'\n=== Training summary: {args.n_input_frames} frames, last of {args.epochs} epochs measured, '
          f'median over {args.repeats} repeat(s) ===')
    print(f"{'batch':<8}{'clips/s':>9}{'speedup':>9}{'step ms':>9}{'epoch 1 s':>11}{bench.GPU_HEADER}{'loss':>9}")
    for batch_size, s in summary.items():
        if s['status'] != 'ok':
            print(f"{batch_size:<8}{'OOM: out of GPU memory':>40}")
            continue
        speedup = f"{s['speedup']:.2f}x" if 'speedup' in s else 'n/a'
        print(f"{batch_size:<8}{s['clips_per_second']:>9.1f}{speedup:>9}{s['step_ms_median']:>9.0f}"
              f"{s['first_epoch_seconds']:>11.0f}{bench.gpu_columns(s)}{s['loss']:>9.4f}")
    ok_runs = [r for r in results if r['status'] == 'ok']
    if ok_runs and not ok_runs[0]['gpus_visible']:
        print('WARNING: TensorFlow saw no GPU; these are CPU timings.')
    if any(r['status'] == 'ok' and r['loss'] != r['loss'] for r in results):
        print('WARNING: a run ended with a NaN training loss.')
    short = [b for b, s in summary.items() if s['status'] == 'ok' and s['batches_per_epoch'] <= PROFILER_LAST_BATCH]
    if short:
        print(f'WARNING: batch size(s) {short} have at most {PROFILER_LAST_BATCH} batches per epoch, so '
              f'TensorBoard\'s profiler (batches 20-{PROFILER_LAST_BATCH}) runs inside the measured epoch '
              'and slows it; use more synthetic data.')

    results_path = os.path.join(args.output, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(dict(arguments=vars(args), summary={str(k): v for k, v in summary.items()}, runs=results),
                  f, indent=2)
    print(f'\nFull results: {results_path}')


if __name__ == '__main__':
    main()
