"""Benchmark DROID inference recipes on the same dataset.

``--recipes`` names recipe modules in model_zoo/DROID that share the arguments of
``echo_supervised_inference_recipe.main`` (default: just that recipe). To compare a change,
copy the recipe, edit the copy, and pass both names. Each run executes one recipe's ``main``
in a fresh process (clean GPU and TensorFlow state) and reports:

  loop clips/s   clips divided by the time from just before the first batch until every
                 output file is closed. Model build and weight loading are excluded;
                 graph tracing and first-batch GPU warm-up are included.
  total s        whole-process wall time, including imports and model build.
  GPU util       mean / median of nvidia-smi samples taken during the loop (if available),
                 with memory-bandwidth utilisation, peak device memory used (children run
                 with TF_FORCE_GPU_ALLOW_GROWTH=true so this is what they use, not all of it)
                 and the peak TensorFlow's allocator had in use.

With two recipes, the second's speed is reported relative to the first and their outputs
are compared for equality.

Create the dataset first with make_synthetic_inference_data.py, then from model_zoo/DROID:

  python benchmark_inference.py --data_dir /data/droid-synth --output /data/droid-synth-bench
"""

import argparse
import glob
import importlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RECIPE = 'echo_supervised_inference_recipe'
DEFAULT_MOVINET_DIR = HERE.parent / 'DROID-MVP' / 'movinet_a2_base'


class _GpuSampler:
    """Poll nvidia-smi in a background thread: per sample, the busiest GPU's values of

      util       % of time a kernel was running (``utilization.gpu``)
      mem_util   % of time device memory was being read or written (``utilization.memory``)
      mem_used   MiB of device memory allocated (``memory.used``); TensorFlow reserves memory
                 as it grows only with TF_FORCE_GPU_ALLOW_GROWTH=true, which the runners set
    """

    QUERY = 'utilization.gpu,utilization.memory,memory.used,memory.total'

    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []  # (timestamp, dict of the values above)
        self.memory_total_mib = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.available = shutil.which('nvidia-smi') is not None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ['nvidia-smi', f'--query-gpu={self.QUERY}', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5).stdout
                rows = [[float(v) for v in line.split(',')] for line in out.strip().splitlines() if line.strip()]
                if rows:
                    self.memory_total_mib = max(row[3] for row in rows)
                    self.samples.append((time.time(), dict(
                        util=max(row[0] for row in rows), mem_util=max(row[1] for row in rows),
                        mem_used=max(row[2] for row in rows))))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.available:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.available:
            self._thread.join(timeout=10)

    def between(self, start, end, key='util'):
        return [values[key] for timestamp, values in self.samples if start <= timestamp <= end]

    def summary(self, start, end):
        """Mean/median GPU and memory-bandwidth utilisation and peak memory used in ``[start, end]``."""
        util, mem_util, mem_used = (self.between(start, end, key) for key in ('util', 'mem_util', 'mem_used'))
        if not util:
            return dict(gpu_util_mean=None, gpu_util_median=None, gpu_mem_util_mean=None,
                        gpu_mem_used_peak_mib=None, gpu_mem_total_mib=self.memory_total_mib)
        return dict(gpu_util_mean=statistics.fmean(util), gpu_util_median=statistics.median(util),
                    gpu_mem_util_mean=statistics.fmean(mem_util), gpu_mem_used_peak_mib=max(mem_used),
                    gpu_mem_total_mib=self.memory_total_mib)


def child_environment():
    """Environment for a benchmark child: TensorFlow allocates GPU memory as needed, not all
    up front, so nvidia-smi's memory.used shows what each run actually uses."""
    return dict(os.environ, TF_FORCE_GPU_ALLOW_GROWTH='true')


def tf_peak_memory_mib():
    """Peak bytes TensorFlow's allocator had in use on GPU:0, in MiB (None without a GPU)."""
    import tensorflow as tf
    try:
        return tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2 ** 20
    except (ValueError, RuntimeError):
        return None


def _child(args):
    """Run one recipe in this process and record when its inference loop starts and ends."""
    sys.path.insert(0, str(HERE))
    recipe = importlib.import_module(args.child)
    marks = {}
    original_enter = recipe._ParquetBatchWriter.__enter__

    def marked_enter(self):
        # The writers are opened after the model is built and its weights are loaded,
        # immediately before the first batch is requested.
        marks.setdefault('loop_start', time.time())
        return original_enter(self)

    recipe._ParquetBatchWriter.__enter__ = marked_enter
    data = Path(args.data_dir)
    recipe.main(
        n_input_frames=None,
        output_labels=None,
        wide_file=str(data / 'wide.pq'),
        splits_file=str(data / 'splits.json'),
        selected_views=None,
        selected_doppler=None,
        selected_quality=None,
        selected_canonical=None,
        n_train_patients='all',
        split_idx=0,
        n_splits=1,
        batch_size=args.batch_size,
        skip_modulo=None,
        lmdb_folder=str(data / 'lmdb'),
        pretrained_chkp_dir=str(data / 'run' / 'model' / 'chkp'),
        movinet_chkp_dir=args.movinet_chkp_dir,
        output_dir=args.child_output,
        extract_embeddings=not args.no_embeddings,
        start_beat=0,
        loader_workers=args.loader_workers,
        prefetch_batches=args.prefetch_batches,
    )
    marks['loop_end'] = time.time()
    import tensorflow as tf
    marks['gpus'] = len(tf.config.list_physical_devices('GPU'))
    marks['tensorflow'] = tf.__version__
    marks['tf_peak_memory_mib'] = tf_peak_memory_mib()
    with open(args.child_result, 'w') as f:
        json.dump(marks, f)


def _prediction_files(output_dir):
    return sorted(glob.glob(os.path.join(output_dir, '*', 'prediction_0*.pq')))


def _file_stats(output_dir):
    import pyarrow.parquet as pq
    stats = {}
    for path in _prediction_files(output_dir):
        metadata = pq.ParquetFile(path).metadata
        key = f"{Path(path).parent.name.split('_A4C')[0]}/{Path(path).name}"
        stats[key] = dict(bytes=os.path.getsize(path), rows=metadata.num_rows,
                          row_groups=metadata.num_row_groups, columns=metadata.num_columns)
    return stats


def _run(name, args, repeat, sampler):
    output_dir = os.path.join(args.output, f'{name}_run{repeat}')
    result_path = os.path.join(args.output, f'{name}_run{repeat}_timing.json')
    command = [
        sys.executable, os.path.abspath(__file__), '--child', name,
        '--data_dir', args.data_dir, '--child_output', output_dir, '--child_result', result_path,
        '--batch_size', str(args.batch_size), '--loader_workers', str(args.loader_workers),
        '--prefetch_batches', str(args.prefetch_batches), '--movinet_chkp_dir', args.movinet_chkp_dir,
    ] + (['--no_embeddings'] if args.no_embeddings else [])
    log_path = os.path.join(args.output, f'{name}_run{repeat}.log')
    print(f'[{name} run {repeat}] running (log: {log_path})', flush=True)
    start = time.time()
    with open(log_path, 'w') as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE),
                              env=child_environment()).returncode
    total = time.time() - start
    if code != 0:
        with open(log_path) as log:
            tail = ''.join(log.readlines()[-40:])
        raise RuntimeError(f'{name} pipeline failed (exit {code}). Last log lines:\n{tail}')
    with open(result_path) as f:
        marks = json.load(f)
    stats = _file_stats(output_dir)
    clips = next(iter(stats.values()))['rows']
    loop = marks['loop_end'] - marks['loop_start']
    result = dict(
        pipeline=name, repeat=repeat, clips=clips, loop_seconds=loop, total_seconds=total,
        loop_clips_per_second=clips / loop, output_dir=output_dir, files=stats,
        gpus_visible=marks['gpus'], tensorflow=marks['tensorflow'],
        tf_peak_memory_mib=marks.get('tf_peak_memory_mib'),
        **sampler.summary(marks['loop_start'], marks['loop_end']),
    )
    gpu = gpu_text(result)
    print(f"[{name} run {repeat}] {clips} clips, loop {loop:.1f}s = {clips / loop:.1f} clips/s, "
          f"total {total:.1f}s{gpu}", flush=True)
    return result


def gpu_text(result):
    """', GPU util 69%, mem bandwidth 30%, memory 5.1 GiB' for a run's result (empty without data)."""
    parts = []
    if result.get('gpu_util_mean') is not None:
        parts += [f"GPU util mean {result['gpu_util_mean']:.0f}%",
                  f"memory bandwidth {result['gpu_mem_util_mean']:.0f}%",
                  f"memory used peak {result['gpu_mem_used_peak_mib'] / 1024:.1f} GiB"]
    if result.get('tf_peak_memory_mib') is not None:
        parts.append(f"TF peak {result['tf_peak_memory_mib'] / 1024:.1f} GiB")
    return ''.join(', ' + p for p in parts)


GPU_KEYS = ('gpu_util_mean', 'gpu_mem_util_mean', 'gpu_mem_used_peak_mib', 'tf_peak_memory_mib')
GPU_HEADER = f"{'GPU util %':>11}{'mem bw %':>10}{'mem GiB':>9}{'TF peak GiB':>13}"


def median_gpu(runs):
    """Median over runs of each GPU measurement (None where no run has it)."""
    out = {}
    for key in GPU_KEYS:
        values = [r[key] for r in runs if r.get(key) is not None]
        out[key] = statistics.median(values) if values else None
    return out


def gpu_columns(s):
    """The GPU_HEADER columns for one summary row."""
    def cell(key, width, scale=1.0, fmt='.0f'):
        return f"{s[key] / scale:>{width}{fmt}}" if s.get(key) is not None else f"{'n/a':>{width}}"
    return (cell('gpu_util_mean', 11) + cell('gpu_mem_util_mean', 10)
            + cell('gpu_mem_used_peak_mib', 9, 1024, '.1f') + cell('tf_peak_memory_mib', 13, 1024, '.1f'))


def _compare(old_dir, new_dir, tolerance):
    """Outputs must hold the same rows in the same order; floats may differ by ``tolerance``."""
    import numpy as np
    import pandas as pd
    report, ok = [], True
    old_files, new_files = _prediction_files(old_dir), _prediction_files(new_dir)
    relative = lambda paths, root: [os.path.relpath(p, root) for p in paths]
    if relative(old_files, old_dir) != relative(new_files, new_dir):
        return False, ['The two pipelines wrote different sets of files.']
    for old_path, new_path in zip(old_files, new_files):
        old, new = pd.read_parquet(old_path), pd.read_parquet(new_path)
        name = os.path.relpath(old_path, old_dir)
        if list(old.columns) != list(new.columns) or len(old) != len(new) \
                or not (old['sample_id'].values == new['sample_id'].values).all():
            ok = False
            report.append(f'{name}: columns, row count or sample_id order differ')
            continue
        numeric = [c for c in old.columns if pd.api.types.is_numeric_dtype(old[c])]
        other = [c for c in old.columns if c not in numeric]
        max_diff = float(np.abs(old[numeric].values - new[numeric].values).max()) if numeric else 0.0
        label_mismatches = int(sum((old[c].astype(str).values != new[c].astype(str).values).sum() for c in other))
        file_ok = max_diff <= tolerance and label_mismatches == 0
        ok &= file_ok
        report.append(f"{name}: {'OK' if file_ok else 'DIFFERENT'} "
                      f'(max abs numeric diff {max_diff:.2e}, label mismatches {label_mismatches})')
    return ok, report


def _warm_page_cache(lmdb_dir):
    """Read every LMDB once so neither pipeline pays first-touch disk reads for the other."""
    total = 0
    for path in glob.glob(os.path.join(lmdb_dir, '*', 'data.mdb')):
        with open(path, 'rb') as f:
            while chunk := f.read(1 << 24):
                total += len(chunk)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True, help='Directory written by make_synthetic_inference_data.py.')
    parser.add_argument('--output', help='New directory for predictions, logs and results.json.')
    parser.add_argument('--recipes', nargs='+', default=[DEFAULT_RECIPE],
                        help='Recipe module names to run, e.g. echo_supervised_inference_recipe my_copy.')
    parser.add_argument('--repeats', type=int, default=2, help='Runs per pipeline, interleaved.')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--loader_workers', type=int, default=4)
    parser.add_argument('--prefetch_batches', type=int, default=1)
    parser.add_argument('--movinet_chkp_dir', default=str(DEFAULT_MOVINET_DIR))
    parser.add_argument('--no_embeddings', action='store_true', help='Do not also write encoder embeddings.')
    parser.add_argument('--no_warm_cache', action='store_true', help='Skip reading the LMDBs before the runs.')
    parser.add_argument('--tolerance', type=float, default=1e-4,
                        help='Largest allowed absolute difference between the pipelines\' numeric outputs.')
    parser.add_argument('--child', help=argparse.SUPPRESS)
    parser.add_argument('--child_output', help=argparse.SUPPRESS)
    parser.add_argument('--child_result', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return _child(args)
    if not args.output:
        parser.error('--output is required')
    if len(set(args.recipes)) != len(args.recipes) or len(args.recipes) > 2:
        parser.error('--recipes takes one recipe, or two different recipes to compare')

    os.makedirs(args.output, exist_ok=False)  # never mix results from different runs
    if not args.no_warm_cache:
        print(f"Warmed page cache: {_warm_page_cache(os.path.join(args.data_dir, 'lmdb')) / 2 ** 20:.0f} MiB", flush=True)

    results = []
    with _GpuSampler() as sampler:
        if not sampler.available:
            print('nvidia-smi not found; GPU utilisation will not be reported.')
        for repeat in range(args.repeats):
            for name in args.recipes:
                results.append(_run(name, args, repeat, sampler))

    print('\n=== Summary (median over repeats) ===')
    width = max(len('recipe'), *map(len, args.recipes)) + 2
    print(f"{'recipe':<{width}}{'clips':>7}{'loop clips/s':>14}{'loop s':>9}{'total s':>9}{'GPU util %':>12}"
          f"{'output MiB':>12}{'row groups':>12}")
    summary = {}
    for name in args.recipes:
        runs = [r for r in results if r['pipeline'] == name]
        median = lambda key: statistics.median(r[key] for r in runs)
        util = [r['gpu_util_mean'] for r in runs if r['gpu_util_mean'] is not None]
        files = runs[0]['files']
        summary[name] = dict(
            clips=runs[0]['clips'], loop_clips_per_second=median('loop_clips_per_second'),
            loop_seconds=median('loop_seconds'), total_seconds=median('total_seconds'),
            gpu_util_mean=statistics.median(util) if util else None,
            output_bytes=sum(f['bytes'] for f in files.values()),
            row_groups=max(f['row_groups'] for f in files.values()),
        )
        s = summary[name]
        util_text = f"{s['gpu_util_mean']:.0f}" if s['gpu_util_mean'] is not None else 'n/a'
        print(f"{name:<{width}}{s['clips']:>7}{s['loop_clips_per_second']:>14.1f}{s['loop_seconds']:>9.1f}"
              f"{s['total_seconds']:>9.1f}{util_text:>12}{s['output_bytes'] / 2 ** 20:>12.2f}{s['row_groups']:>12}")
    if not results[0]['gpus_visible']:
        print('WARNING: TensorFlow saw no GPU; these are CPU timings.')
    if len(args.recipes) == 2:
        base, other = args.recipes
        print(f"Speedup (loop clips/s, {other} / {base}): "
              f"{summary[other]['loop_clips_per_second'] / summary[base]['loop_clips_per_second']:.2f}x")

    comparison = None
    if len(args.recipes) == 2:
        first = {r['pipeline']: r['output_dir'] for r in reversed(results)}
        ok, report = _compare(first[args.recipes[0]], first[args.recipes[1]], args.tolerance)
        comparison = dict(equal=ok, files=report)
        print(f"\n=== Output comparison (tolerance {args.tolerance:g}): {'PASS' if ok else 'FAIL'} ===")
        print('\n'.join(report))

    results_path = os.path.join(args.output, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(dict(arguments=vars(args), summary=summary, comparison=comparison, runs=results), f, indent=2)
    print(f'\nFull results: {results_path}')
    if comparison is not None and not comparison['equal']:
        sys.exit(1)


if __name__ == '__main__':
    main()
