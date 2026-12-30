"""Test and benchmark the foundation-model embedding pipelines: correctness, batch-size scaling,
maximum batch size and whether data loading limits the GPU.

For each model (``--models``, default all seven), on a dataset made by
make_synthetic_inference_data.py, in fresh processes:

1. loader      the data pipeline alone (``embedding_pipeline.make_loader`` with the model's frame
               count and stride): the most clips/s the loader can deliver to any model.
2. per batch size, ascending until one runs out of GPU memory:
     model     the model alone on a random batch already in memory, repeated for
               ``--model_seconds``: the most clips/s the GPU can embed (no loader).
     e2e       the model's real inference script (``embedding_pipeline.run``) end to end on
               ``--samples`` clips: loader, GPU and Parquet output. Skipped when the dataset holds
               fewer than 3 batches.
   nvidia-smi is sampled throughout, so each phase reports mean GPU utilisation, and peak memory
   comes from the framework's allocator (children allocate GPU memory as they need it).
3. precision   the smallest batch size again with ``--precision float32`` (e2e on the first 64
               clips), compared with the float16 run: cosine similarity per clip.

Checks (any failure is listed at the end and the exit code is 1): every e2e run writes one row
per loaded clip, with ``embedding_0..D-1`` matching the model's dimension, all finite, and not
the same for every clip; embeddings at each batch size match the smallest batch size's (cosine
>= 0.99; float16 rounding differs slightly between batch sizes); float16 matches float32
(cosine >= 0.99).

Reading the results, per model:

  max batch     the largest batch size that ran; the next one ran out of memory (or was not tried)
  best batch    the batch size with the highest e2e clips/s (the smallest within 5% of it)
  bottleneck    e2e >= 90% of model-only clips/s: GPU-bound, the loader keeps up.
                Otherwise, if the loader alone is not much faster than e2e: loader-bound (add CPUs
                or --loader_workers, or cache decoded clips). Otherwise: overhead between the two
                (copies, synchronisation); the loader is fast enough on its own.
  loader wait   the fraction of the e2e run the inference loop spent waiting for the next batch.

From model_zoo/DROID, in the droid-embeddings image on the T4:

  python make_synthetic_inference_data.py --output /data/droid-synth --studies 128 --views 8
  python benchmark_embeddings.py --data_dir /data/droid-synth --output /data/emb-bench

Model-specific options pass through, e.g. ``--model_args image_vit="--preset dinov2_vitb14"``
``--model_args vjepa="--resolution 384"``. ``--random_weights`` tests the pipeline without
downloading any weights (the timings are still valid; the embeddings are meaningless).
"""

import argparse
import importlib.util
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import benchmark_gpu as bench

HERE = Path(__file__).resolve().parent
MODELS = {
    'movinet': 'movinet_embeddings/movinet_embedding_inference.py',
    'image_vit': 'image_vit_embeddings/image_vit_embedding_inference.py',
    'vjepa': 'vjepa_embeddings/vjepa_embedding_inference.py',
    'videoprism': 'videoprism_embeddings/videoprism_embedding_inference.py',
    'echoprime': 'echoprime_embeddings/echoprime_embedding_inference.py',
    'panecho': 'panecho_embeddings/panecho_embedding_inference.py',
    'echoclip': 'echoclip_embeddings/echoclip_embedding_inference.py',
}
DEFAULT_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
OOM_MARKERS = ('ResourceExhaustedError', 'OOM when allocating', 'out of memory', 'Out of memory',
               'OutOfMemoryError', 'RESOURCE_EXHAUSTED', 'failed to allocate')
LOADER_BATCH = 32
COSINE_MIN = 0.99
PRECISION_CLIPS = 64


# ----------------------------------------------------------------------------- child processes

def load_module(model):
    path = HERE / MODELS[model]
    spec = importlib.util.spec_from_file_location(f'{model}_embedding_inference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _child(argv):
    """``--child <loader|model> <model> <result.json> <script args...>``: one measurement."""
    mode, model, result_path, script_args = argv[0], argv[1], argv[2], argv[3:]
    sys.path.insert(0, str(HERE))
    import logging
    logging.basicConfig(level=logging.INFO)
    import embedding_pipeline
    module = load_module(model)
    args = module.build_parser().parse_args(script_args)
    result = {}
    if mode == 'loader':
        import numpy as np
        embedding_pipeline.configure_devices(args, tensorflow_gpu=False)
        _, sample_ids = embedding_pipeline.select_samples(args)
        timer = embedding_pipeline.Timer()
        for ids, clips in timer.timed(embedding_pipeline.make_loader(args, sample_ids, args.n_input_frames)):
            np.asarray(clips)
            timer.batch_done(len(ids))
        result = timer.summary()
    else:
        device = embedding_pipeline.configure_devices(args, module.TENSORFLOW_GPU)
        embedding_pipeline.seed_weights()
        embedder = module.build_embedder(args, device)
        result.update(dim=embedder.dim, gpu_index=device)
        if not args.skip_model_timing:
            result.update(embedding_pipeline.time_model(embedder, args.batch_size, seconds=args.model_seconds))
            result['model_peak_memory_mib'] = embedder.peak_memory_mib()
        if not args.skip_e2e:
            stats = embedding_pipeline.run(args, embedder)
            result.update(e2e=stats, output_folder=embedding_pipeline.output_folder(args, embedder))
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)


# ----------------------------------------------------------------------------- parent

class Runner:
    def __init__(self, args, sampler):
        self.args = args
        self.sampler = sampler
        self.data = Path(args.data_dir)
        self.out = Path(args.output)
        self.loader_cache = {}  # (frames, stride) -> loader-only clips/s

    def script_args(self, model, batch_size, tag, extra=()):
        a = self.args
        argv = ['--wide_file', str(self.data / 'wide.pq'), '--lmdb_folder', str(self.data / 'lmdb'),
                '--output_dir', str(self.out / 'runs' / model / tag), '--batch_size', str(batch_size),
                '--loader_workers', str(a.loader_workers), '--prefetch_batches', str(a.prefetch_batches),
                '--max_samples', str(a.samples)]
        if a.random_weights:
            argv.append('--random_weights')
        return argv + shlex.split(a.model_args.get(model, '')) + list(extra)

    def child(self, mode, model, tag, script_args):
        log_path = self.out / 'logs' / f'{model}_{tag}.log'
        result_path = self.out / 'logs' / f'{model}_{tag}.json'
        command = [sys.executable, str(Path(__file__).resolve()), '--child', mode, model, str(result_path),
                   *script_args]
        env = dict(bench.child_environment(), XLA_PYTHON_CLIENT_PREALLOCATE='false')
        print(f'  [{model} {tag}] running (log: {log_path})', flush=True)
        start = time.time()
        with open(log_path, 'w') as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env=env).returncode
        result = dict(seconds=time.time() - start, log=str(log_path))
        if code != 0:
            text = log_path.read_text(errors='replace')
            if any(marker in text for marker in OOM_MARKERS):
                return dict(result, status='OOM')
            tail = ''.join(text.splitlines(keepends=True)[-30:])
            return dict(result, status='failed', error=f'exit {code}; last log lines:\n{tail}')
        with open(result_path) as f:
            result.update(json.load(f), status='ok')
        return result

    def gpu(self, start, end):
        summary = self.sampler.summary(start, end)
        return dict(gpu_util=summary['gpu_util_mean'], gpu_mem_used_peak_mib=summary['gpu_mem_used_peak_mib'])


def read_embeddings(folder):
    import pandas as pd
    frame = pd.read_parquet(os.path.join(folder, 'embedding_0.pq'))
    return frame.set_index('sample_id')


def cosine(a, b):
    import numpy as np
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return (a * b).sum(1)


def check_run(model, run, failures):
    """Validate one e2e run's Parquet output; return its embeddings."""
    import numpy as np
    frame = read_embeddings(run['output_folder'])
    e2e = run['e2e']
    values = frame.to_numpy()
    expected_rows = e2e['samples'] - e2e['skipped']
    problems = []
    if len(frame) != expected_rows:
        problems.append(f'{len(frame)} rows, expected {expected_rows}')
    if values.shape[1] != run['dim'] or list(frame.columns) != [f'embedding_{i}' for i in range(run['dim'])]:
        problems.append(f'columns do not match a {run["dim"]}-d embedding')
    if not np.isfinite(values).all():
        problems.append('non-finite values')
    if len(frame) > 1 and not (values.std(axis=0) > 0).any():
        problems.append('every clip has the same embedding')
    if e2e['skipped']:
        problems.append(f'{e2e["skipped"]} clips could not be read')
    for problem in problems:
        failures.append(f'{model} batch {run["batch_size"]}: {problem}')
    return frame


def bottleneck(e2e_rate, model_rate, loader_rate):
    if not (e2e_rate and model_rate):
        return 'n/a'
    if e2e_rate >= 0.9 * model_rate:
        return 'GPU-bound (loader keeps up)'
    if loader_rate and loader_rate <= 1.15 * e2e_rate:
        return f'loader-bound (loader alone {loader_rate:.0f} clips/s)'
    return 'overhead between loader and GPU (loader alone is fast enough)'


def benchmark_model(model, runner, args, failures):
    print(f'\n=== {model}', flush=True)
    module_defaults = load_module(model).build_parser().parse_args(runner.script_args(model, 1, 'defaults'))
    frames, stride = module_defaults.n_input_frames, module_defaults.skip_modulo
    available = min(args.samples or 10 ** 9, len(_dataset_ids(args.data_dir)))

    loader_key = (frames, stride)
    if loader_key not in runner.loader_cache:
        # At least 4 batches, so the first (excluded from the timing) is a small part.
        loader_batch = max(1, min(LOADER_BATCH, available // 4))
        result = runner.child('loader', model, f'loader_f{frames}_s{stride}',
                              runner.script_args(model, loader_batch, 'loader'))
        runner.loader_cache[loader_key] = result.get('clips_per_second') if result['status'] == 'ok' else None
        if result['status'] != 'ok':
            failures.append(f'{model} loader: {result.get("error", result["status"])}')
    loader_rate = runner.loader_cache[loader_key]
    print(f'  loader alone ({frames} frames, stride {stride}): '
          f'{loader_rate:.1f} clips/s' if loader_rate else '  loader alone: failed', flush=True)

    runs, embeddings = [], {}
    for batch_size in args.batch_sizes:
        extra = ['--model_seconds', str(args.model_seconds)]
        e2e = available >= 3 * batch_size
        if not e2e:
            extra.append('--skip_e2e')
        result = runner.child('model', model, f'batch{batch_size}', runner.script_args(model, batch_size,
                                                                                         f'batch{batch_size}', extra))
        result['batch_size'] = batch_size
        if result['status'] == 'ok':
            result.update({f'model_{k}': v for k, v in runner.gpu(result['model_start'], result['model_end']).items()})
            if e2e:
                stats = result['e2e']
                if stats.get('measured_start'):
                    result.update({f'e2e_{k}': v for k, v in
                                   runner.gpu(stats['measured_start'], stats['measured_end']).items()})
                embeddings[batch_size] = check_run(model, result, failures)
        runs.append(result)
        print('  ' + run_line(result, loader_rate), flush=True)
        if result['status'] == 'OOM':
            break
        if result['status'] == 'failed':
            failures.append(f'{model} batch {batch_size} failed: {result["error"]}')
            break

    # Batch-size consistency against the smallest batch size's embeddings.
    if embeddings:
        base_batch = min(embeddings)
        base = embeddings[base_batch]
        for batch_size, frame in embeddings.items():
            if batch_size == base_batch:
                continue
            common = base.index.intersection(frame.index)
            similarity = cosine(base.loc[common].to_numpy(), frame.loc[common].to_numpy()).min()
            next(r for r in runs if r['batch_size'] == batch_size)['cosine_vs_smallest_batch'] = float(similarity)
            if similarity < COSINE_MIN:
                failures.append(f'{model}: batch {batch_size} embeddings differ from batch {base_batch} '
                                f'(min cosine {similarity:.4f})')

    precision = None
    if embeddings and not args.skip_precision_check:
        base_batch = min(embeddings)
        result = runner.child('model', model, 'float32', runner.script_args(
            model, base_batch, 'float32', ['--precision', 'float32', '--skip_model_timing',
                                           '--max_samples', str(min(PRECISION_CLIPS, available))]))
        if result['status'] == 'ok':
            frame32 = read_embeddings(result['output_folder'])
            frame16 = embeddings[base_batch]
            common = frame32.index.intersection(frame16.index)
            similarity = cosine(frame16.loc[common].to_numpy(), frame32.loc[common].to_numpy())
            precision = dict(min_cosine=float(similarity.min()), mean_cosine=float(similarity.mean()),
                             clips=len(common))
            print(f'  float16 vs float32 ({len(common)} clips): cosine min {similarity.min():.5f}, '
                  f'mean {similarity.mean():.5f}', flush=True)
            if similarity.min() < COSINE_MIN:
                failures.append(f'{model}: float16 embeddings differ from float32 (min cosine {similarity.min():.4f}); '
                                'use --precision float32 for this model')
        else:
            failures.append(f'{model} float32 run: {result.get("error", result["status"])}')

    ok = [r for r in runs if r['status'] == 'ok']
    with_e2e = [r for r in ok if r.get('e2e', {}).get('clips_per_second')]
    summary = dict(model=model, frames=frames, stride=stride, loader_clips_per_second=loader_rate,
                   max_batch_size=max((r['batch_size'] for r in ok), default=None),
                   oom_at=next((r['batch_size'] for r in runs if r['status'] == 'OOM'), None),
                   dim=ok[0]['dim'] if ok else None, precision_check=precision)
    if with_e2e:
        top = max(r['e2e']['clips_per_second'] for r in with_e2e)
        best = min((r for r in with_e2e if r['e2e']['clips_per_second'] >= 0.95 * top), key=lambda r: r['batch_size'])
        summary.update(best_batch_size=best['batch_size'], best_e2e_clips_per_second=best['e2e']['clips_per_second'],
                       best_model_clips_per_second=best.get('model_clips_per_second'),
                       best_gpu_util=best.get('e2e_gpu_util'),
                       best_loader_wait=best['e2e'].get('loader_wait_fraction'),
                       bottleneck=bottleneck(best['e2e']['clips_per_second'], best.get('model_clips_per_second'),
                                             loader_rate))
    return dict(summary=summary, runs=runs)


def run_line(r, loader_rate):
    if r['status'] != 'ok':
        return f"batch {r['batch_size']:>4}: {r['status']}"
    e2e = r.get('e2e', {})

    def fmt(value, spec, scale=1.0, suffix=''):
        return 'n/a' if value is None else f'{value * scale:{spec}}{suffix}'

    text = (f"batch {r['batch_size']:>4}: model {fmt(r.get('model_clips_per_second'), '.1f')} clips/s "
            f"(GPU {fmt(r.get('model_gpu_util'), '.0f', suffix='%')}), "
            f"peak {fmt(r.get('model_peak_memory_mib'), '.2f', 1 / 1024)} GiB")
    if e2e.get('clips_per_second'):
        text += (f"; e2e {e2e['clips_per_second']:.1f} clips/s (GPU {fmt(r.get('e2e_gpu_util'), '.0f', suffix='%')}, "
                 f"loader wait {fmt(e2e.get('loader_wait_fraction'), '.0f', 100, '%')})")
    elif r.get('e2e') is None:
        text += '; e2e skipped (dataset holds < 3 batches)'
    return text


def _dataset_ids(data_dir):
    import pandas as pd
    return pd.read_parquet(os.path.join(data_dir, 'wide.pq'), columns=['sample_id'])['sample_id']


def print_summary(results, failures):
    print('\n=== Summary (T4 GPU utilisation from nvidia-smi; clips/s after the first, compiling batch)')
    header = (f"{'model':<11}{'dim':>5}{'frames':>7}{'max batch':>10}{'best batch':>11}{'e2e c/s':>9}"
              f"{'model c/s':>10}{'loader c/s':>11}{'GPU %':>7}{'wait %':>8}  bottleneck")
    print(header)
    for result in results:
        s = result['summary']

        def cell(key, width, spec='.1f', scale=1.0):
            value = s.get(key)
            if value is None:
                return f"{'n/a':>{width}}"
            return f'{value * scale if scale != 1.0 else value:>{width}{spec}}'

        print(f"{s['model']:<11}{cell('dim', 5, 'd')}{cell('frames', 7, 'd')}{cell('max_batch_size', 10, 'd')}"
              f"{cell('best_batch_size', 11, 'd')}{cell('best_e2e_clips_per_second', 9)}"
              f"{cell('best_model_clips_per_second', 10)}{cell('loader_clips_per_second', 11)}"
              f"{cell('best_gpu_util', 7, '.0f')}{cell('best_loader_wait', 8, '.0f', 100)}  {s.get('bottleneck', 'n/a')}")
    print('\nmax batch: largest that fit in GPU memory' + ' (the next size ran out of memory)' * any(
        r['summary'].get('oom_at') for r in results) + '; best batch: highest end-to-end throughput.')
    if failures:
        print(f'\n{len(failures)} check(s) FAILED:')
        for failure in failures:
            print(f'  - {failure}')
    else:
        print('\nAll checks passed.')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        return _child(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True, help='Directory written by make_synthetic_inference_data.py.')
    parser.add_argument('--output', required=True, help='New directory for runs, logs and results.json.')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--batch_sizes', type=int, nargs='+', default=DEFAULT_BATCH_SIZES,
                        help='Tried in increasing order until one runs out of GPU memory.')
    parser.add_argument('--samples', type=int, default=512, help='Clips per end-to-end run (0 = all).')
    parser.add_argument('--model_seconds', type=float, default=15.0, help='Duration of each model-only timing.')
    parser.add_argument('--loader_workers', type=int, default=4)
    parser.add_argument('--prefetch_batches', type=int, default=2)
    parser.add_argument('--model_args', action='append', default=[], metavar='MODEL="ARGS"',
                        help='Extra arguments for one model\'s script, e.g. image_vit="--preset clip_vitb16".')
    parser.add_argument('--random_weights', action='store_true', help='Do not download weights (pipeline test).')
    parser.add_argument('--skip_precision_check', action='store_true')
    parser.add_argument('--no_warm_cache', action='store_true', help='Skip reading the LMDBs before the runs.')
    args = parser.parse_args()
    model_args = {}
    for item in args.model_args:
        name, _, value = item.partition('=')
        if name not in MODELS:
            parser.error(f'--model_args: unknown model {name!r}')
        model_args[name] = value
    args.model_args = model_args
    args.batch_sizes = sorted(set(args.batch_sizes))
    if min(args.batch_sizes) < 1:
        parser.error('--batch_sizes must be positive')

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)  # never mix results from different runs
    (out / 'logs').mkdir()
    if not args.no_warm_cache:
        print(f'Warmed page cache: {bench.warm_page_cache(os.path.join(args.data_dir, "lmdb")) / 2 ** 20:.0f} MiB')

    failures, results = [], []
    with bench.GpuSampler() as sampler:
        if not sampler.available:
            print('nvidia-smi not found: no GPU utilisation; timings are CPU timings.')
        runner = Runner(args, sampler)
        for model in args.models:
            results.append(benchmark_model(model, runner, args, failures))
            with open(out / 'results.json', 'w') as f:  # rewritten after each model: partial results survive
                json.dump(dict(arguments=vars(args), results=results, failures=failures), f, indent=2, default=str)
    print_summary(results, failures)
    print(f'\nFull results: {out / "results.json"}; logs in {out / "logs"}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
