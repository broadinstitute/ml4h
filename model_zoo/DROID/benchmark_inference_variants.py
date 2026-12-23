"""Speed of each DROID inference variant relative to the current baseline recipe.

Runs, on the same synthetic dataset:

  baseline          echo_supervised_inference_recipe                  (compiled tf.function)
  xla               echo_supervised_inference_recipe_xla              (+ XLA jit_compile)
  mixed_precision   echo_supervised_inference_recipe_mixed_precision  (+ float16 encoder)
  xla_mixed_precision echo_supervised_inference_recipe_xla_mixed_precision (+ both)

Each run is a fresh process (see ``benchmark_inference.py``, whose runner this reuses), and the
repeats are interleaved so drift such as GPU clocks or page cache affects every variant alike.
For each variant it reports loop clips/s, the speedup over the baseline, GPU utilisation, and
how far its outputs are from the baseline's.

Output check: for every Parquet file the variant must hold the same rows in the same order,
assign the same class labels, and its numeric columns must satisfy
``max |variant - baseline| / max(1, max |baseline|) <= tolerance``. For probabilities that is
the absolute difference; for embeddings it is relative to their largest magnitude. XLA reorders
floating-point arithmetic, and float16 rounds activations, so each has its own tolerance.

Create the dataset first with make_synthetic_inference_data.py (``--studies 200 --views 8``
gives the 1,600 clips used for the numbers in OPTIMIZATION_TODO.md), then from model_zoo/DROID:

  python benchmark_inference_variants.py --data_dir /data/droid-synth --output /data/droid-variants
"""

import argparse
import json
import os
import statistics
import sys

import benchmark_inference as bench

BASELINE = 'baseline'
VARIANTS = {
    BASELINE: 'echo_supervised_inference_recipe',
    'xla': 'echo_supervised_inference_recipe_xla',
    'mixed_precision': 'echo_supervised_inference_recipe_mixed_precision',
    'xla_mixed_precision': 'echo_supervised_inference_recipe_xla_mixed_precision',
}


def compare_outputs(base_dir, variant_dir, tolerance):
    """Return ``(ok, per-file report lines, largest scaled numeric difference)``."""
    import numpy as np
    import pandas as pd
    base_files, variant_files = bench._prediction_files(base_dir), bench._prediction_files(variant_dir)
    relative = lambda paths, root: [os.path.relpath(p, root) for p in paths]
    if relative(base_files, base_dir) != relative(variant_files, variant_dir):
        return False, ['The two runs wrote different sets of files.'], None
    ok, report, worst = True, [], 0.0
    for base_path, variant_path in zip(base_files, variant_files):
        base, variant = pd.read_parquet(base_path), pd.read_parquet(variant_path)
        name = os.path.relpath(base_path, base_dir)
        if list(base.columns) != list(variant.columns) or len(base) != len(variant) \
                or not (base['sample_id'].values == variant['sample_id'].values).all():
            ok = False
            report.append(f'{name}: columns, row count or sample_id order differ')
            continue
        numeric = [c for c in base.columns if pd.api.types.is_numeric_dtype(base[c])]
        labels = [c for c in base.columns if c not in numeric and c != 'sample_id']
        if numeric:
            b, v = base[numeric].to_numpy(np.float64), variant[numeric].to_numpy(np.float64)
            max_abs = float(np.abs(b - v).max())
            scaled = max_abs / max(1.0, float(np.abs(b).max()))
        else:
            max_abs = scaled = 0.0
        mismatches = int(sum((base[c].astype(str).values != variant[c].astype(str).values).sum() for c in labels))
        file_ok = scaled <= tolerance and mismatches == 0
        ok &= file_ok
        worst = max(worst, scaled)
        report.append(f"{name}: {'OK' if file_ok else 'DIFFERENT'} (max abs diff {max_abs:.2e}, "
                      f'scaled {scaled:.2e}, label mismatches {mismatches}/{len(base) * len(labels)})')
    return ok, report, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True, help='Directory written by make_synthetic_inference_data.py.')
    parser.add_argument('--output', required=True, help='New directory for predictions, logs and results.json.')
    parser.add_argument('--variants', nargs='+', default=[v for v in VARIANTS if v != BASELINE],
                        choices=[v for v in VARIANTS if v != BASELINE], help='Variants to compare with the baseline.')
    parser.add_argument('--repeats', type=int, default=2, help='Runs per variant, interleaved.')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--loader_workers', type=int, default=4)
    parser.add_argument('--prefetch_batches', type=int, default=1)
    parser.add_argument('--movinet_chkp_dir', default=str(bench.DEFAULT_MOVINET_DIR))
    parser.add_argument('--no_embeddings', action='store_true', help='Do not also write encoder embeddings.')
    parser.add_argument('--no_warm_cache', action='store_true', help='Skip reading the LMDBs before the runs.')
    parser.add_argument('--xla_tolerance', type=float, default=1e-3)
    parser.add_argument('--mixed_precision_tolerance', type=float, default=2e-2,
                        help='Also used for xla_mixed_precision.')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    # XLA's reordering is far smaller than float16 rounding, so the combination uses the float16 tolerance.
    tolerances = {'xla': args.xla_tolerance, 'mixed_precision': args.mixed_precision_tolerance,
                  'xla_mixed_precision': args.mixed_precision_tolerance}
    names = [BASELINE] + args.variants

    os.makedirs(args.output, exist_ok=False)  # never mix results from different runs
    if not args.no_warm_cache:
        lmdb_dir = os.path.join(args.data_dir, 'lmdb')
        print(f'Warmed page cache: {bench._warm_page_cache(lmdb_dir) / 2 ** 20:.0f} MiB', flush=True)

    results = []
    with bench._GpuSampler() as sampler:
        if not sampler.available:
            print('nvidia-smi not found; GPU utilisation will not be reported.')
        for repeat in range(args.repeats):
            for name in names:
                result = bench._run(VARIANTS[name], args, repeat, sampler)
                result['variant'] = name
                results.append(result)

    summary = {}
    for name in names:
        runs = [r for r in results if r['variant'] == name]
        util = [r['gpu_util_mean'] for r in runs if r['gpu_util_mean'] is not None]
        summary[name] = dict(
            recipe=VARIANTS[name], clips=runs[0]['clips'],
            loop_clips_per_second=statistics.median(r['loop_clips_per_second'] for r in runs),
            loop_seconds=statistics.median(r['loop_seconds'] for r in runs),
            total_seconds=statistics.median(r['total_seconds'] for r in runs),
            gpu_util_mean=statistics.median(util) if util else None,
        )
    base_speed = summary[BASELINE]['loop_clips_per_second']
    first_output = {r['variant']: r['output_dir'] for r in reversed(results)}
    all_ok = True
    for name in args.variants:
        ok, report, worst = compare_outputs(first_output[BASELINE], first_output[name], tolerances[name])
        summary[name].update(speedup=summary[name]['loop_clips_per_second'] / base_speed,
                             outputs_match=ok, max_scaled_diff=worst, tolerance=tolerances[name],
                             comparison=report)
        all_ok &= ok

    print(f'\n=== Summary: {summary[BASELINE]["clips"]} clips, median over {args.repeats} repeat(s) ===')
    print(f"{'variant':<21}{'clips/s':>9}{'speedup':>9}{'loop s':>9}{'total s':>9}{'GPU util %':>12}"
          f"{'max diff':>10}{'outputs':>9}")
    for name in names:
        s = summary[name]
        util = f"{s['gpu_util_mean']:.0f}" if s['gpu_util_mean'] is not None else 'n/a'
        if name == BASELINE:
            speedup, diff, match = '1.00x', '-', '-'
        else:
            speedup = f"{s['speedup']:.2f}x"
            diff = f"{s['max_scaled_diff']:.1e}" if s['max_scaled_diff'] is not None else 'n/a'
            match = 'PASS' if s['outputs_match'] else 'FAIL'
        print(f"{name:<21}{s['loop_clips_per_second']:>9.1f}{speedup:>9}{s['loop_seconds']:>9.1f}"
              f"{s['total_seconds']:>9.1f}{util:>12}{diff:>10}{match:>9}")
    if not results[0]['gpus_visible']:
        print('WARNING: TensorFlow saw no GPU; these are CPU timings.')
    for name in args.variants:
        print(f"\n--- {name} vs baseline outputs (tolerance {tolerances[name]:g}) ---")
        print('\n'.join(summary[name]['comparison']))

    results_path = os.path.join(args.output, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(dict(arguments=vars(args), summary=summary, runs=results), f, indent=2)
    print(f'\nFull results: {results_path}')
    if not all_ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
