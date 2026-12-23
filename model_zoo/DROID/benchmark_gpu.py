"""GPU measurement helpers shared by the DROID benchmarks (benchmark_training_variants.py).

``GpuSampler`` polls nvidia-smi in the background; benchmark children run with
``child_environment()`` so TensorFlow allocates GPU memory as needed and nvidia-smi's memory
used is what a run needs, and report ``tf_peak_memory_mib()`` from TensorFlow's allocator.
"""

import glob
import os
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MOVINET_DIR = HERE.parent / 'DROID-MVP' / 'movinet_a2_base'


class GpuSampler:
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


def warm_page_cache(lmdb_dir):
    """Read every LMDB once so neither pipeline pays first-touch disk reads for the other."""
    total = 0
    for path in glob.glob(os.path.join(lmdb_dir, '*', 'data.mdb')):
        with open(path, 'rb') as f:
            while chunk := f.read(1 << 24):
                total += len(chunk)
    return total
