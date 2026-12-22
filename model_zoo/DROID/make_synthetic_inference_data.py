"""Create a synthetic DROID inference dataset plus a run directory for the DROID-MVP weights.

Everything is generated; no clinical data is read. The output directory holds:

  lmdb/<study>.lmdb     one LMDB per study, each key a whole MJPEG AVI (the production layout)
  wide.pq               one row per clip with the view/doppler/quality/canonical columns
  splits.json           every synthetic patient is in ``patient_test``
  run/model/chkp.*      copy of the DROID-MVP checkpoint
  run/model_params.json, run/classification_class_label_mapping_per_output.json
                        head configuration the inference recipes read next to the checkpoint

Run inside the DROID container from model_zoo/DROID:

  python make_synthetic_inference_data.py --output /data/droid-synth --studies 64 --views 8
"""

import argparse
import json
import os
import shutil
from multiprocessing import Pool
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd

from synthetic_lmdb import make_avi

DROID_MVP_DIR = Path(__file__).resolve().parent.parent / 'DROID-MVP'
MVP_CLASSES = {
    'mvp_status_binary': ['MVP', 'Not MVP'],
    'mvp_status_detailed': [
        'Anterior', 'Bileaflet', 'Not MVP', 'Posterior', 'Superior Displacement',
        'MVP not otherwise specified',
    ],
}
# A4C / standard / good / on_axis in echo_defines.category_dictionaries.
VIEW, DOPPLER, QUALITY, CANONICAL = 9, 0, 0, 0


CHECKPOINT_FILES = ('checkpoint', 'chkp.index', 'chkp.data-00000-of-00001')


def check_checkpoint(checkpoint_dir):
    """Fail before anything is written if the weights are absent or still git-lfs pointers."""
    for name in CHECKPOINT_FILES:
        if not (checkpoint_dir / name).is_file():
            raise FileNotFoundError(f'{checkpoint_dir / name} is missing.')
    if (checkpoint_dir / 'chkp.index').stat().st_size < 10000:
        raise FileNotFoundError(
            f'{checkpoint_dir} holds git-lfs pointers, not weights; run `git lfs pull` for model_zoo/DROID-MVP.')


def _write_study(job):
    lmdb_root, study_idx, views, min_frames, max_frames, size, seed = job
    patient, study = 100000 + study_idx, 200000 + study_idx
    rng = np.random.default_rng(seed + study_idx)
    folder = os.path.join(lmdb_root, f'{study}.lmdb')
    rows, log = [], []
    # Like echo_to_lmdb.py: one write transaction per study.
    with lmdb.open(folder, map_size=2 ** 32 - 1) as env:
        with env.begin(write=True) as txn:
            for view_idx in range(views):
                view = f'clip{view_idx:03d}.dcm'
                frames = int(rng.integers(min_frames, max_frames + 1))
                txn.put(view.encode(), make_avi(frames, size, seed + study_idx * views + view_idx))
                log.append(dict(study=study, view=view, log='synthetic', stored=True))
                rows.append(dict(
                    sample_id=f'{patient}_{study}_{view}', n_frames=frames,
                    view_prediction=VIEW, doppler_prediction=DOPPLER,
                    quality_prediction=QUALITY, canonical_prediction=CANONICAL,
                ))
    pd.DataFrame(log).to_parquet(os.path.join(folder, f'log_{study}.pq'), index=False)
    return rows


def write_run_dir(run_dir, checkpoint_dir, n_input_frames, skip_modulo):
    """Lay the DROID-MVP checkpoint out as ``<run>/model/chkp`` with the files a training run records."""
    model_dir = run_dir / 'model'
    model_dir.mkdir(parents=True)
    for name in CHECKPOINT_FILES:
        shutil.copyfile(checkpoint_dir / name, model_dir / name)
    labels = list(MVP_CLASSES)
    (run_dir / 'model_params.json').write_text(json.dumps({
        'output_labels': labels,
        'output_labels_types': 'c',
        'selected_views': ['A4C'],
        'selected_doppler': ['standard'],
        'selected_quality': ['good'],
        'selected_canonical': ['on_axis'],
        'n_input_frames': n_input_frames,
        'skip_modulo': skip_modulo,
        'add_separate_dense_reg': False,
        'add_separate_dense_cls': False,
        'survival_task': [],
    }, indent=2))
    mapping = {label: {name: index for index, name in enumerate(names)} for label, names in MVP_CLASSES.items()}
    mapping['cls_output_order'] = labels
    (run_dir / 'classification_class_label_mapping_per_output.json').write_text(json.dumps(mapping, indent=2))


def generate(output, studies, views, min_frames, max_frames, size, seed, processes,
             checkpoint_dir, n_input_frames, skip_modulo):
    root = Path(output)
    check_checkpoint(Path(checkpoint_dir))
    if root.exists():
        raise FileExistsError(
            f'{root} already exists (possibly left by a failed run); remove it or choose another --output.')
    root.mkdir(parents=True)
    lmdb_root = root / 'lmdb'
    lmdb_root.mkdir()
    write_run_dir(root / 'run', Path(checkpoint_dir), n_input_frames, skip_modulo)

    jobs = [(str(lmdb_root), i, views, min_frames, max_frames, size, seed) for i in range(studies)]
    rows = []
    with Pool(processes) as pool:
        for done, study_rows in enumerate(pool.imap(_write_study, jobs), 1):
            rows.extend(study_rows)
            if done % 50 == 0 or done == studies:
                print(f'{done}/{studies} studies written', flush=True)

    pd.DataFrame(rows).to_parquet(root / 'wide.pq', index=False)
    patients = list(range(100000, 100000 + studies))
    (root / 'splits.json').write_text(json.dumps(
        dict(patient_train=[], patient_valid=[], patient_test=patients)))
    lmdb_bytes = sum(f.stat().st_size for f in lmdb_root.glob('*/data.mdb'))
    (root / 'manifest.json').write_text(json.dumps(dict(
        synthetic=True, studies=studies, views=views, samples=len(rows), size=size, seed=seed,
        min_frames=min_frames, max_frames=max_frames, codec='mjpeg', container='avi',
        lmdb_bytes=lmdb_bytes, n_input_frames=n_input_frames, skip_modulo=skip_modulo,
    ), indent=2))
    return len(rows), lmdb_bytes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True, help='New directory; never overwrites.')
    parser.add_argument('--studies', type=int, default=64)
    parser.add_argument('--views', type=int, default=8, help='Clips per study.')
    parser.add_argument('--min_frames', type=int, default=60)
    parser.add_argument('--max_frames', type=int, default=180)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--processes', type=int, default=os.cpu_count())
    parser.add_argument('--checkpoint_dir', default=str(DROID_MVP_DIR / 'droid_mvp_checkpoint'),
                        help='Directory holding the DROID-MVP chkp.* files.')
    parser.add_argument('--n_input_frames', type=int, default=16, help='Recorded in model_params.json.')
    parser.add_argument('--skip_modulo', type=int, default=4, help='Recorded in model_params.json.')
    args = parser.parse_args()
    if min(args.studies, args.views, args.min_frames, args.size, args.processes) <= 0 \
            or args.max_frames < args.min_frames:
        parser.error('Counts must be positive and max_frames >= min_frames.')
    n, size_bytes = generate(
        args.output, args.studies, args.views, args.min_frames, args.max_frames, args.size, args.seed,
        args.processes, args.checkpoint_dir, args.n_input_frames, args.skip_modulo)
    print(f'Created {n} synthetic clips ({size_bytes / 2 ** 20:.0f} MiB of LMDB) in {args.output}')
