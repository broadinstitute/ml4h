"""The shared embedding pipeline (embedding_pipeline.py, torch_embedding.py, inference_common.py),
with dummy embedders: no model weights or GPU needed.

  TF_USE_LEGACY_KERAS=1 python -m pytest -q test_embedding_pipeline.py

The real models are tested end to end by benchmark_embeddings.py.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_pipeline
from inference_common import inference_patients, inference_sample_ids, select_rows, split_sample_ids
from synthetic_lmdb import generate

FRAMES = 4


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp('embeddings') / 'synthetic'
    rows = generate(root, studies=3, views=3, frames=12, size=embedding_pipeline.FRAME_SIZE)
    wide = pd.read_parquet(root / 'wide.pq')
    wide.loc[wide.index[-1], 'view_prediction'] = 0  # one clip of another view, for the filter test
    wide.to_parquet(root / 'wide.pq', index=False)
    splits = json.loads((root / 'splits.json').read_text())
    splits['patient_test'] = splits['patient_train'] + splits['patient_valid']
    (root / 'splits.json').write_text(json.dumps(splits))
    return root, [row['sample_id'] for row in rows]


def parse(data, *extra, frames=FRAMES):
    root, _ = data
    parser = embedding_pipeline.add_arguments(argparse.ArgumentParser(), n_frames=frames, skip_modulo=2,
                                              batch_size=2)
    return parser.parse_args(['--wide_file', str(root / 'wide.pq'), '--lmdb_folder', str(root / 'lmdb'),
                              '--output_dir', str(root / 'out'), '--loader_workers', '2', *extra])


class MeanEmbedder:
    """Embedding = each frame's mean pixel: deterministic and different for every clip."""

    def __init__(self, n_frames=FRAMES, name='dummy'):
        self.name, self.dim, self.n_frames = name, n_frames, n_frames
        self.batch_shapes = []

    def embed(self, clips):
        clips = np.asarray(clips)
        self.batch_shapes.append(clips.shape)
        return clips.reshape(len(clips), self.n_frames, -1).mean(-1).astype(np.float32)

    def to_numpy(self, result):
        return result

    def info(self):
        return {}

    def peak_memory_mib(self):
        return None


def read_output(args, embedder):
    folder = Path(embedding_pipeline.output_folder(args, embedder))
    return (pd.read_parquet(folder / f'embedding_{args.split_idx}.pq'),
            pd.read_csv(folder / f'skipped_{args.split_idx}.csv'),
            json.loads((folder / f'embedding_info_{args.split_idx}.json').read_text()))


def test_run_writes_one_row_per_clip_in_order_with_padding(data):
    _, sample_ids = data
    args = parse(data, '--batch_size', '4')
    embedder = MeanEmbedder()
    stats = embedding_pipeline.run(args, embedder)
    frame, skipped, info = read_output(args, embedder)
    assert frame['sample_id'].tolist() == sorted(sample_ids)
    assert list(frame.columns[1:]) == [f'embedding_{i}' for i in range(FRAMES)]
    assert frame.dtypes.iloc[1] == np.float32
    # 9 clips in batches of 4: the last batch of 1 is padded to 4 and its padding dropped.
    assert all(shape[0] == 4 for shape in embedder.batch_shapes)
    assert embedder.batch_shapes[0][1:] == (FRAMES, 224, 224, 1)
    assert skipped.empty and stats['clips'] == len(sample_ids) and stats['skipped'] == 0
    assert info['dim'] == FRAMES and info['stats']['clips'] == len(sample_ids)
    assert stats['clips_per_second'] > 0 and 0 <= stats['loader_wait_fraction'] <= 1


def test_embeddings_do_not_depend_on_batch_size(data):
    outputs = []
    for batch_size in (1, 3, 16):
        args = parse(data, '--batch_size', str(batch_size), '--output_dir', str(data[0] / f'out_b{batch_size}'))
        embedding_pipeline.run(args, MeanEmbedder())
        outputs.append(read_output(args, MeanEmbedder())[0].set_index('sample_id'))
    for other in outputs[1:]:
        pd.testing.assert_frame_equal(outputs[0], other)


def test_unreadable_clip_is_skipped_and_listed(data):
    root, sample_ids = data
    wide = pd.read_parquet(root / 'wide.pq')
    missing = sample_ids[0].rsplit('_', 1)[0] + '_missing.dcm'
    broken = root / 'wide_missing.pq'
    pd.concat([wide, wide.iloc[[0]].assign(sample_id=missing)]).to_parquet(broken, index=False)
    args = parse(data, '--wide_file', str(broken), '--output_dir', str(root / 'out_skip'))
    embedder = MeanEmbedder()
    stats = embedding_pipeline.run(args, embedder)
    frame, skipped, _ = read_output(args, embedder)
    assert missing not in set(frame['sample_id']) and len(frame) == len(sample_ids)
    assert skipped['sample_id'].tolist() == [missing] and stats['skipped'] == 1


def test_filters_splits_and_max_samples(data):
    _, sample_ids = data
    wide, ids = embedding_pipeline.select_samples(parse(data, '-v', 'A4C'))
    assert len(ids) == len(sample_ids) - 1 and (wide['view_prediction'] == 9).all()
    _, ids = embedding_pipeline.select_samples(parse(data, '--splits_file', str(data[0] / 'splits.json'),
                                                     '--n_splits', '2', '--split_idx', '1'))
    assert ids == [str(i) for i in np.array_split(sorted(sample_ids), 2)[1]]
    _, ids = embedding_pipeline.select_samples(parse(data, '--max_samples', '3'))
    assert ids == sorted(sample_ids)[:3]


def test_image_models_load_a_single_frame(data):
    args = parse(data, '--start_frame', '5', frames=1)
    embedder = MeanEmbedder(n_frames=1, name='single_frame')
    embedding_pipeline.run(args, embedder)
    assert embedder.batch_shapes[0][1:] == (1, 224, 224, 1)


def test_recipe_selection_helpers_match_the_former_inline_code():
    wide = pd.DataFrame(dict(sample_id=['1_10_a', '2_20_b', '3_30_c', '4_40_d'],
                             view_prediction=[9, 9, 0, 9], doppler_prediction=[0, 1, 0, 0],
                             quality_prediction=[0, 0, 0, 0], canonical_prediction=[0, 0, 0, 0]))
    selected = select_rows(wide, ['A4C'], ['standard'], ['good'], ['on_axis'])
    assert selected['sample_id'].tolist() == ['1_10_a', '4_40_d']
    assert select_rows(wide).equals(wide)
    splits = dict(patient_train=[1, 2], patient_valid=[3], patient_internal_test=[4], patient_test=[2, 4])
    assert inference_patients(splits, '/data/trainvalid_lmdb') == {1, 2, 3, 4}
    assert inference_patients(splits, '/data/test_lmdb') == {2, 4}
    assert inference_patients(splits, '/data/trainvalid', n_train_patients='0.5') == {1, 4}
    assert inference_sample_ids(['4_40_d', '1_10_a', '2_20_b'], {1, 4}) == ['1_10_a', '4_40_d']
    assert split_sample_ids(['a', 'b', 'c'], 1, 2) == ['c']


torch = pytest.importorskip('torch')


def test_torch_preprocessing():
    from torch_embedding import preprocess
    clips = torch.zeros((1, 2, 224, 224, 1), dtype=torch.uint8)
    clips[..., :22, :, :] = 255  # top 22 rows: removed by crop_zoom=0.1 (int(224 * 0.1) = 22)
    out = preprocess(clips, size=112, mean=(0.5, 0.5, 0.5), std=(0.5, 0.25, 0.5), crop_zoom=0.1)
    assert out.shape == (1, 2, 3, 112, 112)
    assert torch.allclose(out[:, :, 0], torch.full_like(out[:, :, 0], -1.0))
    assert torch.allclose(out[:, :, 1], torch.full_like(out[:, :, 1], -2.0))
    out = preprocess(clips, size=224, mean=(0, 0, 0), std=(1, 1, 1))
    assert torch.equal(out[0, 0, :, :22], torch.ones_like(out[0, 0, :, :22]))  # no crop, no resize


def test_torch_embedder_matches_its_forward_function(data):
    from torch_embedding import TorchEmbedder, preprocess
    model = torch.nn.Sequential(torch.nn.Flatten(2), torch.nn.LazyLinear(5))
    model(torch.zeros(1, FRAMES, 3 * 32 * 32))

    def forward(clips):  # (B, T, 3, 32, 32) -> (B, 5)
        return model(clips).mean(1)

    preprocessing = dict(size=32, mean=(0.4, 0.4, 0.4), std=(0.2, 0.2, 0.2), crop_zoom=0.0)
    embedder = TorchEmbedder('tiny', 5, FRAMES, model, forward, preprocessing, torch.device('cpu'), 'float16')
    clips = np.random.default_rng(0).integers(0, 256, (3, FRAMES, 224, 224, 1), dtype=np.uint8)
    got = embedder.to_numpy(embedder.embed(clips))
    with torch.no_grad():
        expected = forward(preprocess(torch.from_numpy(clips), **preprocessing)).numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    assert got.dtype == np.float32 and embedder.info()['compute'] == 'float32'  # no autocast on CPU
    args = parse(data, '--output_dir', str(data[0] / 'out_torch'))
    assert embedding_pipeline.run(args, embedder)['clips'] == 9
