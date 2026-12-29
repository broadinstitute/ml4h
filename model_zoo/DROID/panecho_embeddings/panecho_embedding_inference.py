"""PanEcho video embeddings (768-d) for DROID LMDB echo clips.

PanEcho (Holste et al., JAMA 2025; https://github.com/CarDS-Yale/PanEcho) is a multi-task echo
interpretation model. Its video backbone, used here (``torch.hub.load(..., 'PanEcho',
backbone_only=True)``), runs a ConvNeXt-Tiny on every frame, a 4-layer temporal transformer over
the frame features (sinusoidal time encoding), and averages over time: one 768-d vector per clip.

PanEcho's architecture code is AGPL-3.0, so it is not copied here: ``FrameTransformer`` is
imported from a PanEcho checkout (``--panecho_repo``, default ``$PANECHO_REPO`` or
``/opt/PanEcho``, which the droid-embeddings image clones at a pinned commit). The model is built
the way PanEcho's ``hubconf.py`` does, but only the backbone's weights are loaded (the 39 task
heads are dropped) and the task list is not fetched from GitHub. Building the ConvNeXt also
downloads torchvision's ImageNet weights once (PanEcho's code asks for them); the PanEcho
checkpoint then replaces them.

Preprocessing follows PanEcho's evaluation loader: 16 consecutive frames (stride 1), frames
resized to 256 and centre-cropped to 224 (here: 6.25% cropped from each side of the 224 x 224
LMDB frame, then resized back to 224), scaled to [0, 1] and normalised with ImageNet mean/std.

Weights: https://github.com/CarDS-Yale/PanEcho/releases/download/v1.0/panecho.pt (505 MB, cached
in ``$TORCH_HOME/hub/checkpoints``), CC BY-NC-SA 4.0 (non-commercial).

From model_zoo/DROID, in the droid-embeddings image:

  python panecho_embeddings/panecho_embedding_inference.py \
      --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json --output_dir OUT
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # model_zoo/DROID

if __name__ == '__main__':
    import run_logging  # before the other imports, so their messages reach the log
    run_logging.start()

import argparse
import os
from contextlib import contextmanager

import torch

import embedding_pipeline
from torch_embedding import IMAGENET_MEAN, IMAGENET_STD, TorchEmbedder, cached_download, torch_device

TENSORFLOW_GPU = False
WEIGHTS_URL = 'https://github.com/CarDS-Yale/PanEcho/releases/download/v1.0/panecho.pt'
EMBEDDING_DIM = 768
# hubconf.py's PanEcho architecture.
ARCH, N_HEADS, N_LAYERS, DROPOUT, POOLING = 'convnext_tiny', 8, 4, 0.0, 'mean'
# 256 -> centre crop 224 removes (256 - 224) / 2 / 256 of each side.
CROP_ZOOM = (256 - 224) / 2 / 256


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=16, skip_modulo=1, batch_size=32)
    model = parser.add_argument_group('PanEcho')
    model.add_argument('--panecho_repo', default=os.environ.get('PANECHO_REPO', '/opt/PanEcho'),
                       help='PanEcho checkout providing src/models.py.')
    model.add_argument('--weights', help='Path to panecho.pt (default: download it).')
    model.add_argument('--crop_zoom', type=float, default=CROP_ZOOM,
                       help='Fraction of the frame cropped from each side before resizing '
                            '(default: as resizing to 256 and centre-cropping 224).')
    return parser


@contextmanager
def _without_imagenet_download():
    """Build torchvision's ConvNeXt-Tiny without its ImageNet weights, which PanEcho's code
    requests and its checkpoint then overwrites."""
    import torchvision
    original = torchvision.models.convnext_tiny
    torchvision.models.convnext_tiny = lambda weights=None, **kwargs: original(weights=None, **kwargs)
    try:
        yield
    finally:
        torchvision.models.convnext_tiny = original


def build_backbone(repo, clip_len, weights=None, random_weights=False):
    if not os.path.isfile(os.path.join(repo, 'src', 'models.py')):
        raise SystemExit(f'{repo} is not a PanEcho checkout; pass --panecho_repo or set PANECHO_REPO.')
    sys.path.insert(0, repo)
    from src.models import FrameTransformer  # PanEcho's own module

    with _without_imagenet_download():
        backbone = FrameTransformer(ARCH, N_HEADS, N_LAYERS, DROPOUT, POOLING, clip_len)
    if not random_weights:
        checkpoint = torch.load(weights or cached_download(WEIGHTS_URL), map_location='cpu', weights_only=False)
        prefix = 'encoder.'
        state = {key[len(prefix):]: value for key, value in checkpoint['weights'].items()
                 if key.startswith(prefix) and key != 'encoder.time_encoder.pe'}
        result = backbone.load_state_dict(state, strict=False)
        # Only the fixed sinusoidal time encoding is rebuilt for clip_len rather than loaded.
        if result.unexpected_keys or set(result.missing_keys) != {'time_encoder.pe'}:
            raise RuntimeError(f'PanEcho weights do not match the backbone: missing {result.missing_keys}, '
                               f'unexpected {result.unexpected_keys}')
    return backbone


def build_embedder(args, gpu_index):
    backbone = build_backbone(args.panecho_repo, args.n_input_frames, args.weights, args.random_weights)

    def forward(clips):  # (B, T, 3, H, W) -> (B, 3, T, H, W)
        return backbone(clips.permute(0, 2, 1, 3, 4))

    preprocessing = dict(size=224, mean=IMAGENET_MEAN, std=IMAGENET_STD, crop_zoom=args.crop_zoom)
    return TorchEmbedder(
        'panecho', EMBEDDING_DIM, args.n_input_frames, backbone, forward, preprocessing, torch_device(gpu_index),
        args.precision, info=dict(weights=args.weights or WEIGHTS_URL, repo=args.panecho_repo,
                                  architecture='ConvNeXt-Tiny per frame + 4-layer temporal transformer',
                                  pooling='mean over frames'))


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
