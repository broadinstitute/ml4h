"""V-JEPA 2.1 video embeddings for DROID LMDB echo clips (ViT-B: 768-d, ViT-L: 1024-d).

V-JEPA 2.1 (Meta FAIR, 2026; https://github.com/facebookresearch/vjepa2) is the latest V-JEPA:
self-supervised video ViTs trained by predicting masked spatio-temporal regions in feature space,
the 2.1 ViT-B and ViT-L distilled from the 2B-parameter ViT-G. Only the encoder is used; its
output tokens ``(B, T/2 * (S/16)^2, D)`` are averaged into one vector per clip (the repository's
probes use attentive pooling, which would need training).

The encoder is built exactly as the repository's ``torch.hub`` entry point
(``src/hub/backbones.py``, ``vjepa2_1_vit_base_384``) builds it, from a vjepa2 checkout
(``--vjepa_repo``, default ``$VJEPA2_REPO`` or ``/opt/vjepa2``, which the droid-embeddings image
clones at a pinned commit). The checkpoint is downloaded here because that entry point's download
URL is currently set to a localhost test server. The encoder uses rotary position embeddings
interpolated to the input, so clip length and resolution can differ from training (64 frames at
384 x 384).

Preprocessing follows the repository's evaluation transforms: [0, 1], ImageNet mean/std, layout
``(B, 3, T, S, S)``. Frames stay at the LMDB's 224 x 224 (``--resolution``, default 224: 14 x 14
patches); ``--resolution 384`` upsamples them to the training size, so that each patch covers the
same fraction of the image as in training, at ~4-6x the compute. Default
clip: 16 frames, every 2nd frame (tubelet size 2 -> 8 temporal tokens).

Weights (MIT): dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vit{b,l}_dist_vitG_384.pt, cached in
``$TORCH_HOME/hub/checkpoints``.

From model_zoo/DROID, in the droid-embeddings image:

  python vjepa_embeddings/vjepa_embedding_inference.py \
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

import torch

import embedding_pipeline
from torch_embedding import IMAGENET_MEAN, IMAGENET_STD, TorchEmbedder, cached_download, torch_device

TENSORFLOW_GPU = False
CHECKPOINT_URL = 'https://dl.fbaipublicfiles.com/vjepa2/{}.pt'
# backbones.py ARCH_NAME_MAP: variant -> (encoder constructor, checkpoint file, checkpoint key).
VARIANTS = {
    'vitb': ('vit_base', 'vjepa2_1_vitb_dist_vitG_384', 'ema_encoder'),
    'vitl': ('vit_large', 'vjepa2_1_vitl_dist_vitG_384', 'ema_encoder'),
}
TRAINED_FRAMES, TRAINED_SIZE, PATCH_SIZE, TUBELET_SIZE = 64, 384, 16, 2


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=16, skip_modulo=2, batch_size=8)
    model = parser.add_argument_group('V-JEPA 2.1')
    model.add_argument('--variant', choices=VARIANTS, default='vitb',
                       help='vitb: ViT-B/16, 80M parameters, 768-d; vitl: ViT-L/16, 300M, 1024-d.')
    model.add_argument('--resolution', type=int, default=224,
                       help=f'Input size, a multiple of {PATCH_SIZE} (default 224, the LMDB frames; '
                            f'{TRAINED_SIZE} as trained).')
    model.add_argument('--vjepa_repo', default=os.environ.get('VJEPA2_REPO', '/opt/vjepa2'),
                       help='vjepa2 checkout providing app/vjepa_2_1.')
    model.add_argument('--weights', help='Path to the checkpoint .pt (default: download it).')
    return parser


def _clean_backbone_key(state_dict):
    """backbones.py's key cleaning: drop DDP's ``module.`` and the ``backbone.`` prefix."""
    return {key.replace('module.', '').replace('backbone.', ''): value for key, value in state_dict.items()}


def build_encoder(repo, variant, n_frames, resolution, weights=None, random_weights=False):
    if not os.path.isdir(os.path.join(repo, 'app', 'vjepa_2_1')):
        raise SystemExit(f'{repo} is not a vjepa2 checkout with V-JEPA 2.1; pass --vjepa_repo or set VJEPA2_REPO.')
    sys.path.insert(0, repo)
    from app.vjepa_2_1.models import vision_transformer  # the repository's own module

    constructor, checkpoint_name, checkpoint_key = VARIANTS[variant]
    # backbones.py _make_vjepa2_1_model's encoder arguments. img_size/num_frames are the training
    # values; RoPE is interpolated to the actual input.
    encoder = vision_transformer.__dict__[constructor](
        patch_size=PATCH_SIZE, img_size=(TRAINED_SIZE, TRAINED_SIZE), num_frames=TRAINED_FRAMES,
        tubelet_size=TUBELET_SIZE, use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
        use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
    )
    if not random_weights:
        path = weights or cached_download(CHECKPOINT_URL.format(checkpoint_name))
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        encoder.load_state_dict(_clean_backbone_key(checkpoint[checkpoint_key]), strict=True)
    if n_frames < TUBELET_SIZE or n_frames % TUBELET_SIZE or resolution % PATCH_SIZE:
        raise SystemExit(f'V-JEPA needs an even number of frames and a resolution that is a multiple of {PATCH_SIZE}.')
    return encoder


def build_embedder(args, gpu_index):
    encoder = build_encoder(args.vjepa_repo, args.variant, args.n_input_frames, args.resolution,
                            args.weights, args.random_weights)

    def forward(clips):  # (B, T, 3, S, S) -> (B, 3, T, S, S) -> tokens (B, N, D) -> (B, D)
        return encoder(clips.permute(0, 2, 1, 3, 4)).mean(1)

    preprocessing = dict(size=args.resolution, mean=IMAGENET_MEAN, std=IMAGENET_STD, crop_zoom=0.0)
    name = f'vjepa2_1_{args.variant}_{args.resolution}'
    return TorchEmbedder(
        name, encoder.embed_dim, args.n_input_frames, encoder, forward, preprocessing, torch_device(gpu_index),
        args.precision, info=dict(weights=args.weights or CHECKPOINT_URL.format(VARIANTS[args.variant][1]),
                                  repo=args.vjepa_repo, pooling='mean over output tokens'))


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
