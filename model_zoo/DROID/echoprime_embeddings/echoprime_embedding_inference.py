"""EchoPrime video embeddings (512-d) for DROID LMDB echo clips.

EchoPrime (Vukadinovic et al., Nature 2026; https://github.com/echonet/EchoPrime) is a
video-text model trained on echocardiogram videos and reports. Its video encoder, used here, is
torchvision's MViT-v2-S with the final linear layer replaced by a 768 -> 512 projection; the
output is EchoPrime's per-video embedding (not L2-normalised; EchoPrime's study-level code
appends a view one-hot to it, which is left out here).

Preprocessing follows EchoPrime's ``process_dicoms`` / ``crop_and_scale``: 16 frames taken every
2nd frame, ``zoom=0.1`` (10% of the frame cropped from each side) then resized to 224 x 224
(bicubic), pixels kept in 0-255 and normalised with EchoPrime's echo-specific mean/std, layout
``(B, 3, 16, 224, 224)``. DROID's LMDB frames are already cone-masked and cropped to a square,
so ``--crop_zoom 0`` is the alternative if the zoom cuts into the sector. EchoPrime adjusts the
stride for frame rate; this loader does not (pass ``--skip_modulo``).

Weights: only ``model_data/weights/echo_prime_encoder.pt`` (132 MiB) is extracted from the
v1.0.0 release's ``model_data.zip`` (1.3 GB), into ``$TORCH_HOME/hub/checkpoints``; or pass
``--weights``. License: Cedars-Sinai academic software license (non-commercial research only,
no redistribution); the weights are downloaded, never stored in this repository.

From model_zoo/DROID, in the droid-embeddings image:

  python echoprime_embeddings/echoprime_embedding_inference.py \
      --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json --output_dir OUT
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # model_zoo/DROID

if __name__ == '__main__':
    import run_logging  # before the other imports, so their messages reach the log
    run_logging.start()

import argparse

import torch
import torchvision

import embedding_pipeline
from torch_embedding import TorchEmbedder, cached_zip_member, torch_device

TENSORFLOW_GPU = False
RELEASE_ZIP = 'https://github.com/echonet/EchoPrime/releases/download/v1.0.0/model_data.zip'
ENCODER_MEMBER = 'model_data/weights/echo_prime_encoder.pt'
EMBEDDING_DIM = 512
N_FRAMES = 16  # MViT-v2-S's relative position tables are built for 16 frames
# EchoPrime's normalisation, on the 0-255 scale (echo_prime/model.py), expressed in [0, 1] units.
MEAN_255 = (29.110628, 28.076836, 29.096405)
STD_255 = (47.989223, 46.456997, 47.20083)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=N_FRAMES, skip_modulo=2, batch_size=32)
    model = parser.add_argument_group('EchoPrime')
    model.add_argument('--weights', help='Path to echo_prime_encoder.pt (default: download it).')
    model.add_argument('--crop_zoom', type=float, default=0.1,
                       help="Fraction of the frame cropped from each side before resizing (EchoPrime's 0.1).")
    return parser


def build_encoder(weights=None, random_weights=False):
    encoder = torchvision.models.video.mvit_v2_s()
    encoder.head[-1] = torch.nn.Linear(encoder.head[-1].in_features, EMBEDDING_DIM)
    if not random_weights:
        path = weights or cached_zip_member(RELEASE_ZIP, ENCODER_MEMBER, 'echo_prime_encoder.pt')
        encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return encoder


def build_embedder(args, gpu_index):
    if args.n_input_frames != N_FRAMES:
        raise SystemExit(f'EchoPrime takes {N_FRAMES} frames per clip, not {args.n_input_frames}.')
    encoder = build_encoder(args.weights, args.random_weights)

    def forward(clips):  # (B, T, 3, H, W) -> (B, 3, T, H, W)
        return encoder(clips.permute(0, 2, 1, 3, 4))

    preprocessing = dict(size=224, mean=tuple(m / 255 for m in MEAN_255), std=tuple(s / 255 for s in STD_255),
                         crop_zoom=args.crop_zoom)
    return TorchEmbedder(
        'echoprime', EMBEDDING_DIM, N_FRAMES, encoder, forward, preprocessing, torch_device(gpu_index),
        args.precision, info=dict(weights=args.weights or f'{RELEASE_ZIP}!{ENCODER_MEMBER}',
                                  architecture='torchvision mvit_v2_s, head 768->512', pooling='model head'))


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
