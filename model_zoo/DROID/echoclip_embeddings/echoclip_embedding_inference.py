"""EchoCLIP video embeddings (512-d) for DROID LMDB echo clips.

EchoCLIP (Christensen et al., Nature Medicine 2024; https://github.com/echonet/echo_CLIP) is a
CLIP model fine-tuned on >1M echo images paired with report text; its image tower is a timm
ConvNeXt-Base with a linear projection to 512-d, input 224 x 224 with CLIP's mean/std.
It embeds single frames, so a clip's embedding is computed as in the authors'
``embedding_example.py``: every frame is embedded, each frame embedding L2-normalised, then
averaged over the clip (the mean is not re-normalised).

``--variant echo-clip`` (default) is the model the authors use for zero-shot measurement and
disease prediction; ``echo-clip-r`` is the long-context variant they recommend for retrieval
(patient identification, report retrieval).

Preprocessing follows the authors' ``crop_and_scale``: 10% of the frame cropped from each side
(``--crop_zoom 0.1``), resized to the model's input size (bicubic), then the model's own CLIP
mean/std. Default clip: 16 frames, every 2nd frame (the zero-shot example uses every 2nd of the
first 40).

Weights: Hugging Face ``mkaichristensen/echo-clip`` / ``echo-clip-r`` via open_clip (cached in
``$HF_HOME``). The weights' model card says MIT; the echo_CLIP code is under the Cedars-Sinai
academic software license (non-commercial research).

From model_zoo/DROID, in the droid-embeddings image:

  python echoclip_embeddings/echoclip_embedding_inference.py \
      --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json --output_dir OUT
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # model_zoo/DROID

if __name__ == '__main__':
    import run_logging  # before the other imports, so their messages reach the log
    run_logging.start()

import argparse

import open_clip
import torch
import torch.nn.functional as F

import embedding_pipeline
from torch_embedding import TorchEmbedder, torch_device

TENSORFLOW_GPU = False
# open_clip architecture used only by --random_weights (no download): the same ConvNeXt-Base CLIP
# configuration as EchoCLIP's open_clip_config.json.
RANDOM_WEIGHTS_ARCH = 'convnext_base'


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=16, skip_modulo=2, batch_size=16)
    model = parser.add_argument_group('EchoCLIP')
    model.add_argument('--variant', choices=['echo-clip', 'echo-clip-r'], default='echo-clip')
    model.add_argument('--crop_zoom', type=float, default=0.1,
                       help="Fraction of the frame cropped from each side before resizing (the authors' 0.1).")
    return parser


def build_embedder(args, gpu_index):
    if args.random_weights:
        model = open_clip.create_model(RANDOM_WEIGHTS_ARCH, pretrained=None)
        source = f'random {RANDOM_WEIGHTS_ARCH}'
    else:
        source = f'hf-hub:mkaichristensen/{args.variant}'
        # Without require_pretrained, open_clip only logs a warning when the weights cannot be
        # downloaded and carries on with a randomly initialised model.
        model = open_clip.create_model(source, require_pretrained=True)
    config = open_clip.get_model_preprocess_cfg(model)
    size = config['size'][0] if isinstance(config['size'], (tuple, list)) else config['size']
    with torch.no_grad():
        dim = model.encode_image(torch.zeros(1, 3, size, size)).shape[-1]

    def forward(clips):  # (B, T, 3, H, W)
        b, t = clips.shape[:2]
        frames = F.normalize(model.encode_image(clips.flatten(0, 1)).float(), dim=-1)
        return frames.view(b, t, -1).mean(1)

    preprocessing = dict(size=size, mean=tuple(config['mean']), std=tuple(config['std']), crop_zoom=args.crop_zoom)
    name = args.variant.replace('-', '')  # echoclip / echoclipr
    return TorchEmbedder(name, dim, args.n_input_frames, model, forward, preprocessing, torch_device(gpu_index),
                         args.precision, info=dict(weights=source, pooling='mean of L2-normalised frame embeddings'))


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
