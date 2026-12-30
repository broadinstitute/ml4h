"""Single-frame embeddings from a pretrained image vision transformer, for DROID LMDB echo clips.

One frame per clip (``--start_frame``, default 0) is treated as a still image. Only that frame's
JPEG is read and decoded. Models come from timm; presets:

  dinov3_vitb16  (default) DINOv3 ViT-B/16, 768-d CLS token. Weights under Meta's DINOv3 license (timm's Hugging Face copy
                 is not gated; Meta's own facebook/dinov3-* repositories are).
  dinov2_vitb14  DINOv2 ViT-B/14 with registers, 768-d CLS token.
  clip_vitb16    OpenAI CLIP ViT-B/16 image tower, 512-d projected image embedding (the vector
                 CLIP compares with text).

``--timm_model`` takes any other timm model name instead (pooled the model's own way unless
``--pool`` is given; convolutional models work too). Input is 224 x 224, the LMDB's frame size (``--resolution``; for a ViT whose
patch size does not divide it, the next smaller multiple of the patch size), tiled to RGB and
normalised with the model's own mean/std; no extra crop (``--crop_zoom`` adds one). DINOv3's
weights were trained up to 256 and DINOv2's up to 518; ViT position embeddings are resized to
the input.

From model_zoo/DROID, in the droid-embeddings image:

  python image_vit_embeddings/image_vit_embedding_inference.py --preset dinov3_vitb16 \
      --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json --output_dir OUT
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # model_zoo/DROID

if __name__ == '__main__':
    import run_logging  # before the other imports, so their messages reach the log
    run_logging.start()

import argparse

import timm

import embedding_pipeline
from torch_embedding import TorchEmbedder, torch_device

TENSORFLOW_GPU = False
PRESETS = {
    # pool: 'token' = CLS token, 'avg' = mean of patch tokens, 'head' = the model's own head (CLIP's
    # image projection).
    'dinov3_vitb16': dict(timm_model='vit_base_patch16_dinov3.lvd1689m', pool='token'),
    'dinov2_vitb14': dict(timm_model='vit_base_patch14_reg4_dinov2.lvd142m', pool='token'),
    'clip_vitb16': dict(timm_model='vit_base_patch16_clip_224.openai', pool='head'),
}
DEFAULT_RESOLUTION = 224  # the LMDB frames


def create_model(name, pretrained, resolution, **kwargs):
    """``(model, input size)``: a ViT built for ``resolution`` rounded down to its patch size; a
    convolutional model (no ``img_size`` argument; any input size works) as it is."""
    try:
        model = timm.create_model(name, pretrained=pretrained, img_size=resolution, **kwargs)
    except TypeError:
        return timm.create_model(name, pretrained=pretrained, **kwargs), resolution
    patch = getattr(getattr(model, 'patch_embed', None), 'patch_size', None)
    patch = patch[0] if isinstance(patch, (tuple, list)) else patch
    if patch and resolution % patch:
        resolution -= resolution % patch
        model = timm.create_model(name, pretrained=pretrained, img_size=resolution, **kwargs)
    return model, resolution


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=1, skip_modulo=1, batch_size=256)
    model = parser.add_argument_group('image model')
    model.add_argument('--preset', choices=PRESETS, default='dinov3_vitb16')
    model.add_argument('--timm_model', help='Any timm model name; overrides the preset\'s model.')
    model.add_argument('--pool', choices=['token', 'avg', 'head'],
                       help="Embedding: CLS token, mean of patch tokens, or the model's head (default: the "
                            "preset's; with --timm_model, the model's own pooling).")
    model.add_argument('--resolution', type=int, default=DEFAULT_RESOLUTION,
                       help='Input size (default 224; for a ViT, rounded down to a multiple of its patch size).')
    model.add_argument('--crop_zoom', type=float, default=0.0,
                       help='Fraction of the frame cropped from each side before resizing.')
    return parser


def build_embedder(args, gpu_index):
    if args.n_input_frames != 1:
        raise SystemExit('Image models embed one frame per clip: leave --n_input_frames at 1.')
    preset = dict(PRESETS[args.preset])
    if args.timm_model:
        preset = dict(timm_model=args.timm_model, pool=None)  # None: the model's own pooling
    name = args.timm_model or preset['timm_model']
    pool = args.pool or preset['pool']

    kwargs = {} if pool == 'head' else dict(num_classes=0)
    if pool not in (None, 'head'):
        kwargs['global_pool'] = pool
    model, size = create_model(name, not args.random_weights, args.resolution, **kwargs)
    config = timm.data.resolve_model_data_config(model)  # mean/std (its input_size is the checkpoint's)
    dim = model.num_classes if pool == 'head' else model.num_features

    def forward(frames):  # (B, 1, 3, H, W)
        return model(frames[:, 0])

    preprocessing = dict(size=size, mean=tuple(config['mean']), std=tuple(config['std']), crop_zoom=args.crop_zoom)
    tag = args.preset if not args.timm_model else name.replace('/', '_')
    return TorchEmbedder(tag, dim, 1, model, forward, preprocessing, torch_device(gpu_index), args.precision,
                         info=dict(weights=f'timm:{name}', pooling=pool or 'model default', frame=args.start_frame))


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
