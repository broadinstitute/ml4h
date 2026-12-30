"""VideoPrism video embeddings for DROID LMDB echo clips (base: 768-d, large: 1024-d).

VideoPrism (Google DeepMind, ICML 2024; https://github.com/google-deepmind/videoprism) is a
factorised space-time video ViT pretrained on large video-text and video-only corpora as a
general-purpose frozen video encoder. Its official release is JAX/Flax, so this script runs on
JAX (the only one here that does): the video encoder ``videoprism_public_v1_base`` (or
``_large``) returns tokens ``(B, T * 16 * 16, D)``, averaged into one vector per clip.

Preprocessing follows the release: RGB in [0, 1] with no mean/std normalisation. VideoPrism was
trained at 288 x 288 (patch size 18, 16 x 16 patches per frame); its spatial position embedding is
interpolated to other patch grids. The default ``--resolution`` is 216, the largest multiple of 18
not above the LMDB's 224 (12 x 12 patches; frames are downsampled slightly, bicubic);
``--resolution 288`` upsamples to the training size. Default clip: 16 frames, every
2nd frame (the base model was trained on 16 frames, the large on 8; other lengths interpolate
the temporal position embedding). ``--precision float16`` runs the forward pass in float16
(VideoPrism's ``fprop_dtype``); parameters stay float32.

Weights (Hugging Face ``google/videoprism-base-f16r288`` / ``-large-f8r288``) download through
``huggingface_hub`` into ``$HF_HOME``. The ``videoprism`` package is installed in the
droid-embeddings image from a pinned commit.

From model_zoo/DROID, in the droid-embeddings image:

  python videoprism_embeddings/videoprism_embedding_inference.py \
      --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json --output_dir OUT
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # model_zoo/DROID

if __name__ == '__main__':
    import run_logging  # before the other imports, so their messages reach the log
    run_logging.start()

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from videoprism import models as vp

import embedding_pipeline

TENSORFLOW_GPU = False
VARIANTS = {'base': 'videoprism_public_v1_base', 'large': 'videoprism_public_v1_large'}
PATCH_SIZE, TRAINED_SIZE = 18, 288
DEFAULT_RESOLUTION = 224 // PATCH_SIZE * PATCH_SIZE  # 216


class VideoPrismEmbedder:
    def __init__(self, args, gpu_index):
        model_name = VARIANTS[args.variant]
        self.name = f'videoprism_{args.variant}_{args.resolution}'
        self.n_frames = args.n_input_frames
        gpus = [d for d in jax.devices() if d.platform == 'gpu']
        self.device = gpus[gpu_index] if gpus and gpu_index is not None else jax.devices('cpu')[0]
        dtype = jnp.float16 if args.precision == 'float16' and self.device.platform == 'gpu' else jnp.float32
        size = args.resolution
        if size % PATCH_SIZE:
            raise SystemExit(f'VideoPrism needs a resolution that is a multiple of {PATCH_SIZE}.')
        model = vp.get_model(model_name, fprop_dtype=dtype)
        if args.random_weights:
            dummy = jnp.zeros((1, self.n_frames, size, size, 3), jnp.float32)
            params = model.init(jax.random.PRNGKey(0), dummy, train=False)
        else:
            params = vp.load_pretrained_weights(model_name)
        self.params = jax.device_put(params, self.device)
        crop = int(224 * args.crop_zoom)

        @jax.jit
        def embed(params, clips):
            # uint8 (B, T, 224, 224, 1) -> float [0, 1], cropped, resized, RGB (B, T, size, size, 3)
            x = clips.astype(jnp.float32) / 255.0
            if crop:
                x = x[:, :, crop:224 - crop, crop:224 - crop]
            b, t = x.shape[:2]
            x = jax.image.resize(x, (b, t, size, size, 1), method='cubic')
            x = jnp.clip(x, 0.0, 1.0)
            x = jnp.broadcast_to(x, (b, t, size, size, 3)).astype(dtype)
            tokens, _ = model.apply(params, x, train=False)
            return tokens.astype(jnp.float32).mean(axis=1)

        self._embed = embed
        self.dim = int(jax.eval_shape(
            embed, self.params, jax.ShapeDtypeStruct((1, self.n_frames, 224, 224, 1), jnp.uint8)).shape[-1])
        self._info = dict(weights='random' if args.random_weights else f'hf:{vp.CHECKPOINTS[model_name][0]}',
                          pooling='mean over output tokens',
                          preprocessing=dict(size=size, scale='[0, 1]', mean=None, std=None,
                                             crop_zoom=args.crop_zoom),
                          compute=f'{jnp.dtype(dtype).name} forward pass, JAX on {self.device.platform}')

    def embed(self, clips):
        return self._embed(self.params, jax.device_put(np.asarray(clips), self.device))

    def to_numpy(self, result):
        return np.asarray(result)

    def info(self):
        return self._info

    def peak_memory_mib(self):
        stats = self.device.memory_stats() if self.device.platform == 'gpu' else None
        return stats['peak_bytes_in_use'] / 2 ** 20 if stats and 'peak_bytes_in_use' in stats else None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=16, skip_modulo=2, batch_size=16)
    model = parser.add_argument_group('VideoPrism')
    model.add_argument('--variant', choices=VARIANTS, default='base',
                       help='base: ViT-B, 768-d, trained on 16 frames; large: ViT-L, 1024-d, 8 frames.')
    model.add_argument('--resolution', type=int, default=DEFAULT_RESOLUTION,
                       help=f'Input size, a multiple of {PATCH_SIZE} (default {DEFAULT_RESOLUTION}; '
                            f'{TRAINED_SIZE} as trained).')
    model.add_argument('--crop_zoom', type=float, default=0.0,
                       help='Fraction of the frame cropped from each side before resizing.')
    return parser


def build_embedder(args, gpu_index):
    return VideoPrismEmbedder(args, gpu_index)


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
