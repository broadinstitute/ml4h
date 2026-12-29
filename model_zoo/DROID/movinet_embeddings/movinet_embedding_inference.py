"""Plain MoViNet-A2 embeddings (640-d) for DROID LMDB echo clips: the Kinetics-600 pretrained
backbone DROID starts from, with no echo fine-tuning.

The encoder is DROID's own (``model_descriptions.droid_model.build_encoder``): MoViNet-A2-Base
restored from ``--movinet_chkp_dir``, its final ``conv7`` features globally pooled and flattened,
which is the embedding ``echo_supervised_inference_recipe.py --extract_embeddings`` saves for the
fine-tuned DROID encoders. So these vectors are directly comparable with DROID-LA/LV embeddings.
As in the recipe, the forward pass is one XLA-compiled ``tf.function`` and, with ``--precision
float16`` (default), the encoder computes in float16 with float32 weights.

Input: frames scaled to [0, 1] and tiled to RGB at the LMDB's 224 x 224, 16 frames every 4th frame
(the DROID-MVP setting; the training recipe's default is 32 frames every 2nd).

From model_zoo/DROID, in the droid-embeddings image (or the docker/droid image):

  python movinet_embeddings/movinet_embedding_inference.py \
      --wide_file WIDE.pq --lmdb_folder LMDB_DIR --splits_file SPLITS.json --output_dir OUT
"""

import sys
from pathlib import Path

DROID_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DROID_DIR))  # model_zoo/DROID

import tensorflow_cudnn

tensorflow_cudnn.preload()  # TensorFlow runs this model on the GPU: give it its CUDA 12 cuDNN

if __name__ == '__main__':
    import run_logging  # before the other imports, so their messages reach the log
    run_logging.start()

import argparse

import numpy as np
import tensorflow as tf

import embedding_pipeline
from data_descriptions.echo_dataset import to_model_input
from model_descriptions.droid_model import build_encoder, build_float16_encoder

TENSORFLOW_GPU = True
DEFAULT_MOVINET_DIR = DROID_DIR.parent / 'DROID-MVP' / 'movinet_a2_base'


class MovinetEmbedder:
    def __init__(self, args):
        self.name = 'movinet_a2'
        self.n_frames = args.n_input_frames
        build = build_float16_encoder if args.precision == 'float16' else build_encoder
        # The checkpoint is in the repository, so there is nothing to download: --random_weights
        # (which only exists to skip downloads) keeps it.
        self.encoder = build(self.n_frames, args.batch_size, args.movinet_chkp_dir)

        @tf.function(input_signature=[tf.TensorSpec((None, self.n_frames, 224, 224, 1), tf.uint8)],
                     jit_compile=True)
        def embed(clips):
            return tf.cast(self.encoder(to_model_input(clips), training=False), tf.float32)

        self._embed = embed
        self.dim = int(self.embed(np.zeros((1, self.n_frames, 224, 224, 1), np.uint8)).shape[-1])
        self._info = dict(weights=str(args.movinet_chkp_dir), architecture='MoViNet-A2-Base (Kinetics-600)',
                          pooling='global average of conv7 features',
                          preprocessing=dict(size=224, scale='[0, 1]', mean=None, std=None, crop_zoom=0.0),
                          compute='mixed_float16 + XLA' if args.precision == 'float16' else 'float32 + XLA')

    def embed(self, clips):
        return self._embed(clips)

    def to_numpy(self, result):
        return result.numpy()

    def info(self):
        return self._info

    def peak_memory_mib(self):
        try:
            return tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2 ** 20
        except (ValueError, RuntimeError):
            return None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    embedding_pipeline.add_arguments(parser, n_frames=16, skip_modulo=4, batch_size=32)
    parser.add_argument_group('MoViNet').add_argument(
        '--movinet_chkp_dir', default=str(DEFAULT_MOVINET_DIR),
        help='MoViNet-A2-Base checkpoint directory (default: the copy in model_zoo/DROID-MVP).')
    return parser


def build_embedder(args, gpu_index):
    return MovinetEmbedder(args)


if __name__ == '__main__':
    embedding_pipeline.main(build_parser, build_embedder, TENSORFLOW_GPU)
