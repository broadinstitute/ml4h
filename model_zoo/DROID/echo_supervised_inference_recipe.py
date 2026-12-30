"""DROID inference: stream predictions (and optionally embeddings) to Parquet, batch by batch.

The model runs as one compiled ``tf.function`` graph. Calling it eagerly per batch made
inference about 30x slower on a T4. Predictions are buffered and written in row groups of
``--write_rows`` rows.

The graph is compiled with XLA (``jit_compile=True``), which fuses MoViNet's convolution,
batch-norm and activation ops into fewer GPU kernels; XLA compiles once per batch shape, so a
final partial batch adds one more compilation. The MoViNet encoder computes in float16 (Keras
``mixed_float16``; ``droid_model.build_float16_encoder``), which uses the GPU's tensor cores
and halves activation memory traffic. Weights stay float32, so float32 checkpoints load
unchanged; the heads (dense layers, softmax, sigmoid) run in float32 and the embedding is cast
back to float32. Predictions therefore differ from float32 inference by float16 rounding: on
synthetic clips by at most about 1e-3, with no class label changed.
"""

if __name__ == '__main__':
    # Before the other imports, so TensorFlow's import-time messages reach the log too.
    import run_logging
    run_logging.start()

import argparse
import logging
import os
import sys
from contextlib import ExitStack

import numpy as np
import pandas as pd
import tensorflow as tf

from data_descriptions.echo import LmdbEchoStudyVideoDataDescription
from data_descriptions.echo_dataset import make_inference_dataset, to_model_input
from echo_defines import category_dictionaries
# _ParquetBatchWriter: the name benchmark_loaders.py patches.
from inference_common import ParquetBatchWriter as _ParquetBatchWriter
from inference_common import inference_patients, inference_sample_ids, select_rows, split_sample_ids
from model_descriptions.droid_model import build_float16_encoder, build_model, read_json, read_trained_run, with_embeddings
import run_logging

logging.basicConfig(level=logging.INFO)
tf.get_logger().setLevel(logging.ERROR)

SAVE_ONEHOT_DF_FOR_EACH_CLASS = True


def main(
        n_input_frames,
        output_labels,
        wide_file,
        splits_file,
        selected_views,
        selected_doppler,
        selected_quality,
        selected_canonical,
        n_train_patients,
        split_idx,
        n_splits,
        batch_size,
        skip_modulo,
        lmdb_folder,
        pretrained_chkp_dir,
        movinet_chkp_dir,
        output_dir,
        extract_embeddings,
        start_beat,
        loader_workers=4,
        video_decode_mode='auto',
        video_decode_threads=1,
        prefetch_batches=1,
        write_rows=4096,
):
    if write_rows < 1:
        raise ValueError('write_rows must be positive')
    if not 0 <= split_idx < n_splits:
        raise ValueError(f'split_idx must be in [0, {n_splits})')
    if loader_workers < 1 or video_decode_threads < 0 or prefetch_batches < 0:
        raise ValueError('loader_workers must be positive; decode threads/prefetch must be non-negative')

    # Loading information on saved model:
    run = read_trained_run(pretrained_chkp_dir)
    model_params = run.params
    if output_labels and output_labels != run.output_labels:
        logging.warning(f'Ignoring --output_labels {output_labels}; the checkpoint predicts {run.output_labels}')
    output_labels = run.output_labels
    selected_views = selected_views or model_params['selected_views']
    selected_doppler = selected_doppler or model_params['selected_doppler']
    selected_quality = selected_quality or model_params['selected_quality']
    selected_canonical = selected_canonical or model_params['selected_canonical']
    n_input_frames = n_input_frames or model_params.get('n_input_frames')
    skip_modulo = skip_modulo or model_params.get('skip_modulo')
    if not (n_input_frames and skip_modulo):
        raise ValueError('The checkpoint does not record n_input_frames/skip_modulo; pass them explicitly.')
    logging.info(f'Loaded model with output labels: {output_labels}, '
                 f'classification heads: {run.head_spec["category_order"]}, '
                 f'survival heads: {list(run.head_spec["survival_heads"])}, views: {selected_views}, '
                 f'doppler: {selected_doppler}, quality: {selected_quality}, canonical: {selected_canonical}, '
                 f'frames: {n_input_frames}, skip_modulo: {skip_modulo}')

    # One GPU per split so that splits can run side by side on a multi-GPU host
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        tf.config.set_visible_devices([physical_devices[split_idx % len(physical_devices)]], 'GPU')

    wide_df = pd.read_parquet(wide_file)

    # Select only view(s) of interest
    wide_df_selected = select_rows(wide_df, selected_views, selected_doppler, selected_quality, selected_canonical)

    # Fill entries without measurements and get all sample_ids
    for olabel in output_labels:
        if olabel in wide_df_selected:
            if isinstance(wide_df_selected[olabel].dtype, pd.CategoricalDtype):
                # -1 is not one of a categorical column's categories, so setting it would raise.
                wide_df_selected[olabel] = wide_df_selected[olabel].astype(object)
            wide_df_selected.loc[wide_df_selected[olabel].isna(), olabel] = -1
    working_ids = wide_df_selected['sample_id'].values.tolist()

    # Read splits and partition dataset
    patient_inference = inference_patients(read_json(splits_file), lmdb_folder, n_train_patients)
    inference_ids = inference_sample_ids(working_ids, patient_inference)
    if len(inference_ids) == 0:
        logging.error(f'No matches found between {wide_file} indices and the {splits_file} indices!')
        sys.exit(1)

    INPUT_DD = LmdbEchoStudyVideoDataDescription(
        lmdb_folder,
        'image',
        [],
        n_input_frames,
        skip_modulo,
        start_frame=start_beat,
        decode_mode=video_decode_mode,
        decode_threads=video_decode_threads,
    )

    inference_ids_split = split_sample_ids(inference_ids, split_idx, n_splits)
    # A sample whose video cannot be read (missing LMDB or key, corrupt video) is logged, listed
    # in skipped_{split_idx}.csv and left out of the predictions instead of stopping the run.
    skipped_samples = []

    def skip_sample(sample_id, error):
        reason = f'{type(error).__name__}: {error}'
        logging.warning('Skipping %s: %s', sample_id, reason)
        skipped_samples.append({'sample_id': sample_id, 'error': reason})

    io_inference_ds = make_inference_dataset(
        INPUT_DD,
        inference_ids_split,
        batch_size,
        (n_input_frames, 224, 224),
        workers=loader_workers,
        on_error=skip_sample,
    ).prefetch(prefetch_batches)
    logging.info('Video loader: workers=%d, decode=%s, decode_threads=%d, prefetch_batches=%d',
                 loader_workers, video_decode_mode, video_decode_threads, prefetch_batches)

    # Layers take their dtype policy when they are created: the encoder computes in float16,
    # the heads (created after the policy is reset) in float32.
    encoder = build_float16_encoder(n_input_frames, batch_size, movinet_chkp_dir)
    model_plus_head = build_model(encoder, run.head_spec, n_input_frames, trainable=False)
    model_plus_head.load_weights(pretrained_chkp_dir)

    vois = '_'.join(selected_views)
    ufm = 'conv7'
    folder_suffix = f'{vois}_{ufm}_{lmdb_folder.rstrip("/").split("/")[-1]}_{splits_file.split("/")[-1]}_{start_beat}'

    def make_output_folder(prefix):
        folder = os.path.join(output_dir, f'{prefix}_{folder_suffix}')
        tf.io.gfile.makedirs(folder)
        with tf.io.gfile.GFile(f'{folder}/wide_df_selected.csv', 'w') as csv_file:
            wide_df_selected.to_csv(csv_file)
        return folder

    output_folder = make_output_folder('inference')
    run_logging.set_destination(os.path.join(output_folder, f'inference_{split_idx}.log'))

    def prediction_path(fname_suffix='', folder=output_folder):
        return os.path.join(folder, f'prediction_{split_idx}' + fname_suffix + '.pq')

    def prefixed_columns(pred, column_prefix='prediction', sample_ids=None):
        columns = {'sample_id': sample_ids}
        columns.update({f'{column_prefix}_{i_p}': pred[:, i_p] for i_p in range(pred.shape[1])})
        return columns

    inference_model = with_embeddings(model_plus_head, encoder) if extract_embeddings else model_plus_head

    # One traced graph for every batch size (the final batch may be partial), instead of
    # dispatching each layer's ops from Python on every batch. XLA compiles it into fused kernels.
    # The loader yields uint8 grayscale clips (12x fewer bytes than float32 RGB): scaling to
    # [0, 1] and tiling to three channels happen here, on the GPU.
    @tf.function(input_signature=[tf.TensorSpec((None, n_input_frames, 224, 224, 1), tf.uint8)],
                 jit_compile=True)
    def predict_batch(clips):
        outputs = inference_model(to_model_input(clips), training=False)
        outputs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        # The embedding comes out of the float16 encoder.
        return [tf.cast(output, tf.float32) for output in outputs]

    def writer(path):
        return _ParquetBatchWriter(path, rows_per_group=write_rows)

    # Predictions are buffered and written write_rows at a time.
    embedding_folder = make_output_folder('inference_embeddings') if extract_embeddings else None
    output_names = model_plus_head.output_names

    def report_skipped():
        skipped_path = os.path.join(output_folder, f'skipped_{split_idx}.csv')
        with tf.io.gfile.GFile(skipped_path, 'w') as csv_file:
            pd.DataFrame(skipped_samples, columns=['sample_id', 'error']).to_csv(csv_file, index=False)
        if skipped_samples:
            logging.warning('Skipped %d of %d samples whose video could not be read; see %s',
                            len(skipped_samples), len(inference_ids_split), skipped_path)
        else:
            logging.info('All %d samples were read', len(inference_ids_split))

    with ExitStack() as writers:
        # Registered first, so it runs after the writers close, even if they or the loop fail.
        writers.callback(report_skipped)
        prediction_writer = writers.enter_context(writer(prediction_path()))
        onehot_writers = {}
        for output_name in output_names:
            if output_name.startswith('cls_') and SAVE_ONEHOT_DF_FOR_EACH_CLASS:
                cls_name = output_name[len('cls_'):]
                onehot_writers[cls_name] = writers.enter_context(
                    writer(prediction_path('_one_hot_' + cls_name)))
        embedding_writer = None
        if extract_embeddings:
            embedding_writer = writers.enter_context(
                writer(prediction_path(folder=embedding_folder)))

        for batch_ids, images in io_inference_ds:
            batch_ids = [sample_id.decode('utf-8') for sample_id in batch_ids.numpy()]

            batch_outputs = [output.numpy() for output in predict_batch(images)]

            if extract_embeddings:
                embedding_writer.write(prefixed_columns(batch_outputs[0], 'embedding', batch_ids))
                batch_outputs = batch_outputs[1:]

            columns = {'sample_id': batch_ids}
            for output_name, pred in zip(output_names, batch_outputs):
                if output_name == 'echolab':
                    columns.update({f'prediction_{i_p}': pred[:, i_p] for i_p in range(pred.shape[1])})
                elif output_name.startswith('cls_'):
                    cls_name = output_name[len('cls_'):]
                    if cls_name in onehot_writers:
                        onehot_writers[cls_name].write(prefixed_columns(pred, 'prediction', batch_ids))
                    cls_map_inv = {v: k for k, v in run.cls_category_map_dicts[cls_name].items()}
                    columns[cls_name] = [cls_map_inv[i] for i in pred.argmax(axis=1)]
                elif output_name.startswith('survival_'):
                    columns.update({f'{output_name}_{i_p}': pred[:, i_p] for i_p in range(pred.shape[1])})
                    columns[f'{output_name}_cumulative'] = np.prod(pred, axis=1)
                else:
                    raise ValueError(f'Unexpected model output {output_name}')
            prediction_writer.write(columns)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--n_input_frames', type=int,
                        help='Frames per clip; defaults to the value the checkpoint was trained with.')
    parser.add_argument('-o', '--output_labels', action='append', required=False,
                        help='Deprecated: outputs are read from the checkpoint.')
    parser.add_argument('--wide_file', type=str)
    parser.add_argument('--splits_file')

    parser.add_argument('-v', '--selected_views', action='append', choices=category_dictionaries['view'].keys(),
                        required=False)
    parser.add_argument('-d', '--selected_doppler', action='append', choices=category_dictionaries['doppler'].keys(),
                        required=False)
    parser.add_argument('-q', '--selected_quality', action='append', choices=category_dictionaries['quality'].keys(),
                        required=False)
    parser.add_argument('-c', '--selected_canonical', action='append',
                        choices=category_dictionaries['canonical'].keys(), required=False)

    parser.add_argument('-n', '--n_train_patients', default='all')
    parser.add_argument('--split_idx', type=int, default=0)
    parser.add_argument('--n_splits', type=int, default=4)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--skip_modulo', type=int,
                        help='Frame stride; defaults to the value the checkpoint was trained with.')
    parser.add_argument('--lmdb_folder', type=str)
    parser.add_argument('--loader_workers', type=int, default=4,
                        help='Parallel clip loaders (start with 4 on an 8-12 CPU host).')
    parser.add_argument('--video_decode_mode', choices=['auto', 'sequential'], default='auto',
                        help='auto skips unselected MJPEG frames; other codecs decode sequentially.')
    parser.add_argument('--video_decode_threads', type=int, default=1,
                        help='Threads per generic decoder; selective MJPEG always uses one. 0 = FFmpeg auto.')
    parser.add_argument('--prefetch_batches', type=int, default=1,
                        help='Bounded batch prefetch; 0 disables prefetch.')
    parser.add_argument('--pretrained_chkp_dir', type=str)
    parser.add_argument('--movinet_chkp_dir', type=str)
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--extract_embeddings', action='store_true',
                        help='Also save encoder embeddings, computed in the same pass as the predictions.')
    parser.add_argument('--start_beat', type=int, default=0)
    parser.add_argument('--write_rows', type=int, default=4096,
                        help='Rows buffered per Parquet row group before writing.')

    args = parser.parse_args()
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    for arg, value in sorted(vars(args).items()):
        logging.info(f"Argument {arg}: {value}")

    main(
        n_input_frames=args.n_input_frames,
        output_labels=args.output_labels,
        wide_file=args.wide_file,
        splits_file=args.splits_file,
        selected_views=args.selected_views,
        selected_doppler=args.selected_doppler,
        selected_quality=args.selected_quality,
        selected_canonical=args.selected_canonical,
        n_train_patients=args.n_train_patients,
        split_idx=args.split_idx,
        n_splits=args.n_splits,
        batch_size=args.batch_size,
        skip_modulo=args.skip_modulo,
        lmdb_folder=args.lmdb_folder,
        pretrained_chkp_dir=args.pretrained_chkp_dir,
        movinet_chkp_dir=args.movinet_chkp_dir,
        output_dir=args.output_dir,
        extract_embeddings=args.extract_embeddings,
        start_beat=args.start_beat,
        loader_workers=args.loader_workers,
        video_decode_mode=args.video_decode_mode,
        video_decode_threads=args.video_decode_threads,
        prefetch_batches=args.prefetch_batches,
        write_rows=args.write_rows,
    )
