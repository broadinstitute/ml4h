"""DROID inference: stream predictions (and optionally embeddings) to Parquet, batch by batch.

The model runs as one compiled ``tf.function`` graph. Calling it eagerly per batch made
inference about 30x slower on a T4. Predictions are buffered and written in row groups of
``--write_rows`` rows.

Variant for comparison with ``benchmark_inference_variants.py``: both other variants at once.
It is ``echo_supervised_inference_recipe_mixed_precision.py`` with the forward pass also
compiled with XLA (``jit_compile=True``), as in ``echo_supervised_inference_recipe_xla.py``.

From the float16 variant: identical to
``echo_supervised_inference_recipe.py`` except that the MoViNet encoder runs in float16
(Keras ``mixed_float16`` policy), which uses the GPU's tensor cores and halves activation
memory traffic. Weights stay float32 (the checkpoint loads unchanged) and are cast to float16
for the computation. The output heads are built under the float32 policy, so the final dense
layers, softmax and sigmoid run in float32; the embedding is cast back to float32 before it is
written. Outputs differ from the float32 recipe by float16 rounding, not bit for bit.

MoViNet's squeeze-excitation pool (``GlobalAveragePool3D``, non-causal) sums activations over
all frames and pixels before dividing. In the first blocks that is about 200,000 values, far
past float16's maximum of 65,504, so it overflows to inf and the outputs become NaN.
``_float32_global_average_pool`` makes that one reduction run in float32.
"""

if __name__ == '__main__':
    # Before the other imports, so TensorFlow's import-time messages reach the log too.
    import run_logging
    run_logging.start()

import argparse
import logging
import os
import sys
import tempfile
from contextlib import ExitStack

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tensorflow as tf

from data_descriptions.echo import LmdbEchoStudyVideoDataDescription
from data_descriptions.echo_dataset import make_inference_dataset
from echo_defines import category_dictionaries
from model_descriptions.droid_model import build_encoder, build_model, read_json, read_trained_run, with_embeddings
import run_logging

logging.basicConfig(level=logging.INFO)
tf.get_logger().setLevel(logging.ERROR)

SAVE_ONEHOT_DF_FOR_EACH_CLASS = True


def _float32_global_average_pool():
    """Make MoViNet's GlobalAveragePool3D sum in float32; its float16 sum overflows (see module docstring)."""
    from official.vision.modeling.layers import nn_layers
    pool = nn_layers.GlobalAveragePool3D
    if getattr(pool.call, '_droid_float32', False):
        return
    original_call = pool.call

    def to(dtype, value):
        return tf.cast(value, dtype) if isinstance(value, tf.Tensor) and value.dtype.is_floating else value

    def call(self, inputs, states=None, output_states=False):
        dtype = inputs.dtype
        states = {k: to(tf.float32, v) for k, v in states.items()} if states is not None else None
        result = original_call(self, tf.cast(inputs, tf.float32), states, output_states)
        if output_states:
            x, new_states = result
            return to(dtype, x), {k: to(dtype, v) for k, v in new_states.items()}
        return to(dtype, result)

    call._droid_float32 = True
    pool.call = call


class _ParquetBatchWriter:
    """Write batches to one Parquet file, buffering at most ``rows_per_group`` rows in RAM."""

    def __init__(self, path, rows_per_group=4096):
        self.path = path
        self.rows_per_group = rows_per_group
        self.local_path = None
        self.writer = None
        self.pending = []
        self.pending_rows = 0

    def __enter__(self):
        # pyarrow cannot write to tf.io.gfile.GFile (it lacks `closed`), so stage
        # the file locally and copy it to the (possibly gs://) destination on success.
        fd, self.local_path = tempfile.mkstemp(suffix='.pq')
        os.close(fd)
        return self

    def write(self, columns):
        """Buffer one batch given as ``{column name: equal-length array or list}``."""
        self.pending.append(columns)
        self.pending_rows += len(columns['sample_id'])
        if self.pending_rows >= self.rows_per_group:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        columns = {
            name: np.concatenate([np.asarray(batch[name]) for batch in self.pending])
            for name in self.pending[0]
        }
        self.pending, self.pending_rows = [], 0
        table = pa.Table.from_pandas(pd.DataFrame(columns), preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.local_path, table.schema)
        self.writer.write_table(table)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self.flush()
            if self.writer is not None:
                self.writer.close()
            if exc_type is None:
                if self.writer is None:
                    raise ValueError(f'No prediction batches were produced for {self.path}')
                tf.io.gfile.copy(self.local_path, self.path, overwrite=True)
        finally:
            os.remove(self.local_path)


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
    selected_views_idx = [category_dictionaries['view'][v] for v in selected_views]
    selected_doppler_idx = [category_dictionaries['doppler'][v] for v in selected_doppler]
    selected_quality_idx = [category_dictionaries['quality'][v] for v in selected_quality]
    selected_canonical_idx = [category_dictionaries['canonical'][v] for v in selected_canonical]
    wide_df_selected = wide_df[
        (wide_df['view_prediction'].isin(selected_views_idx)) &
        (wide_df['doppler_prediction'].isin(selected_doppler_idx)) &
        (wide_df['quality_prediction'].isin(selected_quality_idx)) &
        (wide_df['canonical_prediction'].isin(selected_canonical_idx))
    ].copy()

    # Fill entries without measurements and get all sample_ids
    for olabel in output_labels:
        if olabel in wide_df_selected:
            wide_df_selected.loc[wide_df_selected[olabel].isna(), olabel] = -1
    working_ids = wide_df_selected['sample_id'].values.tolist()

    # Read splits and partition dataset
    splits = read_json(splits_file)

    patient_train = splits['patient_train']
    patient_valid = splits['patient_valid']

    if n_train_patients != 'all':
        n_train_patients_value = float(n_train_patients)
        if 0 < n_train_patients_value <= 1:
            patient_train = patient_train[:int(len(patient_train) * n_train_patients_value)]
            patient_valid = patient_valid[:int(len(patient_valid) * n_train_patients_value)]
        else:
            patient_train = patient_train[:int(n_train_patients_value * 0.9)]
            patient_valid = patient_valid[:int(n_train_patients_value * 0.1)]

    if 'trainvalid' in lmdb_folder:
        patient_inference = patient_train + patient_valid
        if 'patient_internal_test' in splits:
            patient_inference = patient_inference + splits['patient_internal_test']
    else:
        patient_inference = splits['patient_test']
    patient_inference = set(patient_inference)

    inference_ids = sorted([t for t in working_ids if int(t.split('_')[0]) in patient_inference])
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

    inference_ids_split = [str(i) for i in np.array_split(inference_ids, n_splits)[split_idx]]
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
        (n_input_frames, 224, 224, 3),
        workers=loader_workers,
        on_error=skip_sample,
    ).prefetch(prefetch_batches)
    logging.info('Video loader: workers=%d, decode=%s, decode_threads=%d, prefetch_batches=%d',
                 loader_workers, video_decode_mode, video_decode_threads, prefetch_batches)

    # Layers take their dtype policy when they are created: the encoder computes in float16,
    # the heads (created after the policy is reset) in float32.
    _float32_global_average_pool()
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    try:
        encoder = build_encoder(n_input_frames, batch_size, movinet_chkp_dir)
    finally:
        tf.keras.mixed_precision.set_global_policy('float32')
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
    # dispatching each layer's ops from Python on every batch.
    # XLA compiles it into fused kernels, once per batch shape.
    @tf.function(input_signature=[tf.TensorSpec((None, n_input_frames, 224, 224, 3), tf.float32)],
                 jit_compile=True)
    def predict_batch(images):
        outputs = inference_model(images, training=False)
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
