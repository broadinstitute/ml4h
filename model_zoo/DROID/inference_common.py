"""Pieces shared by the DROID inference recipe and the embedding pipelines.

``select_rows`` and ``inference_sample_ids`` choose which clips to run, from the wide file
and the splits file, exactly as ``echo_supervised_inference_recipe.py`` always has.
``ParquetBatchWriter`` streams per-batch outputs to one Parquet file.
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tensorflow as tf

from echo_defines import category_dictionaries

FILTER_COLUMNS = ('view', 'doppler', 'quality', 'canonical')


class ParquetBatchWriter:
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


def select_rows(wide_df, views=None, doppler=None, quality=None, canonical=None):
    """Rows of the wide file whose predicted view, doppler, quality and canonical labels are
    among those given (names from ``echo_defines.category_dictionaries``). None or empty keeps
    every value of that column."""
    keep = np.ones(len(wide_df), dtype=bool)
    for column, selected in zip(FILTER_COLUMNS, (views, doppler, quality, canonical)):
        if selected:
            indices = [category_dictionaries[column][name] for name in selected]
            keep &= wide_df[f'{column}_prediction'].isin(indices).to_numpy()
    return wide_df[keep].copy()


def inference_patients(splits, lmdb_folder, n_train_patients='all'):
    """The patients to run, from a splits dictionary (``read_json(splits_file)``).

    An LMDB folder whose name contains ``trainvalid`` holds training, validation and internal
    test patients; any other holds the test patients. ``n_train_patients`` (a fraction, or a
    patient count split 90/10) limits the training and validation patients, as in training.
    """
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
        patients = patient_train + patient_valid
        if 'patient_internal_test' in splits:
            patients = patients + splits['patient_internal_test']
    else:
        patients = splits['patient_test']
    return set(patients)


def inference_sample_ids(sample_ids, patients=None):
    """Sorted ``<patient>_<study>_<view>`` IDs, keeping only ``patients`` when given."""
    if patients is None:
        return sorted(sample_ids)
    return sorted(t for t in sample_ids if int(t.split('_')[0]) in patients)


def split_sample_ids(sample_ids, split_idx, n_splits):
    """The ``split_idx``-th of ``n_splits`` contiguous parts of ``sample_ids``, as strings."""
    if not 0 <= split_idx < n_splits:
        raise ValueError(f'split_idx must be in [0, {n_splits})')
    return [str(i) for i in np.array_split(np.asarray(sample_ids, dtype=object), n_splits)[split_idx]]
