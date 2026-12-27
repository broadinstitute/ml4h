# DROID training/inference speed-up: to-do list

Working list for the `maa-droid-optimization` branch. Tick items off as they land and
note measured results next to them. Numbers quoted under "why" come from synthetic
224×224 MJPEG AVIs on a 14-core ARM sandbox (no GPU): ratios should carry over,
absolute numbers will not.

## 0. Baseline on the GPU VM (do first; decides what matters)

- [x] Confirm past training/inference runs actually used the GPU. The V100 VM had no
      NVIDIA driver installed, so they may have run on CPU. Check a past run's startup log
      for the GPUs TensorFlow found. Assumed yes: past runs weren't on the V100 VM and
      trained at a reasonable rate.
- [x] Run `benchmark_inference.py` on the T4 (old vs fast recipe): see step 1.
- [x] Fix CUDA libraries in the image. `droid-tf-2-19` has the system cuDNN 9.18.1 (from
      the unpinned `apt-get install cudnn` in `docker/vm_boot_images/config/ubuntu.sh`),
      which can't find a matching cuBLASLt, so every convolution crashes. Workaround on the
      VM: a derived image that adds `tensorflow[and-cuda]==2.19.0` and puts the pip cuDNN and
      cuBLAS folders on `LD_LIBRARY_PATH`. Permanent fix belongs in the repo Dockerfiles.
      Fixed in `docker/droid/Dockerfile` (`ba6a9b6a`). Verified on the T4 with
      `droid-tf-2-19:rebuilt`: `benchmark_inference.py` ran on the GPU without crashing,
      512 synthetic clips, 9.8 clips/s, GPU util 45%. Not yet compared with the 18.0 clips/s
      above, which used 1,600 clips: rerun with `--studies 200 --views 8` before replacing
      `:latest` in Artifact Registry.
- [ ] Run `benchmark_dataloader.py` in the container on the real LMDBs, workers 2/4/8,
      with a sample larger than host RAM (cold reads). Record clips/s.
- [ ] During a real training run, watch `iostat -x 1` and `top`:
      high disk await + idle CPUs means I/O-bound; about one busy core means GIL-bound.
- [ ] Check the TensorBoard profile already captured at batches 20–30
      (`model_descriptions/echo.py`): time in `IteratorGetNext` vs device compute.
- [ ] Confirm `tf.io.decode_jpeg` decodes packets from a few production AVIs
      (some MJPEG writers omit Huffman tables). Needed before step 2.

## 1. Inference: compiled model call + buffered Parquet writes

Files: `echo_supervised_inference_recipe.py`, `benchmark_inference.py` (since removed),
`make_synthetic_inference_data.py`.

Cause of the slowdown: commit `9029cba3` ("Stream DROID inference predictions") replaced
`model.predict` (compiled graph) with eager per-batch `model(images)` calls.

Result on a T4 (1,600 synthetic clips, batch 16, 4 loader workers, embeddings on, warm
page cache): eager 0.6 clips/s with GPU util 3%; compiled 18.0 clips/s with GPU util 69%
(about 30x). Outputs identical (PASS). A second eager run was just as slow, so not a warm-up effect.

- [x] Wrap the forward pass in one `tf.function` (was eager, op by op from Python).
- [x] Buffer Parquet rows (`--write_rows`, default 4096) instead of one row group per batch.
- [x] Synthetic dataset + DROID-MVP run directory generator.
- [x] Benchmark script; outputs identical to the old recipe locally (CPU only).
- [x] Benchmark on the T4 and record the speedup here.
- [x] Fold the changes into `echo_supervised_inference_recipe.py` and delete the `_fast` copy.
- [ ] Optional: spread consecutive IDs across studies so loader workers don't queue
      on the same study's LMDB lock (inference IDs are sorted, so neighbours share a study).

## 1b. Inference: XLA and float16 encoder

GPU utilisation with the compiled model on the T4 was 70–98%, so the forward pass was the
main limit. `echo_supervised_inference_recipe.py` now compiles the forward pass with XLA
(`jit_compile=True`) and runs the MoViNet encoder in float16 (`mixed_float16`, heads float32),
always on. The comparison variants and `benchmark_inference_variants.py` were removed once
both were folded in (they are in git history, commits `c1733be6`–`a4633167`).

- [x] float16 needs MoViNet's `GlobalAveragePool3D` to sum in float32: its float16 sum over
      frames × pixels overflows to inf and every output becomes NaN.
      `droid_model.build_float16_encoder` applies the fix.
- [x] Folded into the recipe. On CPU (48 synthetic clips) its outputs differ from the previous
      float32 recipe by at most 8e-04 (probabilities) and 7.7e-04 (embeddings), with no NaNs and
      no class label changes.
- [x] T4 results (`benchmark_inference_variants.py`, 1,600 synthetic clips, batch 16,
      4 loader workers, median of 2 repeats; run before the memory columns were added):

      | variant          | clips/s | speedup | GPU util % | max diff vs baseline |
      |------------------|--------:|--------:|-----------:|---------------------:|
      | baseline         |    17.1 |   1.00x |         63 |                    – |
      | XLA              |    21.4 |   1.25x |         41 |              2.4e-06 |
      | float16          |    16.1 |   0.94x |         56 |              1.8e-03 |
      | XLA + float16    |    20.8 |   1.21x |         39 |              1.7e-03 |

      XLA gives the speedup. float16 adds no speed at batch 16 (within noise with XLA), because
      with XLA the GPU is busy only ~40% of the time: the loader is the limit (step 2). float16
      is kept anyway: it should cut activation memory, which allows larger batches, and batch
      size was not tuned here.
- [ ] Measure inference GPU memory (TF peak) at batch 16 with and without float16, then try
      larger `--batch_size` (32, 64) with XLA + float16 once the loader keeps up (step 2).
      The benchmark that reports memory was removed; restore it with
      `git checkout 5dbeba3c^ -- model_zoo/DROID/benchmark_inference.py model_zoo/DROID/benchmark_inference_variants.py model_zoo/DROID/echo_supervised_inference_recipe_xla.py`
      (or watch `nvidia-smi` during a normal run with `TF_FORCE_GPU_ALLOW_GROWTH=true`).

## 2. Dataloader: decode JPEGs in the tf.data graph, keep clips uint8 grayscale

GPU utilisation is 69% with the compiled model, and about 40% once XLA is on (step 1b), so
the loader is the main limit for inference. For training on the T4 it is not (step 5): step time
grows with batch size and GPU utilisation stays ~80%, so this mainly speeds up inference and
will matter for training on a faster GPU.

Why: PyAV decode runs under the GIL and stops scaling at about 4 threads (231 clips/s,
then 89 at 8 threads). Graph `tf.io.decode_jpeg(channels=1)` scaled to 1,230 clips/s at
8 threads. The videos are grayscale stored as RGB (Y plane identical to R), and float32
RGB is 12× the bytes of uint8 gray (294 MB vs 24 MB per batch of 16).

Files: `data_descriptions/video_io.py`, `data_descriptions/echo.py`,
`data_descriptions/echo_dataset.py`.

- [x] Python step returns only the selected frames' JPEG packet bytes (`tf.string`
      vector), keeping the existing frame-index logic (random start, stride, cyclic padding,
      the same single `np.random.randint` draw): `video_io.select_mjpeg_packets`.
- [x] Decode with `tf.io.decode_jpeg(channels=1)` in a parallel `map`; batch as uint8 `(B, T, H, W, 1)`.
      `dct_method='INTEGER_ACCURATE'`: TensorFlow's default fast IDCT is off from FFmpeg by up to
      2 levels, this one by at most 1 (mean 0.01) and costs about 6% decode time.
- [x] Fallback to the current PyAV path (uint8 luma from `decode_clip`) for non-MJPEG / non-AVI
      files, an unreliable frame index, `--video_decode_mode sequential`, and packets that are
      not self-contained JPEGs (no Huffman tables, as from some writers, or truncated).
- [x] Cast, scale to [0, 1] and tile to 3 channels: on the GPU for inference (inside the
      XLA-compiled `predict_batch`, which now takes uint8). Training does it on the GPU too,
      at the start of the train step (step 3). Validation batches are still float32 RGB, converted
      per clip in the loader's parallel step (a batch-wide conversion ran on one thread).
- [x] Tests: frame selection and random-start draws match `decode_clip` and pixels are within
      1 level (`test_video_loading.py`, including OpenCV-written AVIs).
- [x] Benchmark the loader alone (14-core ARM sandbox, synthetic 224x224 MJPEG, 32 frames
      at stride 2, random start, batch 16, 100-frame clips, warm cache), clips/s, old vs new:

      | loader workers | old (PyAV in `py_function`) | new (graph decode) |
      |---------------:|----------------------------:|-------------------:|
      |              1 |                         101 |                371 |
      |              2 |                         168 |                657 |
      |              4 |                         189 |              1,155 |
      |              8 |                          88 |              1,107 |

      The old loader stops scaling at 4 workers, as expected. The new one is limited by the
      Python step (read an LMDB value and demux), not the decode: with prefetched packets the
      graph decode alone reaches 2,900 clips/s at 8 threads and 3,500 at 12, but `py_function`
      calls contend for the GIL (8 concurrent readers delivered a tenth of what 1-2 did). The
      Python step therefore gets `read_workers=2` threads (`echo_dataset.READ_WORKERS`)
      and the decode all `workers`.
- [ ] Run `benchmark_loaders.py` on the T4 (old vs new loader: loader alone, training and inference
      end to end, and how far the predictions differ), from the repo root in the container:
      `python model_zoo/DROID/benchmark_loaders.py --data_dir /data/droid-synth --output /data/droid-loader-bench`.
      The loader is now
      several times faster than the GPU needs, so expect inference GPU utilisation to rise from
      ~40%; then try larger inference batches (step 1b). Loader alone in the sandbox (clips/s old
      -> new at 8 workers): train 89 -> 750, inference 114 -> 1,070, train with augmentations
      79 -> 119 (the eager per-clip transforms limit it: step 3).
- [ ] Check production AVIs: how many take the PyAV fallback (no Huffman tables, non-MJPEG)?
      Each one costs the old decode speed. Counting them per run would show it.
- [ ] Cold reads: one Python reader thread's disk wait is the new limit if clips are not in the
      page cache. Run `benchmark_dataloader.py` on real LMDBs and try `read_workers` 1/2/4.
- [x] Note for users: predictions are not bit-identical to earlier runs (within 1 level of 255
      per pixel, from the JPEG decoder). A JPEG corrupted inside a frame now stops inference
      from the graph decode and is not reported per sample by `on_error` (truncated or table-less
      JPEGs still are: they take the PyAV path).
- Quick interim option if needed: keep PyAV but return the Y plane as uint8
  (about 2x per thread; still collapses past 4 threads).

## 3. Augmentations on the GPU, per batch

Why: transforms ran eagerly per clip inside `py_function`, holding the GIL and producing another
float32 copy. They are off by default (`--transforms`, applied with `--transform_prob`, 0.05), so
this speeds up only runs that enable them; the uint8 training input below helps every run.

- [x] `data_descriptions/transforms.py` operates on a batch `(B, T, H, W, C)` with per-clip
      parameters (`apply_batch`); the per-clip call `transform(video)` goes through the same code
      as a batch of one. All five transforms are XLA-compatible, because Keras compiles the whole
      train step: `RandomJitterRotate` uses `warp_bilinear` (gathers, same map as
      `ImageProjectiveTransformV3`, which has no XLA kernel) instead of that op.
- [x] Same distributions and shared-across-frames behaviour (`test_batched_transforms.py`):
      the warp matches `ImageProjectiveTransformV3` to 1e-5, the jitter/rotate matches the old
      per-clip code for the same random draws, parameters are shared across a clip's frames and
      differ between clips, `p` gates per clip, and every transform compiles with XLA at a dynamic
      batch size. One difference: random numbers now come from TensorFlow's global generator
      (`tf.random.set_seed`), and the sector-mask / brightness-contrast branch choices are made per
      clip as before.
- [x] The training loader yields uint8 grayscale (`make_dataset(..., uint8_clips=True)`) and
      `model_descriptions.clip_input.train_on_uint8_clips(model, transforms)` wraps the model's
      `train_step`: scale, tile to 3 channels, augment, all inside the XLA-compiled step. The
      model, its saved weights and checkpoints are unchanged; validation stays float32 RGB.
      Tested under Keras 3 and legacy `tf_keras`, with XLA, float16 and `LossScaleOptimizer`.
- [ ] T4: `benchmark_loaders.py --stages training --transforms jitter_rotate sector_mask flip
      gaussian_noise brightness_contrast --transform_prob 0.5` (old tree: CPU per clip; new: GPU
      per batch), and the same without `--transforms` to see the smaller host-to-device copy alone.
      Check that a real run with `--transforms` still trains (loss and validation metrics sensible).
- Cost: on a CPU the batched jitter/rotate is slower than the old op (21 ms under XLA vs 11 ms for
  4 clips of 32x224x224x3); it is meant for the GPU, and the recipe no longer uses the CPU path.

## 4. tf.data pipeline settings

- [ ] Training: `deterministic=False` so one slow read doesn't stall the batch
      (validation/inference stay deterministic).
- [ ] Prefetch more than one batch once batches are uint8 (cheap at 24 MB).
- [ ] Re-tune `--loader_workers` after step 2; consider re-enabling autotune.

## 5. Training

- [x] XLA and mixed precision (`mixed_float16`, float32 heads, `LossScaleOptimizer`). Compared
      with copies of the recipe and `benchmark_training_variants.py` (now in git history), which
      trains each for 2 epochs on 1,600 synthetic clips with random labels. T4, batch 4,
      32 frames, 1 repeat:

      | variant          | clips/s | speedup | step ms | GPU util % | mem bw % | mem GiB | TF peak GiB |  loss |
      |------------------|--------:|--------:|--------:|-----------:|---------:|--------:|------------:|------:|
      | baseline         |     3.9 |   1.00x |    1033 |         97 |       78 |    13.6 |        10.2 | 1.684 |
      | XLA              |     7.3 |   1.90x |     544 |         83 |       43 |    12.2 |         4.4 | 1.679 |
      | float16          |     4.5 |   1.16x |     890 |         95 |       70 |     8.1 |         7.8 | 1.689 |
      | XLA + float16    |     9.2 |   2.39x |     428 |         80 |       34 |     6.2 |         3.0 | 1.686 |

      Unlike inference, float32 training kept the GPU ~97% busy, so float16 helps, and the two
      add up. Both are now always on in `echo_supervised_training_recipe.py`. Losses agree, but
      the labels are noise: still check a real task.
- [ ] Train one real task with XLA + float16 and compare validation metrics with an earlier
      float32 run.
- [x] Larger batches: `benchmark_training.py --batch_sizes 4 8 16 32 64` on the T4 (results in the
      next item): no speed-up, so keep batch 4. Without
      `--learning_rate` the recipe's learning rate is 5e-5 x batch size, so a new batch size also
      changes training.
- [x] GPU util is ~80% with both on, but larger batches did not help (T4, XLA + float16, 1 repeat:
      batch 4/8/16 = 9.4/9.8/10.1 clips/s; 32 and 64 ran out of memory), so the T4 is compute-bound
      and the loader is not the training limit there. Keep batch 4.
- [ ] `--fine_tune` (frozen backbone): option to compute embeddings once and train
      heads on the cache (trade-off: no random start frames or augmentation).
- [ ] `SurvivalMetricsCallback` repeats the whole validation set every 5 epochs, and
      `--run_validation_inference` does it again at the end: reuse predictions or make
      them cheaper.

## 6. Storage (only if step 0 shows cold reads dominate)

Warm-cache read + demux is about 5% of clip time, so this is last.

- [ ] Increase block-device readahead on the persistent disk.
- [ ] Stage the working set on a local SSD.
- [ ] Repack into a few large shards with a per-frame index, so a clip reads only its frames.
