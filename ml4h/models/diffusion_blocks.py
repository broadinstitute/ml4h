import datetime
import logging
import os
import math

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import keras
from keras import layers
from keras.models import load_model
from keras.saving import register_keras_serializable

from ml4h.defines import (
    DEFAULT_ATTENTION_RESOLUTIONS,
    DEFAULT_DIFFUSION_MIN_SIGNAL_RATE,
    DEFAULT_DIFFUSION_MAX_SIGNAL_RATE,
    IMAGE_EXT,
)
from ml4h.TensorMap import TensorMap, Interpretation
from ml4h.metrics import FrechetInceptionDistance, KernelInceptionDistance
from ml4h.normalizer import Standardize

Tensor = tf.Tensor

# architecture
embedding_dims = 256
embedding_max_frequency = 1000.0

# optimization
ema = 0.999
PER_IMAGE_SIGMOID_LOSSES = (
    'sigmoid_per_image', 'sigmoid_per_image_matched', 'sigmoid_per_image_intermediate',
)

# plotting - increased for higher quality
plot_diffusion_steps = 100


def _validate_diffusion_signal_rates(diffusion_min_signal_rate, diffusion_max_signal_rate):
    if not 0 < diffusion_min_signal_rate < diffusion_max_signal_rate <= 1:
        raise ValueError("Expected 0 < diffusion_min_signal_rate < diffusion_max_signal_rate <= 1.")


@register_keras_serializable()
def sinusoidal_embedding(x, dims=1):
    embedding_min_frequency = 1.0
    frequencies = tf.exp(
        tf.linspace(
            tf.math.log(embedding_min_frequency),
            tf.math.log(embedding_max_frequency),
            embedding_dims // 2,
        ),
    )
    angular_speeds = 2.0 * math.pi * frequencies
    if dims == 1:
        embeddings = tf.concat([tf.sin(angular_speeds * x)], axis=2)
    elif dims == 2:
        embeddings = tf.concat([tf.sin(angular_speeds * x), tf.cos(angular_speeds * x)], axis=3)
    elif dims == 3:
        embeddings = tf.concat(
            [tf.sin(angular_speeds * x), tf.cos(angular_speeds * x), -tf.sin(angular_speeds * x)],
            axis=4,
        )
    else:
        raise ValueError(f'No support for 4d or more.')
    return embeddings


@register_keras_serializable()
def log_snr_embedding(noise_variances):
    """Encode one noise level per example, retaining singleton spatial dimensions."""
    variance = tf.clip_by_value(tf.cast(noise_variances, tf.float32), 1e-7, 1.0 - 1e-7)
    log_snr = tf.math.log1p(-variance) - tf.math.log(variance)
    frequencies = tf.exp(tf.linspace(0.0, -math.log(embedding_max_frequency), embedding_dims // 2))
    angles = log_snr * frequencies
    return tf.concat([tf.sin(angles), tf.cos(angles)], axis=-1)


def _condition_on_noise(x, noise_variances, upsample, adaptive_group_norm):
    if adaptive_group_norm:
        embedding = layers.Lambda(log_snr_embedding, dtype="float32")(noise_variances)
        embedding = layers.Dense(embedding_dims, activation="silu")(embedding)
        embedding = layers.Dense(embedding_dims, activation="silu")(embedding)
        return x, embedding

    # Rebuild the input-only conditioning used by earlier checkpoints.
    embedding = layers.Lambda(sinusoidal_embedding)(noise_variances)
    size = x.shape[1] if len(x.shape) == 3 else x.shape[1:-1]
    embedding = upsample(size=size)(embedding)
    return layers.Concatenate()([x, embedding]), None


def get_norm_groups(channels, max_groups=32):
    """Dynamically compute number of groups for GroupNorm based on channel count."""
    for g in [max_groups, 16, 8, 4, 2, 1]:
        if channels % g == 0 and channels >= g:
            return g
    return 1


@register_keras_serializable()
class SelfAttention2D(layers.Layer):
    """Multi-head self-attention for 2D feature maps.

    Critical for capturing long-range dependencies in larger images.
    Applied at lower resolutions (e.g., 32x32, 16x16, 8x8) for efficiency.
    """
    def __init__(self, channels, num_heads=8, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = max(channels // num_heads, 1)

    def build(self, input_shape):
        self.norm = tf.keras.layers.GroupNormalization(
            groups=get_norm_groups(self.channels), axis=-1
        )
        self.qkv = layers.Dense(self.channels * 3, use_bias=False)
        self.proj = layers.Dense(self.channels)
        super().build(input_shape)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        h, w = x.shape[1], x.shape[2]

        # Normalize and reshape for attention
        x_norm = self.norm(x)
        x_flat = tf.reshape(x_norm, [batch_size, h * w, self.channels])

        # Compute Q, K, V
        qkv = self.qkv(x_flat)
        qkv = tf.reshape(qkv, [batch_size, h * w, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])  # [3, B, heads, seq, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        scale = tf.math.rsqrt(tf.cast(self.head_dim, tf.float32))
        attn = tf.matmul(q, k, transpose_b=True) * scale
        attn = tf.nn.softmax(attn, axis=-1)

        # Apply attention to values
        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 1, 3])  # [B, seq, heads, head_dim]
        out = tf.reshape(out, [batch_size, h * w, self.channels])
        out = self.proj(out)
        out = tf.reshape(out, [batch_size, h, w, self.channels])

        return x + out  # Residual connection

    def get_config(self):
        config = super().get_config()
        config.update({
            'channels': self.channels,
            'num_heads': self.num_heads,
        })
        return config


@register_keras_serializable()
class SelfAttention1D(layers.Layer):
    """Multi-head self-attention for 1D sequences (e.g., ECGs)."""
    def __init__(self, channels, num_heads=8, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = max(channels // num_heads, 1)

    def build(self, input_shape):
        self.norm = tf.keras.layers.GroupNormalization(
            groups=get_norm_groups(self.channels), axis=-1
        )
        self.qkv = layers.Dense(self.channels * 3, use_bias=False)
        self.proj = layers.Dense(self.channels)
        super().build(input_shape)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        seq_len = x.shape[1]

        # Normalize
        x_norm = self.norm(x)

        # Compute Q, K, V
        qkv = self.qkv(x_norm)
        qkv = tf.reshape(qkv, [batch_size, seq_len, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        scale = tf.math.rsqrt(tf.cast(self.head_dim, tf.float32))
        attn = tf.matmul(q, k, transpose_b=True) * scale
        attn = tf.nn.softmax(attn, axis=-1)

        # Apply attention
        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 1, 3])
        out = tf.reshape(out, [batch_size, seq_len, self.channels])
        out = self.proj(out)

        return x + out

    def get_config(self):
        config = super().get_config()
        config.update({
            'channels': self.channels,
            'num_heads': self.num_heads,
        })
        return config


@register_keras_serializable()
class AdaptiveGroupNormalization(layers.Layer):
    """Modulate normalized channels with a block-specific projection of the noise embedding."""

    def __init__(self, groups=32, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups
        self.norm = layers.GroupNormalization(groups=groups, scale=False, center=False)

    def build(self, input_shape):
        feature_shape, embedding_shape = input_shape
        self.norm.build(feature_shape)
        self.projection = layers.Dense(2 * feature_shape[-1])
        self.projection.build(embedding_shape)
        super().build(input_shape)

    def call(self, inputs):
        features, embedding = inputs
        scale, shift = tf.split(self.projection(embedding), 2, axis=-1)
        return self.norm(features) * (1.0 + scale) + shift

    def get_config(self):
        return {**super().get_config(), "groups": self.groups}


def _residual_branch(x, width, conv, kernel_size, groups, noise_embedding):
    groups = get_norm_groups(width, groups)
    x = layers.GroupNormalization(groups=get_norm_groups(x.shape[-1], groups))(x)
    x = layers.Activation('silu')(x)
    x = conv(width, kernel_size=kernel_size, padding="same")(x)

    if noise_embedding is None:
        x = layers.GroupNormalization(groups=groups)(x)
    else:
        x = AdaptiveGroupNormalization(groups=groups)([x, noise_embedding])
    x = layers.Activation('silu')(x)
    return conv(width, kernel_size=kernel_size, padding="same")(x)


@register_keras_serializable()
def residual_block(width, conv, kernel_size, groups=32, noise_embedding=None):
    def apply(x):
        # shortcut
        input_channels = x.shape[-1]
        if input_channels != width:
            residual = conv(width, kernel_size=1)(x)
        else:
            residual = x

        x = _residual_branch(x, width, conv, kernel_size, groups, noise_embedding)
        return layers.Add()([x, residual])
    return apply

@register_keras_serializable()
def down_block(width, block_depth, conv, pool, kernel_size, groups=32, use_attention=False, attention_heads=8,
               ndim=2, noise_embedding=None):
    def apply(x):
        x, skips = x
        for _ in range(block_depth):
            x = residual_block(width, conv, kernel_size, groups=groups, noise_embedding=noise_embedding)(x)
            skips.append(x)
        # Apply self-attention after residual blocks if enabled
        if use_attention:
            if ndim == 2:
                x = SelfAttention2D(width, num_heads=attention_heads)(x)
            elif ndim == 1:
                x = SelfAttention1D(width, num_heads=attention_heads)(x)
        x = pool(pool_size=2)(x)
        return x
    return apply

@register_keras_serializable()
def up_block(width, block_depth, conv, upsample, kernel_size, groups=32, use_attention=False, attention_heads=8,
             ndim=2, noise_embedding=None):
    def apply(x):
        x, skips = x
        x = upsample(size=2)(x)
        for _ in range(block_depth):
            x = layers.Concatenate()([x, skips.pop()])
            x = residual_block(width, conv, kernel_size, groups=groups, noise_embedding=noise_embedding)(x)
        # Apply self-attention after residual blocks if enabled
        if use_attention:
            if ndim == 2:
                x = SelfAttention2D(width, num_heads=attention_heads)(x)
            elif ndim == 1:
                x = SelfAttention1D(width, num_heads=attention_heads)(x)
        return x
    return apply


def _available_attention_resolutions(input_shape, widths):
    """Sequence lengths or image heights where the unconditional U-Net can apply self-attention."""
    if len(input_shape) not in (2, 3):
        return []
    sizes = [input_shape[0] // 2**level for level in range(len(widths))]
    # Down/up blocks are selectable. The bottleneck only supports its automatic attention.
    if sizes and sizes[-1] > 32:
        sizes.pop()
    return [size for size in sizes if size > 0]


@register_keras_serializable()
def get_network(input_shape, widths, block_depth, kernel_size, attention_resolutions=None, attention_heads=8,
                adaptive_group_norm=True):
    """Build a U-Net with optional self-attention at specified resolutions.

    Args:
        input_shape: Shape of input images (H, W, C) or (L, C) for 1D
        widths: List of channel widths for each U-Net level
        block_depth: Number of residual blocks per level
        kernel_size: Convolution kernel size
        attention_resolutions: Sequence lengths or image heights for down/up block self-attention.
                              None uses the applicable defaults. An empty list skips these blocks'
                              attention. The bottleneck uses attention at sizes of 32 or less.
        attention_heads: Number of attention heads
        adaptive_group_norm: Condition every residual block on noise level for new models.
    """
    available = _available_attention_resolutions(input_shape, widths)
    if attention_resolutions is None:
        attention_resolutions = DEFAULT_ATTENTION_RESOLUTIONS
    else:
        invalid = [size for size in attention_resolutions if size not in available]
        if invalid:
            raise ValueError(
                f'Invalid --attention_resolutions {invalid} for input shape {tuple(input_shape)} '
                f'and --dense_blocks {list(widths)}. Available self-attention resolutions are {available}. '
                'Pass --attention_resolutions without sizes to skip down/up block attention.'
            )

    noisy_images = keras.Input(shape=input_shape)
    conv, upsample, pool, _ = layers_from_shape_control(input_shape)
    noise_variances = keras.Input(shape=[1] * len(input_shape))

    # Determine dimensionality (1D for ECG, 2D for images)
    ndim = len(input_shape) - 1  # subtract channel dim

    x = conv(widths[0], kernel_size=1)(noisy_images)
    x, noise_embedding = _condition_on_noise(x, noise_variances, upsample, adaptive_group_norm)

    # Track spatial resolution for attention decisions
    current_resolution = input_shape[0]  # Start with input resolution

    skips = []
    for i, width in enumerate(widths[:-1]):
        # Check if we should apply attention at this resolution
        use_attention = (current_resolution in attention_resolutions) and ndim <= 2
        x = down_block(
            width, block_depth, conv, pool, kernel_size,
            use_attention=use_attention, attention_heads=attention_heads, ndim=ndim, noise_embedding=noise_embedding,
        )([x, skips])
        current_resolution = current_resolution // 2

    # The bottleneck automatically attends whenever its resolution supports attention.
    use_bottleneck_attention = current_resolution in available
    for _ in range(block_depth):
        x = residual_block(widths[-1], conv, kernel_size, noise_embedding=noise_embedding)(x)
    if use_bottleneck_attention:
        if ndim == 2:
            x = SelfAttention2D(widths[-1], num_heads=attention_heads)(x)
        elif ndim == 1:
            x = SelfAttention1D(widths[-1], num_heads=attention_heads)(x)

    # Up path - mirror the attention pattern
    for i, width in enumerate(reversed(widths[:-1])):
        current_resolution = current_resolution * 2
        use_attention = (current_resolution in attention_resolutions) and ndim <= 2
        x = up_block(
            width, block_depth, conv, upsample, kernel_size,
            use_attention=use_attention, attention_heads=attention_heads, ndim=ndim, noise_embedding=noise_embedding,
        )([x, skips])

    x = conv(input_shape[-1], kernel_size=1, kernel_initializer="zeros")(x)

    return keras.Model([noisy_images, noise_variances], x, name="residual_unet")


def layers_from_shape_control(input_shape):
    if len(input_shape) == 2:
        return layers.Conv1D, layers.UpSampling1D, layers.AveragePooling1D, tuple(
            [slice(None), np.newaxis, slice(None)],
        )
    elif len(input_shape) == 3:
        return layers.Conv2D, layers.UpSampling2D, layers.AveragePooling2D, tuple(
            [slice(None), np.newaxis, np.newaxis, slice(None)],
        )
    elif len(input_shape) == 4:
        return layers.Conv3D, layers.UpSampling3D, layers.AveragePooling3D, tuple(
            [slice(None), np.newaxis, np.newaxis, np.newaxis, slice(None)],
        )


def condition_layer_film(input_tensor, control_vector, filters):
    # Transform control into gamma and beta
    gamma = layers.Dense(filters, activation="linear")(control_vector)
    beta = layers.Dense(filters, activation="linear")(control_vector)

    # Reshape gamma and beta to match the spatial dimensions
    # if 4 == len(input_tensor.shape):
    #     gamma = tf.reshape(gamma, (-1, 1, 1, filters))
    #     beta = tf.reshape(beta, (-1, 1, 1, filters))
    # elif 3 == len(input_tensor.shape):
    #     gamma = tf.reshape(gamma, (-1, 1, filters))
    #     beta = tf.reshape(beta, (-1, 1, filters))
    # Apply FiLM (Feature-wise Linear Modulation)
    return input_tensor * gamma + beta


def residual_block_control(
    width,
    conv,
    kernel_size,
    attention_heads,
    condition_strategy,
    groups: int = 32,
    noise_embedding=None,
):
    def apply(inputs):
        x, control = inputs
        # ─── shortcut ─────────────────────────────────────────────
        in_channels = x.shape[-1]
        if in_channels != width:
            residual = conv(width, kernel_size=1)(x)
        else:
            residual = x

        # ─── conditioning ─────────────────────────────────────────
        if condition_strategy == 'cross_attention':
            x = layers.MultiHeadAttention(
                num_heads=attention_heads, key_dim=width
            )(x, control)
        elif condition_strategy == 'concat':
            x = layers.Concatenate()([x, control])
        elif condition_strategy == 'film':
            x = condition_layer_film(x, control, in_channels)

        x = _residual_branch(x, width, conv, kernel_size, groups, noise_embedding)
        return layers.Add()([x, residual])

    return apply


def down_block_control(
    width,
    block_depth,
    conv,
    pool,
    kernel_size,
    attention_heads,
    condition_strategy,
    groups: int = 32,
    noise_embedding=None,
):
    def apply(inputs):
        x, skips, control = inputs
        for _ in range(block_depth):
            x = residual_block_control(
                width,
                conv,
                kernel_size,
                attention_heads,
                condition_strategy,
                groups=groups,
                noise_embedding=noise_embedding,
            )([x, control])
            skips.append(x)
        x = pool(pool_size=2)(x)
        return x

    return apply


def up_block_control(
    width,
    block_depth,
    conv,
    upsample,
    kernel_size,
    attention_heads,
    condition_strategy,
    groups: int = 32,
    noise_embedding=None,
):
    def apply(inputs):
        x, skips, control = inputs
        x = upsample(size=2)(x)
        for _ in range(block_depth):
            x = layers.Concatenate()([x, skips.pop()])
            x = residual_block_control(
                width,
                conv,
                kernel_size,
                attention_heads,
                condition_strategy,
                groups=groups,
                noise_embedding=noise_embedding,
            )([x, control])
        return x

    return apply


def get_control_network(
    input_shape,
    widths,
    block_depth,
    kernel_size,
    control_size,
    attention_window,
    attention_heads,
    attention_modulo,
    condition_strategy,
    groups: int = 32,
    adaptive_group_norm=True,
):
    noisy_images = keras.Input(shape=input_shape)
    noise_variances = keras.Input(shape=[1] * len(input_shape))
    conv, upsample, pool, control_idxs = layers_from_shape_control(input_shape)
    control = keras.Input(shape=(control_size,))

    x = conv(widths[0], kernel_size=1)(noisy_images)
    x, noise_embedding = _condition_on_noise(x, noise_variances, upsample, adaptive_group_norm)

    skips = []
    # ─── down blocks ────────────────────────────────────────────
    for i, width in enumerate(widths[:-1]):
        use_control = (attention_modulo > 1 and (i+1) % attention_modulo == 0)
        if use_control:
            # recompute c2 at this resolution...
            c2 = upsample(size=x.shape[1:-1] if len(input_shape)>2 else x.shape[-2])(control[control_idxs])
            x = down_block_control(
                width,
                block_depth,
                conv,
                pool,
                kernel_size,
                attention_heads,
                condition_strategy,
                groups=groups,
                noise_embedding=noise_embedding,
            )([x, skips, c2])
        else:
            x = down_block(width, block_depth, conv, pool, kernel_size, noise_embedding=noise_embedding)([x, skips])

    # ─── bottleneck ────────────────────────────────────────────
    c2 = upsample(size=x.shape[1:-1] if len(input_shape)>2 else x.shape[-2])(control[control_idxs])
    for _ in range(block_depth):
        x = residual_block_control(
            widths[-1],
            conv,
            kernel_size,
            attention_heads,
            condition_strategy,
            groups=groups,
            noise_embedding=noise_embedding,
        )([x, c2])

    # ─── up blocks ──────────────────────────────────────────────
    for i, width in enumerate(reversed(widths[:-1])):
        use_control = (attention_modulo > 1 and (len(widths)-1 - i) % attention_modulo == 0)
        if use_control:
            up_size = skips[-1].shape[1:-1] if len(input_shape) > 2 else skips[-1].shape[1]
            c2 = upsample(size=up_size)(control[control_idxs])
            x = up_block_control(
                width,
                block_depth,
                conv,
                upsample,
                kernel_size,
                attention_heads,
                condition_strategy,
                groups=groups,
                noise_embedding=noise_embedding,
            )([x, skips, c2])
        else:
            x = up_block(width, block_depth, conv, upsample, kernel_size, noise_embedding=noise_embedding)([x, skips])

    # ─── final convs ────────────────────────────────────────────
    x = conv(input_shape[-1], kernel_size=1, activation="linear", kernel_initializer="zeros")(x)

    return keras.Model([noisy_images, noise_variances, control], x, name="control_unet")


def get_control_embed_model(output_maps, control_size):
    control_ins = []
    logging.info(f'Build control embedder on :{output_maps}')
    for cm in output_maps:
        control_ins.append(keras.Input(shape=cm.shape, name=cm.output_name()))
    c = layers.Concatenate()(control_ins)
    c = layers.Dense(control_size, activation='linear')(c)
    return keras.Model(control_ins, c, name='control_embed')

class _DiffusionImageMetrics:
    def __init__(self, image_shape, image_range):
        self.kid = KernelInceptionDistance(name="kid", input_shape=image_shape, kernel_image_size=299)
        self.fid = FrechetInceptionDistance()
        self.image_range = image_range

    def update_state(self, real, generated):
        # Convert both sets with the same pixel range.
        real = tf.cast(real, tf.float32)
        generated = tf.cast(generated, tf.float32)
        if self.image_range is None:
            real_min, real_max = tf.reduce_min(real), tf.reduce_max(real)
            low = tf.where(real_min >= 0, 0.0, tf.minimum(real_min, -1.0))
            high = tf.where(real_max <= 1, 1.0, tf.maximum(real_max, tf.where(real_min >= 0, 255.0, 1.0)))
        else:
            low, high = self.image_range
        real = tf.clip_by_value((real - low) / (high - low), 0.0, 1.0)
        generated = tf.clip_by_value((generated - low) / (high - low), 0.0, 1.0)
        real_features = self.kid.encode(real)
        generated_features = self.kid.encode(generated)
        self.kid.update_features(real_features, generated_features)
        self.fid.update_state(real_features, generated_features)


class _DiffusionWithImageMetrics(keras.Model):
    def __init__(self, inspection_image_range=None, adaptive_group_norm=True, **kwargs):
        super().__init__(**kwargs)
        self.adaptive_group_norm = adaptive_group_norm
        self.inspection_image_range = tuple(inspection_image_range) if inspection_image_range is not None else None
        self._image_metrics = None

    def configure_inspection(self, inspect_model, tensor_map):
        self.inspect_model = inspect_model
        previous_metrics = self._image_metrics
        if tensor_map.axes() == 3 and isinstance(tensor_map.normalization, Standardize):
            normalization = tensor_map.normalization
            self.inspection_image_range = (
                float(-normalization.mean / normalization.std),
                float((255.0 - normalization.mean) / normalization.std),
            )
        if inspect_model and tensor_map.axes() == 3:
            if self._image_metrics is None or self._image_metrics.image_range != self.inspection_image_range:
                self._image_metrics = _DiffusionImageMetrics(tensor_map.shape, self.inspection_image_range)
        else:
            self._image_metrics = None
        if self._image_metrics is not previous_metrics:
            self.test_function = None

    def get_config(self):
        return {
            **super().get_config(),
            "inspection_image_range": self.inspection_image_range,
            "adaptive_group_norm": self.adaptive_group_norm,
        }

    @property
    def _training_metrics(self):
        return [self.noise_loss_tracker, self.image_loss_tracker, self.mse_metric, self.mae_metric]

    @property
    def metrics(self):
        metrics = self._training_metrics
        if self._image_metrics is not None:
            metrics.extend([self._image_metrics.kid, self._image_metrics.fid])
        return metrics

    def _test_metrics_result(self):
        logs = {metric.name: metric.result() for metric in self._training_metrics}
        if self._image_metrics is not None:
            logs["kid"] = self._image_metrics.kid.result()
        return logs

    def _get_metrics_result_or_logs(self, logs):
        if "kid" in logs and self._image_metrics is not None:
            # Keras calls this at the end of evaluation. Compute pooled FID once.
            return self.get_metrics_result()
        return super()._get_metrics_result_or_logs(logs)

    def test_on_batch(self, x, y=None, sample_weight=None, return_dict=False):
        if self._image_metrics is None:
            return super().test_on_batch(x, y=y, sample_weight=sample_weight, return_dict=return_dict)
        logs = super().test_on_batch(x, y=y, sample_weight=sample_weight, return_dict=True)
        logs = self._get_metrics_result_or_logs(logs)
        return logs if return_dict else self._flatten_metrics_in_order(logs)


@register_keras_serializable()
class DiffusionModel(_DiffusionWithImageMetrics):
    def __init__(self, tensor_map, batch_size, widths, block_depth, kernel_size, diffusion_loss, sigmoid_beta, inspect_model,
                 attention_resolutions=None, attention_heads=8, prediction_type='v', sampler='ddim',
                 name=None, diffusion_min_signal_rate=DEFAULT_DIFFUSION_MIN_SIGNAL_RATE,
                 diffusion_max_signal_rate=DEFAULT_DIFFUSION_MAX_SIGNAL_RATE,
                 **kwargs):
        """Diffusion model for image and waveform generation.

        Args:
            tensor_map: TensorMap defining input shape and properties
            batch_size: Training batch size
            widths: List of channel widths for U-Net levels
            block_depth: Number of residual blocks per level
            kernel_size: Convolution kernel size
            diffusion_loss: Loss type (mean_squared_error, mean_absolute_error,
                            sigmoid, sigmoid_per_image, sigmoid_per_image_matched,
                            or sigmoid_per_image_intermediate)
            sigmoid_beta: Beta parameter for sigmoid loss weighting
            inspect_model: Whether to compute expensive metrics during validation
            attention_resolutions: Sequence lengths or image heights for down/up block self-attention.
                                   An empty list leaves only automatic bottleneck attention.
            attention_heads: Number of attention heads (default 8)
            prediction_type: 'eps' for noise prediction, 'v' for v-prediction (better for high resolution)
            sampler: 'ddpm' for original sampler, 'ddim' for deterministic higher-quality sampling
            diffusion_min_signal_rate: Signal rate at the noisy end of the schedule (t=1).
            diffusion_max_signal_rate: Signal rate at the clean end of the schedule (t=0).
        """
        super().__init__(name=name, **kwargs)

        self.tensor_map     = tensor_map
        self.batch_size     = batch_size
        self.widths         = widths
        self.block_depth    = block_depth
        self.kernel_size    = kernel_size
        self.diffusion_loss = diffusion_loss
        self.sigmoid_beta   = sigmoid_beta
        if attention_resolutions is None:
            available = _available_attention_resolutions(tensor_map.shape, widths)
            attention_resolutions = [size for size in DEFAULT_ATTENTION_RESOLUTIONS if size in available]
        self.attention_resolutions = attention_resolutions
        self.attention_heads = attention_heads
        self.prediction_type = prediction_type
        self.sampler = sampler
        _validate_diffusion_signal_rates(diffusion_min_signal_rate, diffusion_max_signal_rate)
        self.diffusion_min_signal_rate = float(diffusion_min_signal_rate)
        self.diffusion_max_signal_rate = float(diffusion_max_signal_rate)

        if diffusion_loss == 'sigmoid_per_image_matched':
            # Training and validation sample time uniformly. Use midpoint quadrature for E[w(t)].
            times = (tf.range(1024, dtype=tf.float32) + 0.5) / 1024
            noise_rates, signal_rates = self.diffusion_schedule(times)
            self.mean_sigmoid_weight = tf.reduce_mean(self._sigmoid_weights(noise_rates, signal_rates))

        self.normalizer = layers.Normalization()
        self.normalizer.build((None,) + tuple(self.tensor_map.shape))
        self.network = get_network(
            self.tensor_map.shape, widths, block_depth, kernel_size,
            attention_resolutions=self.attention_resolutions,
            attention_heads=self.attention_heads, adaptive_group_norm=self.adaptive_group_norm,
        )
        self.ema_network = keras.models.clone_model(self.network)

        self.noise_loss_tracker = keras.metrics.Mean(name="n_loss")
        self.image_loss_tracker = keras.metrics.Mean(name="i_loss")
        self.mse_metric = tf.keras.metrics.MeanSquaredError(name="mse")
        self.mae_metric = tf.keras.metrics.MeanAbsoluteError(name="mae")
        self.configure_inspection(inspect_model, tensor_map)

    def build(self, input_shape):
        if not self.normalizer.built:
            self.normalizer.build(input_shape[0])
        super().build(input_shape)

    def can_apply(self):
        return self.tensor_map.axes() > 1

    def get_config(self):
        config = super().get_config()
        # pop out any Keras-internal stuff you don’t want to pass back
        config.pop("layers", None)
        config.pop("input_layers", None)
        config.pop("output_layers", None)
        # now re-inject exactly the args your __init__ needs:
        logging.info(f'Saving tensormap as: {str(self.tensor_map)}')
        config.update({
            "tensor_map":     _serialize_tensor_map_for_diffusion(self.tensor_map),
            "batch_size":     self.batch_size,
            "widths":         self.widths,
            "block_depth":    self.block_depth,
            "kernel_size":    self.kernel_size,
            "diffusion_loss": self.diffusion_loss,
            "sigmoid_beta":   self.sigmoid_beta,
            "inspect_model":  self.inspect_model,
            "attention_resolutions": self.attention_resolutions,
            "attention_heads": self.attention_heads,
            "prediction_type": self.prediction_type,
            "sampler": self.sampler,
            "diffusion_min_signal_rate": self.diffusion_min_signal_rate,
            "diffusion_max_signal_rate": self.diffusion_max_signal_rate,
            # name/trainable/dtype are already in super().get_config()
        })
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        config.setdefault('adaptive_group_norm', False)
        # Older checkpoints used fixed endpoints and did not store them.
        config.setdefault('diffusion_min_signal_rate', 0.02)
        config.setdefault('diffusion_max_signal_rate', 0.98)
        config['tensor_map'] = _deserialize_tensor_map_for_diffusion(config['tensor_map'])
        # Older checkpoints stored requested sizes even when the U-Net never reached them.
        if config.get('attention_resolutions') is not None:
            available = _available_attention_resolutions(config['tensor_map'].shape, config['widths'])
            config['attention_resolutions'] = [size for size in config['attention_resolutions'] if size in available]
        return cls(**config)

    def get_compile_config(self):
        return super().get_compile_config()

    def compile_from_config(self, config):
        if not config:
            return
        compile_config = keras.saving.deserialize_keras_object(config)
        self.compile(**compile_config)
        if hasattr(self.optimizer, "build") and not self.optimizer.built:
            self.optimizer.build(self.network.trainable_weights)

    def denormalize(self, images):
        with tf.init_scope():
            mean = self.normalizer.mean
            var = self.normalizer.variance
        std = tf.sqrt(var)
        return images * std + mean
        # images = self.normalizer.mean + images * self.normalizer.variance ** 0.5
        # # print(f'images max min {images}')
        # return images  # tf.clip_by_value(images, 0.0, 1.0)

    def diffusion_schedule(self, diffusion_times):
        # diffusion times -> angles
        start_angle = tf.acos(self.diffusion_max_signal_rate)
        end_angle = tf.acos(self.diffusion_min_signal_rate)

        diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)

        # angles -> signal and noise rates
        signal_rates = tf.cos(diffusion_angles)
        noise_rates = tf.sin(diffusion_angles)
        # note that their squared sum is always: sin^2(x) + cos^2(x) = 1

        return noise_rates, signal_rates

    def denoise(self, noisy_images, noise_rates, signal_rates, training):
        """Denoise images using the network prediction.

        Supports both epsilon (noise) prediction and v-prediction parameterizations.
        V-prediction often produces better results for high-resolution images.
        """
        # the exponential moving average weights are used at evaluation
        if training:
            network = self.network
        else:
            network = self.ema_network

        # Network predicts either noise (eps) or velocity (v)
        pred = network([noisy_images, noise_rates ** 2], training=training)

        if self.prediction_type == 'v':
            # V-prediction: network predicts v = signal_rate * noise - noise_rate * image
            # Recover noise and image from v-prediction
            pred_images = signal_rates * noisy_images - noise_rates * pred
            pred_noises = noise_rates * noisy_images + signal_rates * pred
        else:
            # Epsilon prediction (default): network predicts noise directly
            pred_noises = pred
            pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates

        return pred_noises, pred_images

    def reverse_diffusion_ddpm(self, initial_noise, diffusion_steps):
        """Original DDPM sampling (stochastic)."""
        num_images = initial_noise.shape[0]
        step_size = 1.0 / diffusion_steps

        next_noisy_images = initial_noise
        for step in range(diffusion_steps):
            noisy_images = next_noisy_images

            diffusion_times = tf.ones([num_images] + [1] * self.tensor_map.axes()) - step * step_size
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
            pred_noises, pred_images = self.denoise(
                noisy_images, noise_rates, signal_rates, training=False,
            )

            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(
                next_diffusion_times,
            )
            next_noisy_images = (
                    next_signal_rates * pred_images + next_noise_rates * pred_noises
            )

        return pred_images

    def reverse_diffusion_ddim(self, initial_noise, diffusion_steps, eta=0.0):
        """DDIM sampling (deterministic when eta=0, better quality for fewer steps).

        DDIM produces higher quality samples especially with fewer diffusion steps.
        Set eta=0 for fully deterministic sampling, eta=1 for DDPM-like stochasticity.

        Reference: "Denoising Diffusion Implicit Models" (Song et al., 2020)
        """
        num_images = initial_noise.shape[0]
        step_size = 1.0 / diffusion_steps

        next_noisy_images = initial_noise
        pred_images = None

        for step in range(diffusion_steps):
            noisy_images = next_noisy_images

            # Current timestep
            diffusion_times = tf.ones([num_images] + [1] * self.tensor_map.axes()) - step * step_size
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)

            # Get model prediction
            pred_noises, pred_images = self.denoise(
                noisy_images, noise_rates, signal_rates, training=False,
            )

            # Next timestep
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(
                next_diffusion_times,
            )

            # DDIM update rule
            # x_{t-1} = sqrt(alpha_{t-1}) * x0_pred + sqrt(1 - alpha_{t-1} - sigma^2) * eps_pred + sigma * noise
            # where sigma = eta * sqrt((1 - alpha_{t-1}) / (1 - alpha_t)) * sqrt(1 - alpha_t / alpha_{t-1})

            if eta > 0 and step < diffusion_steps - 1:
                # Compute sigma for stochastic sampling
                sigma = eta * tf.sqrt(
                    (next_noise_rates ** 2 / (noise_rates ** 2 + 1e-8)) *
                    (1.0 - (signal_rates ** 2) / (next_signal_rates ** 2 + 1e-8))
                )
                # Direction pointing to x_t
                dir_xt = tf.sqrt(tf.maximum(next_noise_rates ** 2 - sigma ** 2, 0.0)) * pred_noises
                # Add noise
                noise = tf.random.normal(shape=tf.shape(noisy_images))
                next_noisy_images = next_signal_rates * pred_images + dir_xt + sigma * noise
            else:
                # Deterministic DDIM (eta=0)
                next_noisy_images = next_signal_rates * pred_images + next_noise_rates * pred_noises

        return pred_images

    def reverse_diffusion(self, initial_noise, diffusion_steps):
        """Main reverse diffusion method - dispatches to selected sampler."""
        if self.sampler == 'ddim':
            return self.reverse_diffusion_ddim(initial_noise, diffusion_steps, eta=0.0)
        else:
            return self.reverse_diffusion_ddpm(initial_noise, diffusion_steps)

    def generate(self, num_images, diffusion_steps, reseed=None, eta=0.0):
        """Generate synthetic images/waveforms from noise.

        Args:
            num_images: Number of samples to generate
            diffusion_steps: Number of denoising steps. For high quality:
                            - 256x256 color images: use 100-200 steps
                            - Smaller grayscale: 50-100 steps may suffice
            reseed: Optional random seed for reproducibility
            eta: DDIM stochasticity parameter (only used when sampler='ddim'):
                 - eta=0: Fully deterministic (recommended for quality)
                 - eta=1: Same stochasticity as DDPM
                 - 0 < eta < 1: Interpolation between the two

        Returns:
            Generated and denormalized images/waveforms
        """
        if reseed is not None:
            tf.random.set_seed(reseed)
        initial_noise = tf.random.normal(shape=(num_images,) + self.tensor_map.shape)

        if self.sampler == 'ddim':
            generated_images = self.reverse_diffusion_ddim(initial_noise, diffusion_steps, eta=eta)
        else:
            generated_images = self.reverse_diffusion_ddpm(initial_noise, diffusion_steps)

        generated_images = self.denormalize(generated_images)
        return generated_images

    def _sigmoid_weights(self, noise_rates, signal_rates):
        log_snr = tf.math.log(tf.square(signal_rates) / tf.square(noise_rates))
        return tf.math.sigmoid(self.sigmoid_beta - log_snr)

    def _prediction_loss(self, target, prediction, noise_rates, signal_rates):
        if self.diffusion_loss != 'sigmoid' and self.diffusion_loss not in PER_IMAGE_SIGMOID_LOSSES:
            return self.loss(target, prediction)

        weights = self._sigmoid_weights(noise_rates, signal_rates)
        if self.diffusion_loss == 'sigmoid':
            # Preserve the original batch-wide weighting for existing runs and ablations.
            return weights * self.loss(target, prediction)

        squared_error = tf.math.squared_difference(tf.cast(target, tf.float32), tf.cast(prediction, tf.float32))
        per_image_mse = tf.reduce_mean(squared_error, axis=tuple(range(1, self.tensor_map.axes() + 1)))
        weights = tf.reshape(weights, [-1])
        if self.diffusion_loss == 'sigmoid_per_image_matched':
            # Given one image's timestep, the baseline's sum of weights is its
            # own weight plus the expected weights of the other batch members.
            other_examples = tf.cast(tf.shape(per_image_mse)[0] - 1, weights.dtype)
            weights = weights + other_examples * self.mean_sigmoid_weight
        elif self.diffusion_loss == 'sigmoid_per_image_intermediate':
            # Retain a contribution from clean examples while keeping mean weight one.
            weights = 0.5 + weights
            weights = weights / tf.stop_gradient(tf.reduce_mean(weights))
        return tf.reduce_mean(weights * per_image_mse)

    def train_step(self, images_original):
        # normalize images to have standard deviation of 1, like the noises
        images = images_original[0][self.tensor_map.input_name()]
        images = self.normalizer(images, training=True)
        noises = tf.random.normal(shape=(self.batch_size,) + self.tensor_map.shape)

        # sample uniform random diffusion times
        diffusion_times = tf.random.uniform(
            shape=[self.batch_size] + [1] * self.tensor_map.axes(), minval=0.0, maxval=1.0,
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        print(f'noises.shape {noises.shape} images.shape {images.shape}')
        noisy_images = signal_rates * images + noise_rates * noises

        with tf.GradientTape() as tape:
            pred = self.network([noisy_images, noise_rates ** 2], training=True)

            if self.prediction_type == 'v':
                # V-prediction: target is v = signal_rate * noise - noise_rate * image
                # This parameterization has better gradient flow at high noise levels
                target = signal_rates * noises - noise_rates * images
                # Recover pred_noises and pred_images for metrics
                pred_images = signal_rates * noisy_images - noise_rates * pred
                pred_noises = noise_rates * noisy_images + signal_rates * pred
            else:
                # Epsilon prediction: target is the noise
                target = noises
                pred_noises = pred
                pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates

            noise_loss = self._prediction_loss(target, pred, noise_rates, signal_rates)
            image_loss = self.loss(images, pred_images)  # only used as metric

        gradients = tape.gradient(noise_loss, self.network.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.network.trainable_weights))

        self.noise_loss_tracker.update_state(noise_loss)
        self.image_loss_tracker.update_state(image_loss)
        self.mse_metric.update_state(noises, pred_noises)
        self.mae_metric.update_state(noises, pred_noises)

        # track the exponential moving averages of weights
        for weight, ema_weight in zip(self.network.weights, self.ema_network.weights):
            ema_weight.assign(ema * ema_weight + (1 - ema) * weight)

        return {m.name: m.result() for m in self._training_metrics}

    def test_step(self, images_original):
        # normalize images to have standard deviation of 1, like the noises
        real_images = images_original[0][self.tensor_map.input_name()]
        images = self.normalizer(real_images, training=False)
        noises = tf.random.normal(shape=(self.batch_size,) + self.tensor_map.shape)

        # sample uniform random diffusion times
        diffusion_times = tf.random.uniform(
            shape=[self.batch_size] + [1] * self.tensor_map.axes(), minval=0.0, maxval=1.0,
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        noisy_images = signal_rates * images + noise_rates * noises

        # Get network prediction
        pred = self.ema_network([noisy_images, noise_rates ** 2], training=False)

        if self.prediction_type == 'v':
            # V-prediction: compute loss against velocity target
            target = signal_rates * noises - noise_rates * images
            # Recover pred_noises and pred_images for metrics
            pred_images = signal_rates * noisy_images - noise_rates * pred
            pred_noises = noise_rates * noisy_images + signal_rates * pred
        else:
            # Epsilon prediction
            target = noises
            pred_noises = pred
            pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates

        noise_loss = self._prediction_loss(target, pred, noise_rates, signal_rates)
        image_loss = self.loss(images, pred_images)

        self.image_loss_tracker.update_state(image_loss)
        self.noise_loss_tracker.update_state(noise_loss)
        self.mse_metric.update_state(noises, pred_noises)
        self.mae_metric.update_state(noises, pred_noises)

        if self._image_metrics is not None:
            generated_images = self.generate(num_images=self.batch_size, diffusion_steps=50)
            self._image_metrics.update_state(real_images, generated_images)

        return self._test_metrics_result()

    def call(self, inputs, training=False):
        """
        A minimal forward pass so that:
          1. Keras knows how to build() the model
          2. You can use model((noisy_images, noise_rates)) for inference
        """
        noisy_images, noise_rates = inputs
        # re-compute signal_rates
        signal_rates = tf.sqrt(1.0 - tf.square(noise_rates))
        # this returns (pred_noises, pred_images)
        return self.denoise(noisy_images, noise_rates, signal_rates, training=training)

    def plot_images(self, epoch=None, logs=None, num_rows=1, num_cols=4, reseed=None, prefix='./figures/'):
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            num_images=num_rows * num_cols,
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if len(generated_images[index].shape) == 3 and generated_images[index].shape[-1] in [3,4]:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                elif len(generated_images[index].shape) == 3 and generated_images[index].shape[-1] > 1:
                    plt.imshow(generated_images[index, ..., 0], cmap='gray')  # just plot first frame
                else:
                    plt.imshow(generated_images[index], cmap='gray')
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'diffusion_image_generations_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()

    def plot_ecgs(self, epoch=None, logs=None, num_rows=1, num_cols=4, reseed=None, prefix='./figures/'):
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                for lead in range(generated_images.shape[-1]):
                    plt.plot(generated_images[index, :, lead], label=lead)
                plt.axis("off")

        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'diffusion_ecg_generations_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()

    def plot_reconstructions(
        self, images_original, diffusion_amount=0, epoch=None, logs=None, num_rows=2, num_cols=2, prefix='./figures/',
    ):

        images = images_original[0][self.tensor_map.input_name()][:num_rows * num_cols]
        normalized_images = self.normalizer(images, training=False)
        noises = tf.random.normal(shape=(num_rows*num_cols,) + self.tensor_map.shape)

        diffusion_times = diffusion_amount * tf.ones(shape=[num_rows*num_cols] + [1] * self.tensor_map.axes())
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        noisy_images = signal_rates * normalized_images + noise_rates * noises

        # use the network to separate noisy images to their components
        _, generated_images = self.denoise(
            noisy_images, noise_rates, signal_rates, training=False,
        )
        generated_images = self.denormalize(generated_images)
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if generated_images.shape[-1] == 1:
                    plt.imshow(generated_images[index], cmap='gray')
                else:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'diffusion_reconstructions_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if images.shape[-1] == 1:
                    plt.imshow(images[index], cmap='gray')
                else:
                    img = np.asarray(images[index])
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'input_images_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()
        return generated_images

    def in_paint(self, images_original, masks, diffusion_steps=64, num_rows=3, num_cols=6):
        images = images_original[0][self.tensor_map.input_name()]
        noises = tf.random.normal(shape=(self.batch_size,) + self.tensor_map.shape)
        # reverse diffusion = sampling
        num_images = images.shape[0]
        step_size = 1.0 / max(0.0001, diffusion_steps)

        # important line:
        # at the first sampling step, the "noisy image" is pure noise
        # but its signal rate is assumed to be nonzero (diffusion_min_signal_rate)
        next_noisy_images = images * masks + noises * (1 - masks)
        for step in range(diffusion_steps):
            noisy_images = next_noisy_images

            # separate the current noisy image to its components
            diffusion_times = tf.ones([num_images] + [1] * self.tensor_map.axes()) - step * step_size
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
            pred_noises, generated_images = self.denoise(
                noisy_images, noise_rates, signal_rates, training=False,
            )

            # apply the mask
            generated_images = generated_images * (1 - masks) + images * masks

            # remix the predicted components using the next signal and noise rates
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(
                next_diffusion_times,
            )
            next_noisy_images = (
                    next_signal_rates * generated_images + next_noise_rates * pred_noises
            )
            # this new noisy image will be used in the next step

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                plt.imshow(generated_images[index], cmap='gray')
                plt.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close()

def _serialize_tensor_map_for_diffusion(tensor_map):
    """Serialize the TensorMap metadata needed to rebuild diffusion model inputs."""
    return {
        'name': tensor_map.name,
        'interpretation': tensor_map.interpretation.name,
        'shape': list(tensor_map.shape),
        'channel_map': tensor_map.channel_map,
    }


def _deserialize_tensor_map_for_diffusion(config):
    return TensorMap(
        name=config['name'],
        interpretation=Interpretation[config['interpretation']],
        shape=tuple(config['shape']),
        channel_map=config.get('channel_map'),
    )


@register_keras_serializable()
class DiffusionController(_DiffusionWithImageMetrics):
    def __init__(
            self, tensor_map, output_maps, batch_size, widths, block_depth, conv_x, control_size,
            attention_start, attention_heads, attention_modulo, diffusion_loss, sigmoid_beta, condition_strategy,
            inspect_model, supervisor=None, supervision_scalar=0.01, encoder_file=None,
            control_embed_model=None, autoencoder_control=None,
            diffusion_min_signal_rate=DEFAULT_DIFFUSION_MIN_SIGNAL_RATE,
            diffusion_max_signal_rate=DEFAULT_DIFFUSION_MAX_SIGNAL_RATE, **kwargs,
    ):
        super().__init__(**kwargs)

        if diffusion_loss in PER_IMAGE_SIGMOID_LOSSES:
            raise ValueError(f'{diffusion_loss} is supported only by unconditional diffusion.')

        self.input_map = tensor_map
        self.batch_size = batch_size
        self.output_maps = output_maps
        self.widths = widths
        self.block_depth = block_depth
        self.conv_x = conv_x
        self.control_size = control_size
        self.attention_start = attention_start
        self.attention_heads = attention_heads
        self.attention_modulo = attention_modulo
        self.diffusion_loss = diffusion_loss
        self.condition_strategy = condition_strategy
        _validate_diffusion_signal_rates(diffusion_min_signal_rate, diffusion_max_signal_rate)
        self.diffusion_min_signal_rate = float(diffusion_min_signal_rate)
        self.diffusion_max_signal_rate = float(diffusion_max_signal_rate)
        if control_embed_model is not None:
            self.autoencoder_control = bool(autoencoder_control)
            self.control_embed_model = control_embed_model
        elif encoder_file:
            self.autoencoder_control = True
            self.control_embed_model = load_model(encoder_file, compile=False)
            logging.info(f'loaded encoder for DiffAE at: {encoder_file}')
        else:
            self.autoencoder_control = False
            self.control_embed_model = get_control_embed_model(self.output_maps, control_size)
        self.normalizer = layers.Normalization()
        self.normalizer.build((None,) + tuple(self.input_map.shape))
        self.network = get_control_network(
            self.input_map.shape, widths, block_depth, conv_x, control_size,
            attention_start, attention_heads, attention_modulo, condition_strategy,
            adaptive_group_norm=self.adaptive_group_norm,
        )
        self.ema_network = keras.models.clone_model(self.network)
        self.use_sigmoid_loss = diffusion_loss == 'sigmoid'
        self.beta = sigmoid_beta
        self.supervisor = supervisor
        self.supervision_scalar = supervision_scalar

        self.noise_loss_tracker = keras.metrics.Mean(name="n_loss")
        self.image_loss_tracker = keras.metrics.Mean(name="i_loss")
        self.mse_metric = tf.keras.metrics.MeanSquaredError(name="mse")
        self.mae_metric = tf.keras.metrics.MeanAbsoluteError(name="mae")
        if self.supervisor is not None:
            self.supervised_loss_tracker = keras.metrics.Mean(name="supervised_loss")
        self.configure_inspection(inspect_model, tensor_map)

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'tensor_map': _serialize_tensor_map_for_diffusion(self.input_map),
            'output_maps': [_serialize_tensor_map_for_diffusion(tm) for tm in self.output_maps],
            'batch_size': self.batch_size,
            'widths': self.widths,
            'block_depth': self.block_depth,
            'conv_x': self.conv_x,
            'control_size': self.control_size,
            'attention_start': self.attention_start,
            'attention_heads': self.attention_heads,
            'attention_modulo': self.attention_modulo,
            'diffusion_loss': self.diffusion_loss,
            'diffusion_min_signal_rate': self.diffusion_min_signal_rate,
            'diffusion_max_signal_rate': self.diffusion_max_signal_rate,
            'sigmoid_beta': self.beta,
            'condition_strategy': self.condition_strategy,
            'inspect_model': self.inspect_model,
            'supervisor': keras.saving.serialize_keras_object(self.supervisor) if self.supervisor is not None else None,
            'supervision_scalar': self.supervision_scalar,
            'control_embed_model': keras.saving.serialize_keras_object(self.control_embed_model),
            'encoder_file': None,
            'autoencoder_control': self.autoencoder_control,
        })
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        config.setdefault('adaptive_group_norm', False)
        config.setdefault('diffusion_min_signal_rate', 0.02)
        config.setdefault('diffusion_max_signal_rate', 0.98)
        config['tensor_map'] = _deserialize_tensor_map_for_diffusion(config['tensor_map'])
        config['output_maps'] = [_deserialize_tensor_map_for_diffusion(tm) for tm in config['output_maps']]
        supervisor_config = config.pop('supervisor', None)
        config['supervisor'] = (
            keras.saving.deserialize_keras_object(supervisor_config) if supervisor_config is not None else None
        )
        config['control_embed_model'] = keras.saving.deserialize_keras_object(config['control_embed_model'])
        config['encoder_file'] = None
        return cls(**config)

    def get_compile_config(self):
        return super().get_compile_config()

    def compile_from_config(self, config):
        if not config:
            return
        compile_config = keras.saving.deserialize_keras_object(config)
        self.compile(**compile_config)
        if hasattr(self.optimizer, "build") and not self.optimizer.built:
            optimized_variables = list(self.network.trainable_weights)
            if self.supervisor is not None:
                optimized_variables = list(self.supervisor.trainable_weights) + optimized_variables
            self.optimizer.build(optimized_variables)

    def embed_control(self, control_values):
        """Call the control embedder using its expected single- or multi-input structure."""
        if self.autoencoder_control:
            return self.control_embed_model(control_values)
        if isinstance(control_values, dict):
            control_values = [control_values[tm.output_name()] for tm in self.output_maps]
        if len(self.output_maps) == 1 and isinstance(control_values, (tuple, list)):
            control_values = control_values[0]
        return self.control_embed_model(control_values)

    @property
    def _training_metrics(self):
        metrics = super()._training_metrics
        if self.supervisor is not None:
            metrics.append(self.supervised_loss_tracker)
        return metrics

    def denormalize(self, images):
        with tf.init_scope():
            mean = self.normalizer.mean
            var = self.normalizer.variance
        std = tf.sqrt(var)
        return images * std + mean

    def diffusion_schedule(self, diffusion_times):
        # diffusion times -> angles
        start_angle = tf.acos(self.diffusion_max_signal_rate)
        end_angle = tf.acos(self.diffusion_min_signal_rate)

        diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)

        # angles -> signal and noise rates
        signal_rates = tf.cos(diffusion_angles)
        noise_rates = tf.sin(diffusion_angles)
        # note that their squared sum is always: sin^2(x) + cos^2(x) = 1

        return noise_rates, signal_rates

    def denoise(self, control_embed, noisy_images, noise_rates, signal_rates, training):
        # the exponential moving average weights are used at evaluation
        if training:
            network = self.network
        else:
            network = self.ema_network

        # predict noise component and calculate the image component using it
        pred_noises = network([noisy_images, noise_rates ** 2, control_embed], training=training)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates

        return pred_noises, pred_images

    def reverse_diffusion(self, control_embed, initial_noise, diffusion_steps):
        # reverse diffusion = sampling
        num_images = initial_noise.shape[0]
        step_size = 1.0 / diffusion_steps

        # important line:
        # at the first sampling step, the "noisy image" is pure noise
        # but its signal rate is assumed to be nonzero (diffusion_min_signal_rate)
        next_noisy_images = initial_noise
        pred_images = None
        for step in range(diffusion_steps):
            noisy_images = next_noisy_images

            # separate the current noisy image to its components
            diffusion_times = tf.ones([num_images] + [1] * self.input_map.axes()) - step * step_size
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
            pred_noises, pred_images = self.denoise(
                control_embed, noisy_images, noise_rates, signal_rates, training=False,
            )
            # network used in eval mode

            # remix the predicted components using the next signal and noise rates
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(
                next_diffusion_times,
            )
            next_noisy_images = (
                    next_signal_rates * pred_images + next_noise_rates * pred_noises
            )
            # this new noisy image will be used in the next step
        return pred_images

    def generate(self, control_embed, num_images, diffusion_steps, reseed=None, renoise=None):
        # noise -> images -> denormalized images

        if reseed is not None:
            tf.random.set_seed(reseed)

        initial_noise = tf.random.normal(shape=(num_images,) + self.input_map.shape)

        generated_images = self.reverse_diffusion(control_embed, initial_noise, diffusion_steps)
        generated_images = self.denormalize(generated_images)
        return generated_images

    def generate_from_noise(self, control_embed, num_images, diffusion_steps, initial_noise):
        generated_images = self.reverse_diffusion(control_embed, initial_noise, diffusion_steps)
        generated_images = self.denormalize(generated_images)
        return generated_images

    def train_step(self, batch):
        # normalize images to have standard deviation of 1, like the noises
        images = batch[0][self.input_map.input_name()]
        # self.normalizer.adapt(images)
        images = self.normalizer(images, training=True)

        control_embed = self.embed_control(batch[0] if self.autoencoder_control else batch[1])

        noises = tf.random.normal(shape=(self.batch_size,) + self.input_map.shape)

        # sample uniform random diffusion times
        diffusion_times = tf.random.uniform(
            shape=[self.batch_size] + [1] * self.input_map.axes(), minval=0.0, maxval=1.0,
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        print(f'noises.shape {noises.shape} images.shape {images.shape}')
        noisy_images = signal_rates * images + noise_rates * noises

        with tf.GradientTape(persistent=True) if self.supervisor else tf.GradientTape() as tape:
            # train the network to separate noisy images to their components
            pred_noises, pred_images = self.denoise(
                control_embed, noisy_images, noise_rates, signal_rates, training=True,
            )

            noise_loss = self.loss(noises, pred_noises)  # used for training
            image_loss = self.loss(images, pred_images)  # only used as metric
            if self.use_sigmoid_loss:
                signal_rates_squared = tf.square(signal_rates)
                noise_rates_squared = tf.square(noise_rates)

                # Compute log-SNR (lambda_t)
                lambda_t = tf.math.log(signal_rates_squared / noise_rates_squared)
                weight = tf.math.sigmoid(self.beta - lambda_t)
                noise_loss = weight * noise_loss
            if self.supervisor is not None:
                if self.output_maps[0].is_categorical():
                    loss_fn = tf.keras.losses.CategoricalCrossentropy()
                else:
                    loss_fn = tf.keras.losses.MeanSquaredError()
                supervised_preds = self.supervisor(pred_images, training=True)
                supervised_loss = loss_fn(batch[1][self.output_maps[0].output_name()], supervised_preds)
                self.supervised_loss_tracker.update_state(supervised_loss)
                # Combine losses: add noise_loss and supervised_loss
                noise_loss += self.supervision_scalar * supervised_loss

                # Gradients for self.supervised_model
                supervised_gradients = tape.gradient(supervised_loss, self.supervisor.trainable_weights)
                self.optimizer.apply_gradients(zip(supervised_gradients, self.supervisor.trainable_weights))

        gradients = tape.gradient(noise_loss, self.network.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.network.trainable_weights))

        self.noise_loss_tracker.update_state(noise_loss)
        self.image_loss_tracker.update_state(image_loss)
        self.mse_metric.update_state(noises, pred_noises)
        self.mae_metric.update_state(noises, pred_noises)

        # track the exponential moving averages of weights
        for weight, ema_weight in zip(self.network.weights, self.ema_network.weights):
            ema_weight.assign(ema * ema_weight + (1 - ema) * weight)

        return {m.name: m.result() for m in self._training_metrics}

    def test_step(self, batch):
        # normalize images to have standard deviation of 1, like the noises
        real_images = batch[0][self.input_map.input_name()]
        images = self.normalizer(real_images, training=False)

        control_embed = self.embed_control(batch[0] if self.autoencoder_control else batch[1])

        noises = tf.random.normal(shape=(self.batch_size,) + self.input_map.shape)

        # sample uniform random diffusion times
        diffusion_times = tf.random.uniform(
            shape=[self.batch_size] + [1] * self.input_map.axes(), minval=0.0, maxval=1.0,
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        noisy_images = signal_rates * images + noise_rates * noises

        # use the network to separate noisy images to their components
        pred_noises, pred_images = self.denoise(
            control_embed, noisy_images, noise_rates, signal_rates, training=False,
        )

        noise_loss = self.loss(noises, pred_noises)
        image_loss = self.loss(images, pred_images)
        if self.use_sigmoid_loss:
            signal_rates_squared = tf.square(signal_rates)
            noise_rates_squared = tf.square(noise_rates)

            # Compute log-SNR (lambda_t)
            lambda_t = tf.math.log(signal_rates_squared / noise_rates_squared)
            weight = tf.math.sigmoid(self.beta - lambda_t)
            noise_loss = weight * noise_loss
        if self.supervisor is not None:
            if self.output_maps[0].is_categorical():
                loss_fn = tf.keras.losses.CategoricalCrossentropy()
            else:
                loss_fn = tf.keras.losses.MeanSquaredError()
            supervised_preds = self.supervisor(pred_images, training=True)
            supervised_loss = loss_fn(batch[1][self.output_maps[0].output_name()], supervised_preds)
            self.supervised_loss_tracker.update_state(supervised_loss)
            # Combine losses: add noise_loss and supervised_loss
            noise_loss += self.supervision_scalar * supervised_loss

        self.image_loss_tracker.update_state(image_loss)
        self.noise_loss_tracker.update_state(noise_loss)
        self.mse_metric.update_state(noises, pred_noises)
        self.mae_metric.update_state(noises, pred_noises)

        if self._image_metrics is not None:
            generated_images = self.generate(control_embed, num_images=self.batch_size, diffusion_steps=20)
            self._image_metrics.update_state(real_images, generated_images)

        return self._test_metrics_result()

    def call(self, batch, training=False):
        """
        A minimal forward pass so that:
          1. Keras knows how to build() the model
          2. You can use model((noisy_images, noise_rates)) for inference
        """
        noisy_images, noise_rates = batch[0]
        control_embed = self.embed_control(noisy_images if self.autoencoder_control else batch[1])
        # re-compute signal_rates
        signal_rates = tf.sqrt(1.0 - tf.square(noise_rates))
        # this returns (pred_noises, pred_images)
        return self.denoise(control_embed, noisy_images, noise_rates, signal_rates, training=training)

    def plot_images(self, epoch=None, logs=None, num_rows=1, num_cols=4, reseed=None, prefix='./figures/'):
        control_batch = {}
        for cm in self.output_maps:
            control_batch[cm.output_name()] = np.zeros((max(self.batch_size, num_rows * num_cols),) + cm.shape)
            if 'Sex' in cm.name:
                control_batch[cm.output_name()][:, 0] = 1  # all female

        print(f'\nControl batch keys: {list(control_batch.keys())}')
        control_embed = self.embed_control(control_batch)
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            control_embed,
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
        )
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if generated_images.shape[-1] == 1:
                    plt.imshow(generated_images[index], cmap='gray')
                else:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'diffusion_image_generations_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()

    def plot_reconstructions(
            self, batch, diffusion_amount=0,
            epoch=None, logs=None, num_rows=4, num_cols=4, prefix='./figures/',
    ):
        images = batch[0][self.input_map.input_name()]
        images = self.normalizer(images, training=False)
        noises = tf.random.normal(shape=(self.batch_size,) + self.input_map.shape)
        diffusion_times = diffusion_amount * tf.ones(shape=[self.batch_size] + [1] * self.input_map.axes())
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        noisy_images = signal_rates * images + noise_rates * noises

        control_embed = self.embed_control(batch[0] if self.autoencoder_control else batch[1])

        # use the network to separate noisy images to their components
        pred_noises, generated_images = self.denoise(
            control_embed, noisy_images, noise_rates, signal_rates, training=False,
        )
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if generated_images.shape[-1] == 1:
                    plt.imshow(generated_images[index], cmap='gray')
                else:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'diffusion_image_reconstructions_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if images.shape[-1] == 1:
                    plt.imshow(images[index], cmap='gray')
                else:
                    img = images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'input_images_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()
        return generated_images

    def control_plot_images(
            self, control_batch, epoch=None, logs=None, num_rows=2, num_cols=8, reseed=None,
            renoise=None,
    ):
        control_embed = self.embed_control(control_batch)
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            control_embed,
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
            renoise=renoise,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if generated_images.shape[-1] == 1:
                    plt.imshow(generated_images[index], cmap='gray')
                else:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close()

        return generated_images

    def control_plot_images_embed(
            self, control_embed, epoch=None, logs=None, num_rows=2, num_cols=8, reseed=None,
            renoise=None,
    ):
        generated_images = self.generate(
            control_embed,
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
            renoise=renoise,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if generated_images.shape[-1] == 1:
                    plt.imshow(generated_images[index], cmap='gray')
                else:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close()

        return generated_images

    def control_plot_images_noise(self, control_batch, initial_noise, epoch=None, logs=None, num_rows=2, num_cols=8):
        control_embed = self.embed_control(control_batch)
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate_from_noise(
            control_embed,
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            initial_noise=initial_noise,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                if generated_images.shape[-1] == 1:
                    plt.imshow(generated_images[index], cmap='gray')
                else:
                    img = generated_images[index].numpy()
                    img = (img - img.min()) / (1e-6 + img.max() - img.min())
                    plt.imshow(img)
                plt.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close()

        return generated_images

    def control_plot_ecgs(
            self, control_batch, epoch=None, logs=None, num_rows=2, num_cols=8, reseed=None,
            renoise=None,
    ):
        control_embed = self.embed_control(control_batch)
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            control_embed,
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
            renoise=renoise,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                for lead in range(generated_images.shape[-1]):
                    plt.plot(generated_images[index, :, lead], label=lead)
                plt.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close()

        return generated_images

    def plot_ecgs(self, epoch=None, logs=None, num_rows=1, num_cols=4, reseed=None, prefix='./figures/'):
        control_batch = {}
        for cm in self.output_maps:
            control_batch[cm.output_name()] = np.zeros((max(self.batch_size, num_rows * num_cols),) + cm.shape)
            if 'Sex' in cm.name:
                control_batch[cm.output_name()][:, 0] = 1  # all female

        print(f'\nControl batch keys: {list(control_batch.keys())}')
        control_embed = self.embed_control(control_batch)

        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            control_embed,
            num_images=max(self.batch_size, num_rows * num_cols),
            diffusion_steps=plot_diffusion_steps,
            reseed=reseed,
        )
        logging.info(f'Generated ECGs with shape:{generated_images.shape}')
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0), dpi=300)
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                for lead in range(generated_images.shape[-1]):
                    plt.plot(generated_images[index, :, lead], label=lead)
                plt.axis("off")
        plt.tight_layout()
        now_string = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        figure_path = os.path.join(prefix, f'diffusion_ecg_generations_{now_string}{IMAGE_EXT}')
        if not os.path.exists(os.path.dirname(figure_path)):
            os.makedirs(os.path.dirname(figure_path))
        plt.savefig(figure_path, bbox_inches="tight")
        plt.close()
