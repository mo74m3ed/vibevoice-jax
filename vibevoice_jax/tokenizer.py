"""JAX implementation of VibeVoice Acoustic Tokenizer using Flax NNX"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional
import jax
import jax.numpy as jnp
from flax import nnx


@dataclass
class VibeVoiceAcousticTokenizerConfig:
    """Configuration for VibeVoice Acoustic Tokenizer"""

    # Model dimensions
    channels: int = 1  # Input audio channels
    vae_dim: int = 64  # Latent dimension

    # Encoder parameters
    encoder_n_filters: int = 32
    encoder_ratios: list[int] = field(default_factory=lambda: [8, 5, 5, 4, 2, 2])
    encoder_depths: str | list[int] = "3-3-3-3-3-3-8"

    # Decoder parameters
    decoder_n_filters: int = 32
    decoder_ratios: list[int] = field(default_factory=lambda: [8, 5, 5, 4, 2, 2])
    decoder_depths: str | list[int] | None = (
        None  # If None, uses reversed encoder_depths
    )

    # Convolution parameters
    kernel_size: int = 7
    last_kernel_size: int = 7
    conv_norm: str = "none"  # 'none', 'weight_norm', 'spectral_norm'
    conv_bias: bool = True
    pad_mode: str = "constant"  # 'reflect', 'constant', 'replicate'
    causal: bool = True

    # Normalization parameters
    layernorm: str = "RMSNorm"  # 'LN' or 'RMSNorm'
    layernorm_eps: float = 1e-6
    layernorm_elementwise_affine: bool = True

    # Block parameters
    mixer_layer: str = "depthwise_conv"  # 'conv' or 'depthwise_conv'
    layer_scale_init_value: float = 1e-6
    drop_path_rate: float = 0.0
    disable_last_norm: bool = True

    # VAE parameters
    fix_std: float = 0.5
    std_dist_type: str = "gaussian"  # 'fix', 'gaussian', or 'none'

    # Weight initialization
    weight_init_value: float = 0.01

    # Decoder specific
    trim_right_ratio: float = 1.0

    # Compute dtype (for operations)
    compute_dtype: jnp.dtype = jnp.bfloat16
    # Parameter dtype (for weights/parameters)
    param_dtype: jnp.dtype = jnp.bfloat16


@dataclass
class VibeVoiceSemanticTokenizerConfig:
    """Configuration for VibeVoice Semantic Tokenizer (encoder only)"""

    # Model dimensions
    channels: int = 1  # Input audio channels
    vae_dim: int = 128  # Latent dimension

    # Encoder parameters
    encoder_n_filters: int = 32
    encoder_ratios: list[int] = field(default_factory=lambda: [8, 5, 5, 4, 2, 2])
    encoder_depths: str | list[int] = "3-3-3-3-3-3-8"

    # Convolution parameters
    kernel_size: int = 7
    last_kernel_size: int = 7
    conv_norm: str = "none"  # 'none', 'weight_norm', 'spectral_norm'
    conv_bias: bool = True
    pad_mode: str = "constant"  # 'reflect', 'constant', 'replicate'
    causal: bool = True

    # Normalization parameters
    layernorm: str = "RMSNorm"  # 'LN' or 'RMSNorm'
    layernorm_eps: float = 1e-6
    layernorm_elementwise_affine: bool = True

    # Block parameters
    mixer_layer: str = "depthwise_conv"  # 'conv' or 'depthwise_conv'
    layer_scale_init_value: float = 1e-6
    drop_path_rate: float = 0.0
    disable_last_norm: bool = True

    # VAE parameters
    fix_std: float = 0.0
    std_dist_type: str = "none"  # 'fix', 'gaussian', or 'none'

    # Weight initialization
    weight_init_value: float = 0.01

    # Compute dtype (for operations)
    compute_dtype: jnp.dtype = jnp.bfloat16
    # Parameter dtype (for weights/parameters)
    param_dtype: jnp.dtype = jnp.bfloat16


# Normalization layers
class ConvLayerNorm(nnx.Module):
    """Convolution-friendly LayerNorm that moves channels to last dimension"""

    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-6,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        rngs: nnx.Rngs = None,
    ):
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.norm = nnx.LayerNorm(
            normalized_shape,
            epsilon=eps,
            dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        # x: [batch, channels, time] -> [batch, time, channels]
        x = jnp.transpose(x, (0, 2, 1))
        x = self.norm(x)
        x = jnp.transpose(x, (0, 2, 1))  # Back to [batch, channels, time]
        return x


class ConvRMSNorm(nnx.RMSNorm):
    """RMSNorm for convolutional layers - wraps nnx.RMSNorm with transpose"""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        weight_shape: tuple = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        rngs: nnx.Rngs = None,
    ):
        # nnx.RMSNorm uses 'use_scale' instead of 'elementwise_affine'
        super().__init__(
            num_features=dim,
            epsilon=eps,
            use_scale=elementwise_affine,
            dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        # x: [batch, channels, time] -> [batch, time, channels]
        x = jnp.transpose(x, (0, 2, 1))
        # Apply RMSNorm
        output = super().__call__(x)
        # Back to [batch, channels, time]
        output = jnp.transpose(output, (0, 2, 1))
        return output


def pad1d(
    x: jnp.ndarray,
    paddings: tuple[int, int],
    mode: str = "constant",
    value: float = 0.0,
) -> jnp.ndarray:
    """Pad 1D input with handling for small inputs in reflect mode"""
    length = x.shape[-1]
    padding_left, padding_right = paddings
    assert padding_left >= 0 and padding_right >= 0, (padding_left, padding_right)

    if mode == "reflect":
        max_pad = max(padding_left, padding_right)
        extra_pad = 0
        if length <= max_pad:
            # Input is too small for reflect mode, first pad to make it large enough
            extra_pad = max_pad - length + 1
            x = jnp.pad(
                x, ((0, 0), (0, 0), (0, extra_pad)), mode="constant", constant_values=0
            )

        # Apply reflect padding
        padded = jnp.pad(
            x, ((0, 0), (0, 0), (padding_left, padding_right)), mode="reflect"
        )

        # Remove the extra padding we added
        end = padded.shape[-1] - extra_pad
        return padded[..., :end]
    elif mode == "constant":
        return jnp.pad(
            x,
            ((0, 0), (0, 0), (padding_left, padding_right)),
            mode="constant",
            constant_values=value,
        )
    else:
        return jnp.pad(x, ((0, 0), (0, 0), (padding_left, padding_right)), mode="edge")


def unpad1d(x: jnp.ndarray, paddings: tuple[int, int]) -> jnp.ndarray:
    """Remove padding from x"""
    padding_left, padding_right = paddings
    if padding_right == 0:
        return x[..., padding_left:]
    else:
        return x[..., padding_left:-padding_right]


def get_extra_padding_for_conv1d(
    x: jnp.ndarray, kernel_size: int, stride: int, padding_total: int = 0
) -> int:
    """Calculate extra padding needed for convolution"""
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - length


class SConv1d(nnx.Module):
    """Conv1d with built-in handling of asymmetric or causal padding"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = False,
        pad_mode: str = "reflect",
        compute_dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs = None,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.causal = causal
        self.pad_mode = pad_mode
        self.compute_dtype = compute_dtype

        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size,),
            strides=(stride,),
            padding="VALID",
            feature_group_count=groups,
            use_bias=bias,
            kernel_dilation=(dilation,),
            dtype=compute_dtype,
            param_dtype=param_dtype,
            preferred_element_type=compute_dtype,  # Force computation in compute_dtype
            rngs=rngs,
        )

    def __call__(self, x, use_cache: bool = False):
        """
        Forward pass
        Args:
            x: Input tensor [batch, channels, time]
            use_cache: Whether to use streaming mode (not implemented in this version)
        """
        B, C, T = x.shape

        x = x.astype(self.compute_dtype)

        # Calculate padding
        padding_total = (self.kernel_size - 1) * self.dilation - (self.stride - 1)
        extra_padding = get_extra_padding_for_conv1d(
            x, self.kernel_size, self.stride, padding_total
        )

        # Apply padding
        if self.causal:
            if self.pad_mode == "constant":
                x = pad1d(
                    x, (padding_total, extra_padding), mode=self.pad_mode, value=0.0
                )
            else:
                x = pad1d(x, (padding_total, extra_padding), mode=self.pad_mode)
        else:
            padding_right = padding_total // 2
            padding_left = padding_total - padding_right
            if self.pad_mode == "constant":
                x = pad1d(
                    x,
                    (padding_left, padding_right + extra_padding),
                    mode=self.pad_mode,
                    value=0.0,
                )
            else:
                x = pad1d(
                    x, (padding_left, padding_right + extra_padding), mode=self.pad_mode
                )

        # Apply convolution
        # JAX Conv expects [batch, time, channels], so we need to transpose
        x = jnp.transpose(x, (0, 2, 1))  # [batch, time, channels]
        x = self.conv(x)
        x = jnp.transpose(x, (0, 2, 1))  # Back to [batch, channels, time]

        return x


class SConvTranspose1d(nnx.Module):
    """ConvTranspose1d with built-in handling of asymmetric or causal padding"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        causal: bool = False,
        trim_right_ratio: float = 1.0,
        bias: bool = True,
        compute_dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs = None,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.causal = causal
        self.trim_right_ratio = trim_right_ratio
        self.compute_dtype = compute_dtype

        self.conv_transpose = nnx.ConvTranspose(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size,),
            strides=(stride,),
            padding="VALID",
            use_bias=bias,
            dtype=compute_dtype,
            param_dtype=param_dtype,
            preferred_element_type=compute_dtype,  # Force computation in compute_dtype
            rngs=rngs,
        )

    def __call__(self, x, use_cache: bool = False):
        """Forward pass"""
        # Cast to compute dtype
        x = x.astype(self.compute_dtype)

        # Transpose convolution
        x = jnp.transpose(x, (0, 2, 1))  # [batch, time, channels]
        x = self.conv_transpose(x)
        x = jnp.transpose(x, (0, 2, 1))  # Back to [batch, channels, time]

        # Calculate and remove padding
        padding_total = self.kernel_size - self.stride
        if self.causal:
            padding_right = math.ceil(padding_total * self.trim_right_ratio)
            padding_left = padding_total - padding_right
        else:
            padding_right = padding_total // 2
            padding_left = padding_total - padding_right

        if padding_left + padding_right > 0:
            x = unpad1d(x, (padding_left, padding_right))

        return x


class FFN(nnx.Module):
    """Feed-forward network"""

    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        bias: bool = False,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        rngs: nnx.Rngs = None,
    ):
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim
        self.fc1 = nnx.Linear(
            embed_dim,
            ffn_dim,
            use_bias=bias,
            dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.fc2 = nnx.Linear(
            ffn_dim,
            embed_dim,
            use_bias=bias,
            dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        x = self.fc1(x)
        x = nnx.gelu(x)
        x = self.fc2(x)
        return x


class Convlayer(nnx.Module):
    """Convolution layer wrapper"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        pad_mode: str = "constant",
        causal: bool = True,
        compute_dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs = None,
    ):
        self.conv = SConv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            causal=causal,
            pad_mode=pad_mode,
            compute_dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        return self.conv(x)


class Block1D(nnx.Module):
    """1D Block with mixer and FFN"""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        drop_path: float = 0.0,
        mixer_layer: str = "conv",
        layer_scale_init_value: float = 1e-6,
        layernorm: str = "LN",
        eps: float = 1e-6,
        causal: bool = True,
        pad_mode: str = "reflect",
        bias: bool = True,
        groups: int = 1,
        ffn_expansion: int = 4,
        compute_dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs = None,
    ):
        self.dim = dim
        self.layer_scale_init_value = layer_scale_init_value

        # Norm
        if layernorm == "LN":
            self.norm = ConvLayerNorm(
                normalized_shape=dim,
                eps=eps,
                compute_dtype=compute_dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.ffn_norm = ConvLayerNorm(
                normalized_shape=dim,
                eps=eps,
                compute_dtype=compute_dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:  # RMSNorm
            self.norm = ConvRMSNorm(
                dim=dim,
                eps=eps,
                compute_dtype=compute_dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.ffn_norm = ConvRMSNorm(
                dim=dim,
                eps=eps,
                compute_dtype=compute_dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        # Determine groups for mixer
        if mixer_layer == "depthwise_conv":
            conv_groups = dim
        else:
            conv_groups = groups

        self.mixer = Convlayer(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            groups=conv_groups,
            pad_mode=pad_mode,
            causal=causal,
            bias=bias,
            compute_dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        if layer_scale_init_value > 0:
            self.gamma = nnx.Param(
                jnp.full((dim,), layer_scale_init_value, dtype=param_dtype)
            )
            self.ffn_gamma = nnx.Param(
                jnp.full((dim,), layer_scale_init_value, dtype=param_dtype)
            )
        else:
            self.gamma = None
            self.ffn_gamma = None

        self.ffn = FFN(
            embed_dim=dim,
            ffn_dim=ffn_expansion * dim,
            bias=bias,
            compute_dtype=compute_dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        # Mixer block
        residual = x
        x = self.norm(x)
        x = self.mixer(x)

        if self.gamma is not None:
            x = x * self.gamma[:, None]

        x = residual + x

        # FFN block
        residual = x
        x = self.ffn_norm(x)
        x = jnp.transpose(
            x, (0, 2, 1)
        )  # [batch, channels, time] -> [batch, time, channels]
        x = self.ffn(x)
        x = jnp.transpose(x, (0, 2, 1))  # Back to [batch, channels, time]

        if self.ffn_gamma is not None:
            x = x * self.ffn_gamma[:, None]
        x = residual + x
        return x


class TokenizerEncoder(nnx.Module):
    """Encoder for VibeVoice tokenizer"""

    def __init__(self, config: VibeVoiceAcousticTokenizerConfig, rngs: nnx.Rngs):
        self.config = config

        # Parse depths
        if isinstance(config.encoder_depths, str):
            self.depths = [int(d) for d in config.encoder_depths.split("-")]
        else:
            self.depths = config.encoder_depths

        self.channels = config.channels
        self.dimension = config.vae_dim
        self.n_filters = config.encoder_n_filters
        self.ratios = list(reversed(config.encoder_ratios))
        self.causal = config.causal

        # Downsample layers
        # downsample_layers[0] = stem (channels → n_filters)
        # downsample_layers[i+1] = downsample i (for i in range(len(ratios)))
        # NOTE: PyTorch creates len(ratios) downsamples after stem, but only len(depths) are used in forward
        self.downsamples = nnx.List([])

        # First element is stem
        stem = SConv1d(
            in_channels=self.channels,
            out_channels=self.n_filters,
            kernel_size=config.kernel_size,
            bias=config.conv_bias,
            causal=self.causal,
            pad_mode=config.pad_mode,
            compute_dtype=config.compute_dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.downsamples.append(stem)

        # Remaining elements are downsamples - create len(ratios)
        for i in range(len(self.ratios)):
            in_ch = int(self.n_filters * (2**i))
            out_ch = int(self.n_filters * (2 ** (i + 1)))

            downsample = SConv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=int(self.ratios[i] * 2),
                stride=int(self.ratios[i]),
                causal=self.causal,
                pad_mode=config.pad_mode,
                bias=config.conv_bias,
                compute_dtype=config.compute_dtype,
                param_dtype=config.param_dtype,
                rngs=rngs,
            )
            self.downsamples.append(downsample)

        # Stage blocks
        # stages[i] operates at dimension n_filters * 2^i (the dimension we're at after downsample_layers[i])
        self.stage_blocks = nnx.List([])

        for i in range(len(self.depths)):
            dim = int(self.n_filters * (2**i))

            blocks = nnx.List(
                [
                    Block1D(
                        dim=dim,
                        kernel_size=config.kernel_size,
                        mixer_layer=config.mixer_layer,
                        layernorm=config.layernorm,
                        eps=config.layernorm_eps,
                        causal=self.causal,
                        pad_mode=config.pad_mode,
                        bias=config.conv_bias,
                        layer_scale_init_value=config.layer_scale_init_value,
                        compute_dtype=config.compute_dtype,
                        param_dtype=config.param_dtype,
                        rngs=rngs,
                    )
                    for _ in range(self.depths[i])
                ]
            )

            self.stage_blocks.append(blocks)

        # Final conv at dimension n_filters * 2^(len(depths)-1)
        final_ch = int(self.n_filters * (2 ** (len(self.depths) - 1)))

        self.head = SConv1d(
            in_channels=final_ch,
            out_channels=self.dimension,
            kernel_size=config.last_kernel_size,
            causal=self.causal,
            pad_mode=config.pad_mode,
            bias=config.conv_bias,
            compute_dtype=config.compute_dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        # for i in range(len(depths)):
        #     x = downsample_layers[i](x)  # when i=0, this is stem
        #     x = stages[i](x)
        for i in range(len(self.depths)):
            # Apply downsample_layers[i] (stem when i=0, downsample otherwise)
            x = self.downsamples[i](x)

            # Apply stages[i]
            for block in self.stage_blocks[i]:
                x = block(x)

        x = self.head(x)
        return x


class TokenizerDecoder(nnx.Module):
    """Decoder for VibeVoice tokenizer"""

    def __init__(self, config: VibeVoiceAcousticTokenizerConfig, rngs: nnx.Rngs):
        self.config = config

        # Parse depths
        if isinstance(config.encoder_depths, str):
            encoder_depths = [int(d) for d in config.encoder_depths.split("-")]
        else:
            encoder_depths = config.encoder_depths

        if config.decoder_depths is not None:
            if isinstance(config.decoder_depths, str):
                self.depths = [int(d) for d in config.decoder_depths.split("-")]
            else:
                self.depths = config.decoder_depths
        else:
            self.depths = list(reversed(encoder_depths))

        self.dimension = config.vae_dim
        self.channels = config.channels
        self.n_filters = config.decoder_n_filters
        self.ratios = config.decoder_ratios
        self.causal = config.causal

        # Upsample layers
        # upsample_layers[0] = stem (dimension → n_filters * 2^(len(depths)-1))
        # upsample_layers[i+1] = upsample i (for i in range(len(ratios)))
        # NOTE: PyTorch creates len(ratios) upsamples after stem, but only len(depths) are used in forward
        self.upsamples = nnx.List([])

        # First element is stem
        stem = SConv1d(
            in_channels=self.dimension,
            out_channels=int(self.n_filters * 2 ** (len(self.depths) - 1)),
            kernel_size=config.kernel_size,
            bias=config.conv_bias,
            causal=self.causal,
            pad_mode=config.pad_mode,
            compute_dtype=config.compute_dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.upsamples.append(stem)

        # Remaining elements are upsamples - create len(ratios)
        for i in range(len(self.ratios)):
            in_ch = int(self.n_filters * (2 ** (len(self.depths) - 1 - i)))
            out_ch = int(self.n_filters * (2 ** (len(self.depths) - 1 - i - 1)))

            upsample = SConvTranspose1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=int(self.ratios[i] * 2),
                stride=int(self.ratios[i]),
                causal=self.causal,
                trim_right_ratio=config.trim_right_ratio,
                bias=config.conv_bias,
                compute_dtype=config.compute_dtype,
                param_dtype=config.param_dtype,
                rngs=rngs,
            )
            self.upsamples.append(upsample)

        # Stage blocks
        # stages[i] operates at dimension n_filters * 2^(len(depths)-1-i) (the dimension we're at after upsample_layers[i])
        self.stage_blocks = nnx.List([])

        for i in range(len(self.depths)):
            dim = int(self.n_filters * (2 ** (len(self.depths) - 1 - i)))

            blocks = nnx.List(
                [
                    Block1D(
                        dim=dim,
                        kernel_size=config.kernel_size,
                        mixer_layer=config.mixer_layer,
                        layernorm=config.layernorm,
                        eps=config.layernorm_eps,
                        causal=self.causal,
                        pad_mode=config.pad_mode,
                        bias=config.conv_bias,
                        layer_scale_init_value=config.layer_scale_init_value,
                        compute_dtype=config.compute_dtype,
                        param_dtype=config.param_dtype,
                        rngs=rngs,
                    )
                    for _ in range(self.depths[i])
                ]
            )

            self.stage_blocks.append(blocks)

        # Head
        self.head = SConv1d(
            in_channels=self.n_filters,
            out_channels=self.channels,
            kernel_size=config.last_kernel_size,
            causal=self.causal,
            pad_mode=config.pad_mode,
            bias=config.conv_bias,
            compute_dtype=config.compute_dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )

    def __call__(self, x):
        for i in range(len(self.depths)):
            x = self.upsamples[i](x)
            for block in self.stage_blocks[i]:
                x = block(x)
        x = self.head(x)
        return x


@dataclass
class EncoderOutput:
    """Output of encoder"""

    mean: jnp.ndarray
    std: float

    def sample(self, rng: jax.random.PRNGKey, dist_type: str = "fix"):
        """Sample from distribution"""
        if dist_type == "fix":
            noise = jax.random.normal(rng, self.mean.shape)
            x = self.mean + self.std * noise
            return x, self.std
        elif dist_type == "gaussian":
            batch_size = self.mean.shape[0]
            value = self.std / 0.8

            # Generate per-batch std values
            rng1, rng2 = jax.random.split(rng)
            std = jax.random.normal(rng1, (batch_size,)) * value

            # Expand std to match mean dimensions
            while std.ndim < self.mean.ndim:
                std = jnp.expand_dims(std, -1)

            # Sample with per-batch std
            noise = jax.random.normal(rng2, self.mean.shape)
            x = self.mean + std * noise
            return x, std
        else:
            return self.mean, self.std


class VibeVoiceAcousticTokenizerModel(nnx.Module):
    """VibeVoice Acoustic Tokenizer Model"""

    def __init__(self, config: VibeVoiceAcousticTokenizerConfig, rngs: nnx.Rngs):
        self.config = config
        self.encoder = TokenizerEncoder(config, rngs=rngs)
        self.decoder = TokenizerDecoder(config, rngs=rngs)

    def encode(self, audio):
        """Encode audio to latents"""
        latents = self.encoder(audio)
        # [batch, channels, time] -> [batch, time, channels]
        latents = jnp.transpose(latents, (0, 2, 1))
        return EncoderOutput(mean=latents, std=self.config.fix_std)

    def decode(self, latents):
        """Decode latents to audio"""
        # Ensure latents are in [batch, channels, time] format
        if latents.ndim == 3 and latents.shape[1] != self.config.vae_dim:
            latents = jnp.transpose(latents, (0, 2, 1))
        return self.decoder(latents)

    def __call__(
        self,
        audio,
        rng: Optional[jax.random.PRNGKey] = None,
        deterministic: bool = True,
    ):
        """Full forward pass"""
        encoder_output = self.encode(audio)
        if rng is not None:
            sampled_latents, _ = encoder_output.sample(
                rng, dist_type=self.config.std_dist_type
            )
        else:
            sampled_latents = encoder_output.mean
        reconstructed = self.decode(sampled_latents)
        return reconstructed, sampled_latents


class VibeVoiceSemanticTokenizerModel(nnx.Module):
    """VibeVoice Semantic Tokenizer Model (encoder only)"""

    def __init__(self, config: VibeVoiceSemanticTokenizerConfig, rngs: nnx.Rngs):
        self.config = config
        self.encoder = TokenizerEncoder(config, rngs=rngs)

    def encode(self, audio):
        """Encode audio to latents"""
        latents = self.encoder(audio)
        # [batch, channels, time] -> [batch, time, channels]
        latents = jnp.transpose(latents, (0, 2, 1))
        return EncoderOutput(mean=latents, std=0.0)

    def __call__(self, audio, deterministic: bool = True):
        """Full forward pass (encoder only)"""
        encoder_output = self.encode(audio)
        return None, encoder_output.mean


class VibeVoiceTextTokenizer:
    """Text tokenizer wrapper for VibeVoice that adds special speech tokens.

    This wraps a HuggingFace tokenizer (e.g., Qwen2.5) and provides
    special token IDs for speech generation.

    Args:
        tokenizer: HuggingFace tokenizer (e.g., AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B"))
        speech_start_id: Token ID for speech start (default: 151659)
        speech_diffusion_id: Token ID for speech diffusion (default: 151660)
        speech_end_id: Token ID for speech end (default: 151661)
    """

    def __init__(
        self,
        tokenizer,
        speech_start_id: int = 151659,
        speech_diffusion_id: int = 151660,
        speech_end_id: int = 151661,
    ):
        self.tokenizer = tokenizer
        self._speech_start_id = speech_start_id
        self._speech_diffusion_id = speech_diffusion_id
        self._speech_end_id = speech_end_id

    @property
    def eos_token_id(self) -> int:
        """End of sequence token ID from base tokenizer"""
        return self.tokenizer.eos_token_id

    @property
    def speech_start_id(self) -> int:
        """Speech start token ID"""
        return self._speech_start_id

    @property
    def speech_diffusion_id(self) -> int:
        """Speech diffusion token ID"""
        return self._speech_diffusion_id

    @property
    def speech_end_id(self) -> int:
        """Speech end token ID"""
        return self._speech_end_id

    @property
    def pad_id(self) -> int:
        """Padding token ID (returns -100 for loss masking)"""
        return -100

    def encode(self, text: str, add_special_tokens: bool = True):
        """Encode text to token IDs"""
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids, skip_special_tokens: bool = True):
        """Decode token IDs to text"""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def __len__(self):
        """Return vocabulary size of base tokenizer"""
        return len(self.tokenizer)

    def __call__(self, *args, **kwargs):
        """Forward call to base tokenizer"""
        return self.tokenizer(*args, **kwargs)
