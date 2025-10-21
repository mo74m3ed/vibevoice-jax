"""JAX implementation of VibeVoice Diffusion Head using Flax NNX"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx


@dataclass
class VibeVoiceDiffusionHeadConfig:
    """Configuration for VibeVoice Diffusion Head"""

    # Model dimensions
    hidden_size: int = 1536
    latent_size: int = 64

    # Head parameters
    head_layers: int = 4
    head_ffn_ratio: float = 3.0

    # Normalization
    rms_norm_eps: float = 1e-5


def modulate(x, shift, scale):
    """Apply modulation to input tensor."""
    return x * (1 + scale) + shift


class TimestepEmbedder(nnx.Module):
    """
    Embeds scalar timesteps into vector representations.

    Args:
        hidden_size (`int`): Size of the output embedding
        frequency_embedding_size (`int`, optional): Size of the intermediate frequency embedding
    """

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        rngs: nnx.Rngs = None,
    ):
        self.hidden_size = hidden_size
        self.frequency_embedding_size = frequency_embedding_size

        self.linear1 = nnx.Linear(
            frequency_embedding_size, hidden_size, use_bias=False, rngs=rngs
        )
        self.linear2 = nnx.Linear(hidden_size, hidden_size, use_bias=False, rngs=rngs)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            t (`jnp.ndarray`): A 1-D array of N indices, one per batch element.
            dim (`int`): The dimension of the output.
            max_period (`int`, optional): Controls the minimum frequency of the embeddings.

        Returns:
            `jnp.ndarray`: An [N, D] array of positional embeddings.
        """
        half = dim // 2
        freqs = jnp.exp(
            -math.log(max_period) * jnp.arange(0, half, dtype=jnp.float32) / half
        )
        args = t[:, None].astype(jnp.float32) * freqs[None]
        embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        if dim % 2:
            embedding = jnp.concatenate(
                [embedding, jnp.zeros_like(embedding[:, :1])], axis=-1
            )
        # Always return float32 embeddings for compatibility with linear layers
        return embedding

    def __call__(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.linear1(t_freq)
        t_emb = nnx.silu(t_emb)
        t_emb = self.linear2(t_emb)
        return t_emb


class FeedForwardNetwork(nnx.Module):
    """
    Standard feed-forward network with SwiGLU activation.

    Args:
        embed_dim (`int`): Input dimension
        ffn_dim (`int`): Hidden dimension
    """

    def __init__(self, embed_dim: int, ffn_dim: int, rngs: nnx.Rngs = None):
        self.embed_dim = embed_dim
        self.gate_proj = nnx.Linear(embed_dim, ffn_dim, use_bias=False, rngs=rngs)
        self.up_proj = nnx.Linear(embed_dim, ffn_dim, use_bias=False, rngs=rngs)
        self.down_proj = nnx.Linear(ffn_dim, embed_dim, use_bias=False, rngs=rngs)

    def __call__(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)

        # SwiGLU activation
        gate = nnx.silu(gate)
        return self.down_proj(gate * up)


class HeadLayer(nnx.Module):
    """
    A layer in the diffusion head.

    Args:
        embed_dim (`int`): Input dimension
        ffn_dim (`int`): Hidden dimension
        cond_dim (`int`): Condition embedding dimension
        norm_eps (`float`, optional): Epsilon for normalization
    """

    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        cond_dim: int,
        norm_eps: float = 1e-5,
        rngs: nnx.Rngs = None,
    ):
        self.embed_dim = embed_dim
        self.cond_dim = cond_dim
        self.ffn_dim = ffn_dim

        self.ffn = FeedForwardNetwork(embed_dim, ffn_dim, rngs=rngs)
        self.norm = nnx.RMSNorm(num_features=embed_dim, epsilon=norm_eps, rngs=rngs)

        self.modulation_linear = nnx.Linear(
            cond_dim, 3 * embed_dim, use_bias=False, rngs=rngs
        )

    def __call__(self, x, c):
        # AdaLN modulation
        c_silu = nnx.silu(c)
        modulation = self.modulation_linear(c_silu)
        shift_ffn, scale_ffn, gate_ffn = jnp.split(modulation, 3, axis=-1)

        # Apply modulation and FFN
        x = x + gate_ffn * self.ffn(modulate(self.norm(x), shift_ffn, scale_ffn))
        return x


class FinalLayer(nnx.Module):
    """
    Final layer in the diffusion head.

    Args:
        hidden_size (`int`): Input dimension
        output_size (`int`): Output dimension
        cond_size (`int`): Condition embedding dimension
        norm_eps (`float`, optional): Epsilon for normalization
    """

    def __init__(
        self,
        hidden_size: int,
        output_size: int,
        cond_size: int,
        norm_eps: float = 1e-5,
        rngs: nnx.Rngs = None,
    ):
        self.norm_final = nnx.RMSNorm(
            num_features=hidden_size, epsilon=norm_eps, use_scale=False, rngs=rngs
        )
        self.linear = nnx.Linear(hidden_size, output_size, use_bias=False, rngs=rngs)
        self.modulation_linear = nnx.Linear(
            cond_size, 2 * hidden_size, use_bias=False, rngs=rngs
        )

    def __call__(self, x, c):
        # AdaLN modulation
        c_silu = nnx.silu(c)
        modulation = self.modulation_linear(c_silu)
        shift, scale = jnp.split(modulation, 2, axis=-1)

        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class VibeVoiceDiffusionHead(nnx.Module):
    """
    Diffusion head model for vibevoice.

    Args:
        config (`VibeVoiceDiffusionHeadConfig`): Model configuration
    """

    def __init__(self, config: VibeVoiceDiffusionHeadConfig, rngs: nnx.Rngs):
        self.config = config
        self.cond_dim = config.hidden_size
        latent_size = config.latent_size

        self.noisy_images_proj = nnx.Linear(
            latent_size, config.hidden_size, use_bias=False, rngs=rngs
        )
        self.cond_proj = nnx.Linear(
            config.hidden_size, self.cond_dim, use_bias=False, rngs=rngs
        )
        self.t_embedder = TimestepEmbedder(self.cond_dim, rngs=rngs)

        ffn_dim = int(config.hidden_size * config.head_ffn_ratio)

        # Create the intermediate layers
        self.layers = nnx.List(
            [
                HeadLayer(
                    embed_dim=config.hidden_size,
                    ffn_dim=ffn_dim,
                    cond_dim=self.cond_dim,
                    norm_eps=config.rms_norm_eps,
                    rngs=rngs,
                )
                for _ in range(config.head_layers)
            ]
        )

        # Final layer for output
        self.final_layer = FinalLayer(
            hidden_size=config.hidden_size,
            output_size=latent_size,
            cond_size=self.cond_dim,
            norm_eps=config.rms_norm_eps,
            rngs=rngs,
        )

        self.initialize_weights()

    def initialize_weights(self):
        """Initialize the weights of the model."""

        # Initialize timestep embedder with normal distribution
        def init_normal(key, shape, std=0.02):
            return jax.random.normal(key, shape) * std

        # Note: In NNX, we initialize during construction via rngs parameter
        # For zero initialization of specific layers, we need to reset them

        # Zero-out adaLN modulation layers
        for layer in self.layers:
            layer.modulation_linear.kernel.value = jnp.zeros_like(
                layer.modulation_linear.kernel.value
            )

        # Zero-out output layers
        self.final_layer.modulation_linear.kernel.value = jnp.zeros_like(
            self.final_layer.modulation_linear.kernel.value
        )
        self.final_layer.linear.kernel.value = jnp.zeros_like(
            self.final_layer.linear.kernel.value
        )

    def __call__(
        self,
        noisy_images,
        timesteps,
        condition,
    ):
        """
        Forward pass of the prediction head.

        Args:
            noisy_images (`jnp.ndarray`): Noisy images/latents to denoise [batch, latent_size]
            timesteps (`jnp.ndarray`): Timesteps for diffusion [batch]
            condition (`jnp.ndarray`): Conditioning information [batch, hidden_size]

        Returns:
            `jnp.ndarray`: The predicted noise/velocity [batch, latent_size]
        """
        x = self.noisy_images_proj(noisy_images)
        t = self.t_embedder(timesteps)
        condition = self.cond_proj(condition)

        # Add timestep embedding to condition
        c = condition + t

        for layer in self.layers:
            x = layer(x, c)

        x = self.final_layer(x, c)
        return x
