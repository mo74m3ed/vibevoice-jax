"""JAX implementation of VibeVoice model"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from .llm import (
    Config as LLMConfig,
    Weights as LLMWeights,
    KVCache,
    forward as llm_forward,
)
from .tokenizer import (
    VibeVoiceAcousticTokenizerConfig,
    VibeVoiceSemanticTokenizerConfig,
    VibeVoiceAcousticTokenizerModel,
    VibeVoiceSemanticTokenizerModel,
)
from .diffusion_head import (
    VibeVoiceDiffusionHeadConfig,
    VibeVoiceDiffusionHead,
)


@dataclass
class VibeVoiceConfig:
    """Configuration for VibeVoice model"""

    # LLM config
    llm_config: LLMConfig

    # Tokenizer configs
    acoustic_tokenizer_config: VibeVoiceAcousticTokenizerConfig
    semantic_tokenizer_config: VibeVoiceSemanticTokenizerConfig

    # Diffusion head config
    diffusion_head_config: VibeVoiceDiffusionHeadConfig

    # VAE dimensions
    acoustic_vae_dim: int = 16
    semantic_vae_dim: int = 64

    # Scaling factors
    speech_scaling_factor: float = 1.0
    speech_bias_factor: float = 0.0

    # Diffusion settings
    ddpm_num_steps: int = 1000
    ddpm_num_inference_steps: int = 20
    ddpm_beta_schedule: str = "cosine"
    prediction_type: str = "v_prediction"

    def compute_betas(self) -> jnp.ndarray:
        """Compute beta schedule for diffusion"""
        if self.ddpm_beta_schedule == "linear":
            return jnp.linspace(0.0001, 0.02, self.ddpm_num_steps)
        elif self.ddpm_beta_schedule == "cosine":
            # Cosine schedule from improved-DDPM
            steps = self.ddpm_num_steps
            s = 0.008
            t = jnp.linspace(0, steps, steps + 1) / steps
            alphas_cumprod = jnp.cos((t + s) / (1 + s) * jnp.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return jnp.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta schedule: {self.ddpm_beta_schedule}")


class SpeechConnector(nnx.Module):
    """Connects speech features to language model embedding space"""

    def __init__(self, input_dim: int, output_dim: int, rngs: nnx.Rngs):
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fc1 = nnx.Linear(input_dim, output_dim, use_bias=True, rngs=rngs)
        self.norm = nnx.RMSNorm(output_dim, epsilon=1e-6, rngs=rngs)
        self.fc2 = nnx.Linear(output_dim, output_dim, use_bias=True, rngs=rngs)

    def __call__(self, features: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            features: [batch, seq_len, input_dim] or [batch * seq_len, input_dim]
        Returns:
            [batch, seq_len, output_dim] or [batch * seq_len, output_dim]
        """
        x = self.fc1(features)
        x = self.norm(x)
        x = self.fc2(x)
        return x


class VibeVoiceModel(nnx.Module):
    """Complete VibeVoice model combining LLM, tokenizers, and diffusion head"""

    def __init__(
        self,
        config: VibeVoiceConfig,
        llm_weights: LLMWeights,
        rngs: nnx.Rngs,
    ):
        self.config = config

        # Store LLM weights - wrap as Variable to allow arrays in module
        self.llm_weights = nnx.Variable(llm_weights)

        # Initialize speech tokenizers
        self.acoustic_tokenizer = VibeVoiceAcousticTokenizerModel(
            config.acoustic_tokenizer_config, rngs=rngs
        )
        self.semantic_tokenizer = VibeVoiceSemanticTokenizerModel(
            config.semantic_tokenizer_config, rngs=rngs
        )

        # Initialize speech connectors
        self.acoustic_connector = SpeechConnector(
            config.acoustic_vae_dim, config.llm_config.embed, rngs=rngs
        )
        self.semantic_connector = SpeechConnector(
            config.semantic_vae_dim, config.llm_config.embed, rngs=rngs
        )

        # Initialize diffusion head
        self.diffusion_head = VibeVoiceDiffusionHead(
            config.diffusion_head_config, rngs=rngs
        )

        # Scaling factors
        self.speech_scaling_factor = nnx.Variable(config.speech_scaling_factor)
        self.speech_bias_factor = nnx.Variable(config.speech_bias_factor)

    def encode_audio(
        self,
        audio: jnp.ndarray,
        rng: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Encode audio to acoustic features

        Args:
            audio: [batch, time] audio waveform
            rng: Random key for sampling

        Returns:
            acoustic_features: [batch, seq_len, acoustic_vae_dim]
            acoustic_embeddings: [batch, seq_len, embed_dim]
        """
        # Add channel dimension: [batch, time] -> [batch, 1, time]
        if audio.ndim == 2:
            audio = audio[:, None, :]

        # Encode to latents
        encoder_output = self.acoustic_tokenizer.encode(audio)

        # Sample from distribution
        if rng is not None:
            acoustic_latents, _ = encoder_output.sample(
                rng, dist_type=self.config.acoustic_tokenizer_config.std_dist_type
            )
        else:
            acoustic_latents = encoder_output.mean

        # Apply scaling and bias
        acoustic_features = (
            acoustic_latents + self.speech_bias_factor
        ) * self.speech_scaling_factor

        # Connect to language model space
        acoustic_embeddings = self.acoustic_connector(acoustic_features)

        return acoustic_features, acoustic_embeddings

    def decode_audio(self, acoustic_latents: jnp.ndarray) -> jnp.ndarray:
        """
        Decode acoustic latents to audio

        Args:
            acoustic_latents: [batch, seq_len, acoustic_vae_dim]

        Returns:
            audio: [batch, 1, time] audio waveform
        """
        # Reverse scaling
        scaled_latents = (
            acoustic_latents / self.speech_scaling_factor
        ) - self.speech_bias_factor

        # Decode to audio
        audio = self.acoustic_tokenizer.decode(scaled_latents)
        return audio

    def encode_semantic(self, audio: jnp.ndarray) -> jnp.ndarray:
        """
        Encode audio to semantic features

        Args:
            audio: [batch, 1, time] audio waveform

        Returns:
            semantic_embeddings: [batch, seq_len, embed_dim]
        """
        # Encode to semantic latents
        encoder_output = self.semantic_tokenizer.encode(audio)
        semantic_latents = encoder_output.mean

        # Connect to language model space
        semantic_embeddings = self.semantic_connector(semantic_latents)

        return semantic_embeddings

    def __call__(
        self,
        input_ids: jnp.ndarray,
        segment_ids: jnp.ndarray,
        cache: Optional[KVCache] = None,
        speech_audio: Optional[jnp.ndarray] = None,
        speech_mask: Optional[jnp.ndarray] = None,
        speech_input_mask: Optional[jnp.ndarray] = None,
        rng: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[jnp.ndarray, KVCache]:
        """
        Forward pass through the model

        Args:
            input_ids: [batch, seq_len] token IDs
            segment_ids: [batch, seq_len] segment IDs (for attention masking)
            cache: Optional KV cache for autoregressive generation
            speech_audio: Optional [batch, time] audio waveform for speech input
            speech_mask: Optional [batch, seq_len_audio] mask for valid speech frames
            speech_input_mask: Optional [batch, seq_len] mask indicating where to insert speech embeddings
            rng: Random key for sampling

        Returns:
            logits: [batch, seq_len, vocab_size]
            cache: Updated KV cache
        """
        # Get text embeddings
        text_embeddings = self.llm_weights.embedding.at[input_ids, :].get()

        # If speech is provided, encode and insert into embeddings
        if speech_audio is not None and speech_input_mask is not None:
            if rng is not None:
                rng_audio, rng = jax.random.split(rng)
            else:
                rng_audio = None

            # Encode audio to features
            acoustic_features, acoustic_embeddings = self.encode_audio(
                speech_audio, rng=rng_audio
            )

            # Encode semantic features
            # Reconstruct audio for semantic encoding
            audio_reconstructed = self.decode_audio(acoustic_features)
            semantic_embeddings = self.encode_semantic(audio_reconstructed)

            # Combine acoustic and semantic embeddings
            speech_embeddings = acoustic_embeddings + semantic_embeddings

            # Insert speech embeddings at specified positions
            if speech_mask is not None:
                # Only use valid speech frames
                speech_embeddings = speech_embeddings * speech_mask[..., None]

            # Insert into text embeddings
            text_embeddings = jnp.where(
                speech_input_mask[..., None], speech_embeddings, text_embeddings
            )

        # Forward through LLM
        logits, cache = llm_forward(
            text_embeddings,
            segment_ids,
            self.llm_weights,
            self.config.llm_config,
            cache,
        )

        return logits, cache


@dataclass
class VibeVoiceGenerationOutput:
    """Output from VibeVoice generation"""

    sequences: jnp.ndarray  # [batch, seq_len] generated token IDs
    speech_outputs: Optional[list[jnp.ndarray]] = None  # List of [time] audio arrays


def create_vibevoice_model(
    config: VibeVoiceConfig,
    llm_weights: LLMWeights,
    rngs: nnx.Rngs,
) -> VibeVoiceModel:
    """
    Create a VibeVoice model

    Args:
        config: Model configuration
        llm_weights: Pre-initialized LLM weights
        rngs: Random number generators

    Returns:
        VibeVoiceModel instance
    """
    return VibeVoiceModel(config, llm_weights, rngs)
