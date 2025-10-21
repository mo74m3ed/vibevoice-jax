"""Configuration loading utilities for VibeVoice model"""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from vibevoice_jax import llm
from vibevoice_jax.model import VibeVoiceConfig
from vibevoice_jax.tokenizer import (
    VibeVoiceAcousticTokenizerConfig,
    VibeVoiceSemanticTokenizerConfig,
)
from vibevoice_jax.diffusion_head import VibeVoiceDiffusionHeadConfig


def load_config(ckpt_path: Path) -> VibeVoiceConfig:
    """Load VibeVoice configuration from checkpoint directory"""
    config_path = ckpt_path / "config.json"
    hf_config = json.loads(config_path.read_text())

    # Convert HuggingFace Qwen2Config to JAX LLM Config using helper function
    decoder_config = hf_config["decoder_config"]
    llm_config = llm.hf_to_jax_config(decoder_config)

    # Create mesh for sharding (single device for now)
    mesh = jax.make_mesh((1,), ("x",), devices=jax.devices()[:1])

    # Override with our specific settings
    # max_position_embeddings: 65536 for 1.5B model, 32768 for 7B model
    llm_config = dataclasses.replace(
        llm_config,
        max_seq_len=decoder_config.get("max_position_embeddings", 65536),
        mesh=mesh,
        rules=llm.ShardingRules(batch=None),
        use_prefill_attn_kernel=False,
        use_decode_attn_kernel=False,
    )

    # Create tokenizer configs - filter out HF-specific params
    acoustic_hf = hf_config["acoustic_tokenizer_config"]
    acoustic_config = VibeVoiceAcousticTokenizerConfig(
        channels=acoustic_hf.get("channels", 1),
        vae_dim=acoustic_hf.get("vae_dim", 64),
        encoder_n_filters=acoustic_hf.get("encoder_n_filters", 32),
        encoder_ratios=acoustic_hf.get("encoder_ratios", [8, 5, 4, 2]),
        encoder_depths=acoustic_hf.get("encoder_depths", "3-3-6-3"),
        decoder_n_filters=acoustic_hf.get("decoder_n_filters", 32),
        decoder_ratios=acoustic_hf.get("decoder_ratios"),
        decoder_depths=acoustic_hf.get("decoder_depths"),
        kernel_size=acoustic_hf.get("kernel_size", 7),
        last_kernel_size=acoustic_hf.get("last_kernel_size", 7),
        conv_bias=acoustic_hf.get("conv_bias", True),
        causal=acoustic_hf.get("causal", True),
        layernorm=acoustic_hf.get("layernorm", "RMSNorm"),
        mixer_layer=acoustic_hf.get("mixer_layer", "conv"),
        layer_scale_init_value=acoustic_hf.get("layer_scale_init_value", 1e-6),
        disable_last_norm=acoustic_hf.get("disable_last_norm", True),
        pad_mode=acoustic_hf.get("pad_mode", "reflect"),
        compute_dtype=jnp.bfloat16,
    )

    semantic_hf = hf_config["semantic_tokenizer_config"]
    semantic_config = VibeVoiceSemanticTokenizerConfig(
        channels=semantic_hf.get("channels", 1),
        vae_dim=semantic_hf.get("vae_dim", 64),
        encoder_n_filters=semantic_hf.get("encoder_n_filters", 32),
        encoder_ratios=semantic_hf.get("encoder_ratios", [8, 5, 4, 2]),
        encoder_depths=semantic_hf.get("encoder_depths", "3-3-6-3"),
        kernel_size=semantic_hf.get("kernel_size", 7),
        last_kernel_size=semantic_hf.get("last_kernel_size", 7),
        conv_bias=semantic_hf.get("conv_bias", True),
        causal=semantic_hf.get("causal", True),
        layernorm=semantic_hf.get("layernorm", "RMSNorm"),
        mixer_layer=semantic_hf.get("mixer_layer", "conv"),
        pad_mode=semantic_hf.get("pad_mode", "reflect"),
        compute_dtype=jnp.bfloat16,
    )

    # Create diffusion head config - filter out HF-specific params
    diffusion_hf = hf_config["diffusion_head_config"]
    diffusion_config = VibeVoiceDiffusionHeadConfig(
        hidden_size=diffusion_hf.get("hidden_size", 1024),
        latent_size=diffusion_hf.get("latent_size", 16),
        head_layers=diffusion_hf.get("head_layers", 6),
        head_ffn_ratio=diffusion_hf.get("head_ffn_ratio", 4.0),
        rms_norm_eps=diffusion_hf.get("rms_norm_eps", 1e-5),
    )

    # Create VibeVoice config
    config = VibeVoiceConfig(
        llm_config=llm_config,
        acoustic_tokenizer_config=acoustic_config,
        semantic_tokenizer_config=semantic_config,
        diffusion_head_config=diffusion_config,
        acoustic_vae_dim=hf_config.get(
            "acoustic_vae_dim", 64
        ),  # Default 64 for VibeVoice-1.5B
        semantic_vae_dim=hf_config.get("semantic_vae_dim", 64),
    )

    return config
