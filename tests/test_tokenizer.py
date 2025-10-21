"""Test script comparing PyTorch and JAX implementations of VibeVoice Acoustic Tokenizer"""

import numpy as np
from jax import random
from flax import nnx
import torch

# Import JAX implementation
from vibevoice_jax.tokenizer import (
    VibeVoiceAcousticTokenizerConfig,
    VibeVoiceAcousticTokenizerModel,
    VibeVoiceSemanticTokenizerConfig,
    VibeVoiceSemanticTokenizerModel,
)

# Import PyTorch implementation
from vibevoice_jax.hf.modular.configuration_vibevoice import (
    VibeVoiceAcousticTokenizerConfig as TorchAcousticConfig,
    VibeVoiceSemanticTokenizerConfig as TorchSemanticConfig,
)
from vibevoice_jax.hf.modular.modular_vibevoice_tokenizer import (
    VibeVoiceAcousticTokenizerModel as TorchAcousticModel,
    VibeVoiceSemanticTokenizerModel as TorchSemanticModel,
)


def test_jax_tokenizer_basic():
    """Test basic functionality of JAX tokenizer"""

    config = VibeVoiceAcousticTokenizerConfig(
        channels=1,
        vae_dim=16,
        encoder_n_filters=32,
        encoder_ratios=[8, 5, 4, 2],
        encoder_depths="2-2-4-2",
        decoder_n_filters=32,
        decoder_ratios=[8, 5, 4, 2],
        decoder_depths=None,  # Will use reversed encoder depths
        causal=True,
        layernorm="RMSNorm",
        mixer_layer="conv",
        kernel_size=7,
        last_kernel_size=7,
        pad_mode="reflect",
        conv_bias=True,
        layer_scale_init_value=0.0,
    )

    # Create model
    rng = random.PRNGKey(0)
    init_rng, sample_rng = random.split(rng)

    batch_size = 2
    audio_length = 16000  # 1 second at 16kHz
    audio = random.normal(init_rng, (batch_size, config.channels, audio_length))
    model = VibeVoiceAcousticTokenizerModel(config=config, rngs=nnx.Rngs(init_rng))
    encoder_output = model.encode(audio)
    sampled_latents, _ = encoder_output.sample(sample_rng, dist_type="fix")

    reconstructed = model.decode(sampled_latents)
    print(
        f"JAX Test - Input: {audio.shape}, Latent: {sampled_latents.shape}, Reconstructed: {reconstructed.shape}"
    )


def test_jax_semantic_tokenizer_basic():
    """Test basic functionality of JAX semantic tokenizer"""

    config = VibeVoiceSemanticTokenizerConfig(
        channels=1,
        vae_dim=64,
        encoder_n_filters=32,
        encoder_ratios=[8, 4, 2],
        encoder_depths="1-1-1",
        causal=True,
        layernorm="RMSNorm",
        mixer_layer="depthwise_conv",
        kernel_size=7,
        last_kernel_size=7,
        pad_mode="constant",
        conv_bias=True,
        layer_scale_init_value=1e-6,
    )

    # Create model
    rng = random.PRNGKey(0)

    batch_size = 2
    audio_length = 16000  # 1 second at 16kHz
    audio = random.normal(rng, (batch_size, config.channels, audio_length))
    model = VibeVoiceSemanticTokenizerModel(config=config, rngs=nnx.Rngs(rng))
    encoder_output = model.encode(audio)
    latents = encoder_output.mean

    print(f"JAX Semantic Test - Input: {audio.shape}, Latent: {latents.shape}")


def test_compare_jax_pytorch():
    """Compare JAX and PyTorch implementations with same weights"""
    from vibevoice_jax.chkpt_util import convert_weights
    import jax.numpy as jnp

    # Create config - use smaller model for faster testing
    # IMPORTANT: Use float32 for accurate comparison and match epsilon
    config_kwargs = dict(
        channels=1,
        vae_dim=16,
        encoder_n_filters=64,
        encoder_ratios=[8, 4, 2],
        encoder_depths="1-1-1",
        decoder_n_filters=64,
        decoder_ratios=[8, 4, 2],
        decoder_depths="1-1-1",
        causal=True,
        layernorm="RMSNorm",
        layernorm_eps=1e-6,  # Match PyTorch default explicitly
        mixer_layer="conv",
        kernel_size=7,
        last_kernel_size=7,
        pad_mode="reflect",
        conv_bias=True,
        layer_scale_init_value=0.0,
        compute_dtype=jnp.float32,
        param_dtype=jnp.float32,
    )

    torch_config = TorchAcousticConfig(**config_kwargs)
    jax_config = VibeVoiceAcousticTokenizerConfig(**config_kwargs)

    # Create same input for both
    batch_size = 1
    audio_length = 8000

    # Create JAX input
    rng = random.PRNGKey(42)
    init_rng, sample_rng = random.split(rng)
    jax_audio = random.normal(init_rng, (batch_size, jax_config.channels, audio_length))

    # Create PyTorch input (same values)
    torch_audio = torch.from_numpy(np.array(jax_audio)).float()

    # Create models
    torch_model = TorchAcousticModel(config=torch_config)
    torch_model.eval()

    jax_model = VibeVoiceAcousticTokenizerModel(
        config=jax_config, rngs=nnx.Rngs(random.PRNGKey(0))
    )

    # Convert PyTorch weights to JAX
    convert_weights(torch_model, jax_model)

    # Verify a sample weight was copied correctly
    torch_first_conv_weight = torch_model.encoder.downsample_layers[0][
        0
    ].conv.conv.weight
    jax_first_conv_weight = jax_model.encoder.downsamples[0].conv.kernel.value
    print(f"PyTorch first conv weight shape: {torch_first_conv_weight.shape}")
    print(f"JAX first conv weight shape: {jax_first_conv_weight.shape}")
    print(f"PyTorch first conv weight mean: {torch_first_conv_weight.mean():.6f}")
    print(f"JAX first conv weight mean: {jax_first_conv_weight.mean():.6f}")

    # Run PyTorch model
    with torch.no_grad():
        torch_encoder_output = torch_model.encode(torch_audio)
        torch_latents = torch_encoder_output.mean  # Use mean without sampling
        torch_reconstructed = torch_model.decode(torch_latents)

    # Run JAX model
    jax_encoder_output = jax_model.encode(jax_audio)
    jax_latents = jax_encoder_output.mean  # Use mean without sampling
    jax_reconstructed = jax_model.decode(jax_latents)

    # Compare outputs
    assert jax_latents.shape == tuple(torch_latents.shape)
    assert jax_reconstructed.shape == tuple(torch_reconstructed.shape)

    # Convert to numpy for comparison
    torch_latents_np = torch_latents.cpu().numpy()
    torch_reconstructed_np = torch_reconstructed.cpu().numpy()

    latent_diff = np.abs(np.array(jax_latents) - torch_latents_np).max()
    recon_diff = np.abs(np.array(jax_reconstructed) - torch_reconstructed_np).max()

    # Print statistics for debugging
    print(
        f"Latent difference: max={latent_diff:.6e}, mean={np.abs(np.array(jax_latents) - torch_latents_np).mean():.6e}"
    )
    print(
        f"Recon difference: max={recon_diff:.6e}, mean={np.abs(np.array(jax_reconstructed) - torch_reconstructed_np).mean():.6e}"
    )

    # Check if close enough (relaxed tolerance for float32 with multiple layers)
    # Typical accumulated error through encoder->decoder pipeline
    assert latent_diff < 1e-3, f"Latent difference too large: {latent_diff:.6e}"
    assert recon_diff < 1e-3, f"Reconstructed difference too large: {recon_diff:.6e}"


def test_compare_semantic_jax_pytorch():
    """Compare JAX and PyTorch semantic tokenizer implementations with same weights"""
    from vibevoice_jax.chkpt_util import convert_weights
    import jax.numpy as jnp

    # Create config - use smaller model for faster testing
    # IMPORTANT: Use float32 for accurate comparison and match epsilon
    config_kwargs = dict(
        channels=1,
        vae_dim=64,
        encoder_n_filters=64,
        encoder_ratios=[8, 4, 2],
        encoder_depths="1-1-1",
        causal=True,
        layernorm="RMSNorm",
        layernorm_eps=1e-6,  # Match PyTorch default explicitly
        mixer_layer="depthwise_conv",
        kernel_size=7,
        last_kernel_size=7,
        pad_mode="constant",
        conv_bias=True,
        layer_scale_init_value=1e-6,
        compute_dtype=jnp.float32,
        param_dtype=jnp.float32,
    )

    torch_config = TorchSemanticConfig(**config_kwargs)
    jax_config = VibeVoiceSemanticTokenizerConfig(**config_kwargs)

    # Create same input for both
    batch_size = 1
    audio_length = 8000

    # Create JAX input
    rng = random.PRNGKey(42)
    jax_audio = random.normal(rng, (batch_size, jax_config.channels, audio_length))

    # Create PyTorch input (same values)
    torch_audio = torch.from_numpy(np.array(jax_audio)).float()

    # Create models
    torch_model = TorchSemanticModel(config=torch_config)
    torch_model.eval()

    jax_model = VibeVoiceSemanticTokenizerModel(
        config=jax_config, rngs=nnx.Rngs(random.PRNGKey(0))
    )

    # Convert PyTorch weights to JAX
    convert_weights(torch_model, jax_model)

    # Run PyTorch model
    with torch.no_grad():
        torch_encoder_output = torch_model.encode(torch_audio)
        torch_latents = torch_encoder_output.mean  # Use mean

    # Run JAX model
    jax_encoder_output = jax_model.encode(jax_audio)
    jax_latents = jax_encoder_output.mean  # Use mean

    # Compare outputs
    assert jax_latents.shape == tuple(torch_latents.shape)

    # Convert to numpy for comparison
    torch_latents_np = torch_latents.cpu().numpy()

    latent_diff = np.abs(np.array(jax_latents) - torch_latents_np).max()

    # Print statistics for debugging
    print(
        f"Semantic latent difference: max={latent_diff:.6e}, mean={np.abs(np.array(jax_latents) - torch_latents_np).mean():.6e}"
    )

    # Check if close enough (relaxed tolerance for float32 with multiple layers)
    assert latent_diff < 1e-3, f"Latent difference too large: {latent_diff:.6e}"
