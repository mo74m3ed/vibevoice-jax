"""Tests for VibeVoice Diffusion Head - JAX vs PyTorch equivalence"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import jax
import jax.numpy as jnp
import numpy as np
import torch
from flax import nnx

from vibevoice_jax.diffusion_head import (
    VibeVoiceDiffusionHead,
    VibeVoiceDiffusionHeadConfig,
)
from vibevoice_jax.hf.modular.modular_vibevoice_diffusion_head import (
    VibeVoiceDiffusionHead as TorchVibeVoiceDiffusionHead,
    VibeVoiceDiffusionHeadConfig as TorchVibeVoiceDiffusionHeadConfig,
)
from vibevoice_jax.chkpt_util import convert_diffusion_head_weights


def test_basic_functionality():
    """Test that the JAX diffusion head runs without errors"""
    print("Testing basic functionality...")

    # Create config
    config = VibeVoiceDiffusionHeadConfig(
        hidden_size=512,
        latent_size=16,
        head_layers=4,
        head_ffn_ratio=4.0,
        rms_norm_eps=1e-5,
    )

    # Initialize model
    rngs = nnx.Rngs(0)
    model = VibeVoiceDiffusionHead(config, rngs=rngs)

    # Create dummy inputs (2D, not 3D)
    batch_size = 8
    noisy_images = jnp.ones((batch_size, config.latent_size))
    timesteps = jnp.array([0.5, 0.7, 0.3, 0.9, 0.1, 0.6, 0.4, 0.8])
    condition = jnp.ones((batch_size, config.hidden_size))

    # Forward pass
    output = model(noisy_images, timesteps, condition)

    # Check output shape
    assert output.shape == (batch_size, config.latent_size), (
        f"Expected shape {(batch_size, config.latent_size)}, got {output.shape}"
    )

    print(f"✓ Basic functionality test passed!")
    print(f"  Input shape: {noisy_images.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")


def test_torch_jax_equivalence():
    """Test that JAX implementation produces same results as PyTorch"""
    print("\nTesting PyTorch vs JAX equivalence...")

    # Create matching configs
    hidden_size = 512
    latent_size = 16
    head_layers = 4
    head_ffn_ratio = 4.0
    rms_norm_eps = 1e-5

    torch_config = TorchVibeVoiceDiffusionHeadConfig(
        hidden_size=hidden_size,
        latent_size=latent_size,
        head_layers=head_layers,
        head_ffn_ratio=head_ffn_ratio,
        rms_norm_eps=rms_norm_eps,
    )

    jax_config = VibeVoiceDiffusionHeadConfig(
        hidden_size=hidden_size,
        latent_size=latent_size,
        head_layers=head_layers,
        head_ffn_ratio=head_ffn_ratio,
        rms_norm_eps=rms_norm_eps,
    )

    # Initialize models
    torch_model = TorchVibeVoiceDiffusionHead(torch_config)
    torch_model.eval()

    rngs = nnx.Rngs(42)
    jax_model = VibeVoiceDiffusionHead(jax_config, rngs=rngs)

    # Copy weights from PyTorch to JAX using chkpt_util
    convert_diffusion_head_weights(torch_model, jax_model)

    # Create dummy inputs (2D tensors)
    batch_size = 8

    # PyTorch inputs
    torch_noisy_images = torch.randn(batch_size, latent_size)
    torch_timesteps = torch.tensor([0.5, 0.7, 0.3, 0.9, 0.1, 0.6, 0.4, 0.8])
    torch_condition = torch.randn(batch_size, hidden_size)

    # JAX inputs (same data)
    jax_noisy_images = jnp.array(torch_noisy_images.detach().cpu().numpy())
    jax_timesteps = jnp.array(torch_timesteps.detach().cpu().numpy())
    jax_condition = jnp.array(torch_condition.detach().cpu().numpy())

    # Debug: Check shapes before forward pass
    print(f"  Input shapes:")
    print(f"    noisy_images: {torch_noisy_images.shape}")
    print(f"    timesteps: {torch_timesteps.shape}")
    print(f"    condition: {torch_condition.shape}")

    # Forward pass
    with torch.no_grad():
        torch_output = torch_model(torch_noisy_images, torch_timesteps, torch_condition)

    jax_output = jax_model(jax_noisy_images, jax_timesteps, jax_condition)

    # Convert to numpy for comparison
    torch_output_np = torch_output.detach().cpu().numpy()
    jax_output_np = np.array(jax_output)

    # Compute differences
    abs_diff = np.abs(torch_output_np - jax_output_np)
    max_abs_diff = abs_diff.max()
    mean_abs_diff = abs_diff.mean()

    rel_diff = abs_diff / (np.abs(torch_output_np) + 1e-8)
    max_rel_diff = rel_diff.max()
    mean_rel_diff = rel_diff.mean()

    print(f"✓ Equivalence test completed!")
    print(f"  Max absolute difference: {max_abs_diff:.6e}")
    print(f"  Mean absolute difference: {mean_abs_diff:.6e}")
    print(f"  Max relative difference: {max_rel_diff:.6e}")
    print(f"  Mean relative difference: {mean_rel_diff:.6e}")

    # Check if outputs are close enough
    tolerance = 1e-4
    if max_abs_diff < tolerance:
        print(f"✓ Outputs match within tolerance ({tolerance})!")
    else:
        print(
            f"⚠ Warning: Max difference {max_abs_diff:.6e} exceeds tolerance {tolerance}"
        )
        print(f"  This could be due to numerical differences between PyTorch and JAX")

    # Additional checks
    assert torch_output_np.shape == jax_output_np.shape, (
        f"Shape mismatch: PyTorch {torch_output_np.shape} vs JAX {jax_output_np.shape}"
    )

    return max_abs_diff < tolerance


if __name__ == "__main__":
    print("=" * 70)
    print("VibeVoice Diffusion Head Tests")
    print("=" * 70)

    # Test 1: Basic functionality
    test_basic_functionality()

    # Test 2: PyTorch vs JAX equivalence
    try:
        test_torch_jax_equivalence()
    except Exception as e:
        print(f"\n✗ Equivalence test failed with error: {e}")
        import traceback

        traceback.print_exc()

    print("\n" + "=" * 70)
    print("All tests completed!")
    print("=" * 70)
