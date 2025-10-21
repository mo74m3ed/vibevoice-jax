"""DPM-Solver++ implementation for diffusion sampling in JAX

This module implements the DPM-Solver++ algorithm with v-prediction parameterization,
matching the HuggingFace diffusers implementation for maximum compatibility.
"""

from functools import partial
import math
from typing import Tuple

import jax
import jax.numpy as jnp
from flax import nnx


def compute_cosine_betas(
    num_timesteps: int = 1000, max_beta: float = 0.999
) -> jnp.ndarray:
    """Compute beta schedule using cosine alpha_bar (matching HF).

    Args:
        num_timesteps: Number of diffusion timesteps
        max_beta: Maximum beta value to clip to

    Returns:
        betas: [num_timesteps] array of beta values
    """

    def alpha_bar_cosine(t: float) -> float:
        """Cosine alpha_bar function from HF."""
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = []
    for i in range(num_timesteps):
        t1 = i / num_timesteps
        t2 = (i + 1) / num_timesteps
        beta = min(1 - alpha_bar_cosine(t2) / alpha_bar_cosine(t1), max_beta)
        betas.append(beta)
    return jnp.array(betas)


# Precompute cosine betas (cached at module level)
_COSINE_BETAS = compute_cosine_betas()
_COSINE_ALPHAS_CUMPROD = jnp.cumprod(1.0 - _COSINE_BETAS)


def get_alpha_sigma(
    t: jnp.ndarray, alphas_cumprod: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Get alpha_t and sigma_t from discrete timestep.

    Args:
        t: Timestep index
        alphas_cumprod: Cumulative product of alphas

    Returns:
        alpha_t: sqrt(alpha_cumprod[t])
        sigma_t: sqrt(1 - alpha_cumprod[t])
    """
    alpha_cumprod = alphas_cumprod[t]
    alpha_t = jnp.sqrt(alpha_cumprod)
    sigma_t = jnp.sqrt(1.0 - alpha_cumprod)
    return alpha_t, sigma_t


@partial(jax.jit, static_argnames=["acoustic_vae_dim", "num_steps"])
def sample_speech_latents_dpm_solver(
    condition: jnp.ndarray,
    neg_condition: jnp.ndarray,
    diffusion_graphdef: nnx.GraphDef,
    diffusion_state: nnx.State,
    rng: jax.Array,
    cfg_scale: float,
    acoustic_vae_dim: int = 64,
    num_steps: int = 20,
) -> jnp.ndarray:
    """Sample speech latents using DPM-Solver++ with CFG.

    This implementation directly mirrors the HuggingFace sampling loop for maximum compatibility.
    Uses v-prediction parameterization and first-order DPM-Solver++ updates.

    Args:
        condition: [batch, hidden_size] positive conditioning
        neg_condition: [batch, hidden_size] negative conditioning
        diffusion_graphdef: GraphDef of diffusion head
        diffusion_state: State of diffusion head
        rng: Random key
        cfg_scale: CFG guidance scale
        acoustic_vae_dim: Dimension of acoustic VAE latents (default: 64)
        num_steps: Number of diffusion steps (default: 20)

    Returns:
        speech_latents: [batch, acoustic_vae_dim]
    """
    # Reconstruct diffusion head
    diffusion_head = nnx.merge(diffusion_graphdef, diffusion_state)

    batch_size = condition.shape[0]

    # Use precomputed cosine schedule (same as HF)
    alphas_cumprod = _COSINE_ALPHAS_CUMPROD

    # Generate timestep schedule (linspace, like HF default)
    # HF uses: timesteps = np.linspace(0, 999, num_steps + 1).round()[::-1][:-1]
    timesteps = jnp.linspace(0, 999, num_steps + 1).round().astype(jnp.int32)[::-1][:-1]

    # Combine conditions for batched forward pass (HF approach)
    combined_condition = jnp.concatenate([condition, neg_condition], axis=0)

    # Initialize from noise
    noise_rng, rng = jax.random.split(rng)
    speech = jax.random.normal(noise_rng, (batch_size * 2, acoustic_vae_dim))

    # Denoising loop (mirrors HF sample_speech_tokens exactly)
    def loop_body(i, speech):
        t = timesteps[i]

        # Take first half and duplicate (for CFG) - HF line 722-723
        half = speech[:batch_size]
        combined = jnp.concatenate([half, half], axis=0)

        # Model forward pass - predicts v (HF line 724)
        t_batch = jnp.full((batch_size * 2,), t, dtype=jnp.int32)
        v_pred = diffusion_head(combined, t_batch, combined_condition)

        # Apply CFG to v_pred BEFORE converting to x0 (HF lines 725-727)
        # This is the critical difference!
        cond_v, uncond_v = jnp.split(v_pred, 2, axis=0)
        half_v = uncond_v + cfg_scale * (cond_v - uncond_v)
        v_pred = jnp.concatenate([half_v, half_v], axis=0)

        # Get alpha and sigma for current timestep (alpha_s, sigma_s in HF notation)
        alpha_s, sigma_s = get_alpha_sigma(t, alphas_cumprod)

        # Convert v-prediction to x0 prediction (dpmsolver++ with v_prediction)
        # HF scheduler line 584: x0_pred = alpha_t * sample - sigma_t * model_output
        x0_pred = alpha_s * combined - sigma_s * v_pred

        # DPM-Solver++ first order update (HF scheduler line 677)
        # Get alpha and sigma for next timestep (alpha_t, sigma_t in HF notation)
        timesteps_padded = jnp.concatenate([timesteps, jnp.array([0])])
        t_next = timesteps_padded[i + 1]
        alpha_t, sigma_t = get_alpha_sigma(t_next, alphas_cumprod)

        # Compute lambda values: lambda = log(alpha) - log(sigma)
        lambda_t = jnp.log(alpha_t + 1e-8) - jnp.log(sigma_t + 1e-8)
        lambda_s = jnp.log(alpha_s + 1e-8) - jnp.log(sigma_s + 1e-8)
        h = lambda_t - lambda_s

        # HF dpmsolver++ first-order update formula:
        # x_t = (sigma_t / sigma_s) * sample - (alpha_t * (exp(-h) - 1.0)) * x0_pred
        speech_next = (sigma_t / (sigma_s + 1e-8)) * speech - (
            alpha_t * (jnp.exp(-h) - 1.0)
        ) * x0_pred

        return speech_next

    # Run denoising loop
    speech = jax.lax.fori_loop(0, num_steps, loop_body, speech)

    # Return first half only
    return speech[:batch_size]
