"""JAX inference script for VibeVoice model"""

import argparse
import dataclasses
from functools import partial
import logging
import os
import time
from pathlib import Path
from typing import Optional, Tuple, NamedTuple

import jax

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update(
    "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
)

import jax.numpy as jnp
from flax import nnx
import numpy as np
import orbax.checkpoint as ocp

from vibevoice_jax import llm
from vibevoice_jax.config import load_config
from vibevoice_jax.model import (
    VibeVoiceConfig,
    VibeVoiceModel,
    create_vibevoice_model,
)
from vibevoice_jax.tokenizer import VibeVoiceTextTokenizer
from vibevoice_jax.processor import VibeVoiceInferenceProcessor
from vibevoice_jax.dpm_solver import sample_speech_latents_dpm_solver

# Configure logger
logger = logging.getLogger(__name__)


class JITCompiledModel(NamedTuple):
    """JIT-compiled model components for efficient inference"""

    # LLM
    llm_weights: llm.Weights
    llm_config: llm.Config

    # Tokenizers (as graphdef + state for JIT)
    acoustic_graphdef: nnx.GraphDef
    acoustic_state: nnx.State
    semantic_graphdef: nnx.GraphDef
    semantic_state: nnx.State

    # Connectors
    acoustic_conn_graphdef: nnx.GraphDef
    acoustic_conn_state: nnx.State
    semantic_conn_graphdef: nnx.GraphDef
    semantic_conn_state: nnx.State

    # Diffusion head
    diffusion_graphdef: nnx.GraphDef
    diffusion_state: nnx.State

    # Scaling factors and dimensions
    speech_scaling_factor: float
    speech_bias_factor: float
    acoustic_vae_dim: int


class GenerationState(NamedTuple):
    """State for autoregressive generation loop"""

    tokens: jnp.ndarray  # [batch, seq_len] accumulated tokens
    cache: llm.KVCache  # KV cache
    finished: jnp.ndarray  # [batch] boolean flags
    step: int  # current step


def prepare_jit_model(
    model: VibeVoiceModel, config: VibeVoiceConfig
) -> JITCompiledModel:
    """Prepare model for JIT compilation by extracting graphdefs and states"""

    # Split model components into graphdef + state for JIT
    acoustic_graphdef, acoustic_state = nnx.split(model.acoustic_tokenizer)
    semantic_graphdef, semantic_state = nnx.split(model.semantic_tokenizer)
    acoustic_conn_graphdef, acoustic_conn_state = nnx.split(model.acoustic_connector)
    semantic_conn_graphdef, semantic_conn_state = nnx.split(model.semantic_connector)
    diffusion_graphdef, diffusion_state = nnx.split(model.diffusion_head)

    return JITCompiledModel(
        llm_weights=model.llm_weights.value,  # Unwrap Variable
        llm_config=config.llm_config,
        acoustic_graphdef=acoustic_graphdef,
        acoustic_state=acoustic_state,
        semantic_graphdef=semantic_graphdef,
        semantic_state=semantic_state,
        acoustic_conn_graphdef=acoustic_conn_graphdef,
        acoustic_conn_state=acoustic_conn_state,
        semantic_conn_graphdef=semantic_conn_graphdef,
        semantic_conn_state=semantic_conn_state,
        diffusion_graphdef=diffusion_graphdef,
        diffusion_state=diffusion_state,
        speech_scaling_factor=model.speech_scaling_factor,
        speech_bias_factor=model.speech_bias_factor,
        acoustic_vae_dim=config.acoustic_vae_dim,
    )


@jax.jit
def prefill(
    input_ids: jnp.ndarray,
    llm_weights: llm.Weights,
    cache: llm.KVCache,
    llm_config: llm.Config,
) -> Tuple[jnp.ndarray, jnp.ndarray, llm.KVCache]:
    """JIT-compiled prefill step - returns (next_tokens, logits, cache)"""
    return llm.prefill(input_ids, llm_weights, cache, llm_config)


@jax.jit
def decode_step(
    curr_token: jnp.ndarray,
    llm_weights: llm.Weights,
    cache: llm.KVCache,
    llm_config: llm.Config,
) -> Tuple[jnp.ndarray, llm.KVCache]:
    """JIT-compiled decode step"""
    return llm.decode_step(curr_token, llm_weights, cache, llm_config)


@partial(jax.jit, static_argnames=["valid_tokens"])
def sample_next_token(
    logits: jnp.ndarray,
    finished: jnp.ndarray,
    eos_token_id: int,
    valid_tokens: Optional[Tuple[int, ...]] = None,
) -> jnp.ndarray:
    """JIT-compiled token sampling (greedy) with optional token constraints

    Args:
        logits: [batch, vocab] or [batch, seq, vocab]
        finished: [batch] boolean flags
        eos_token_id: EOS token ID
        valid_tokens: Optional tuple of valid token IDs to constrain generation
    """
    # Extract last position logits if 3D
    if logits.ndim == 3:
        logits = logits[:, -1, :]

    # Apply token constraints if provided
    if valid_tokens is not None:
        # Create mask for valid tokens
        mask = jnp.full_like(logits, float("-inf"))
        valid_indices = jnp.array(valid_tokens)
        mask = mask.at[:, valid_indices].set(0.0)
        logits = logits + mask

    next_token = jnp.argmax(logits, axis=-1)
    next_token = jnp.where(finished, eos_token_id, next_token)
    return next_token


@jax.jit
def decode_audio(
    acoustic_latents: jnp.ndarray,
    acoustic_graphdef: nnx.GraphDef,
    acoustic_state: nnx.State,
    scaling_factor: float,
    bias_factor: float,
) -> jnp.ndarray:
    """JIT-compiled audio decoding from acoustic latents"""
    # Reconstruct acoustic tokenizer
    acoustic_tokenizer = nnx.merge(acoustic_graphdef, acoustic_state)

    # Reverse scaling: latent = (scaled_latent + bias) * scaling
    # So: scaled_latent = (latent / scaling) - bias
    scaled_latents = (acoustic_latents / scaling_factor) - bias_factor

    # Decode acoustic latents to audio
    # acoustic_latents: [batch, acoustic_vae_dim]
    # Need to add time dimension and transpose to [batch, channels=acoustic_vae_dim, time=1]
    latents_3d = scaled_latents[:, :, None]  # [batch, acoustic_vae_dim, 1]
    audio = acoustic_tokenizer.decode(latents_3d)
    return audio


@jax.jit
def encode_audio_semantic(
    audio: jnp.ndarray,
    semantic_graphdef: nnx.GraphDef,
    semantic_state: nnx.State,
) -> jnp.ndarray:
    """JIT-compiled semantic feature encoding"""
    # Reconstruct tokenizer
    semantic_tokenizer = nnx.merge(semantic_graphdef, semantic_state)

    # Encode to semantic latents
    encoder_output = semantic_tokenizer.encode(audio)
    return encoder_output.mean


@jax.jit
def combine_speech_embeddings(
    speech_latents: jnp.ndarray,
    semantic_features: jnp.ndarray,
    acoustic_conn_graphdef: nnx.GraphDef,
    acoustic_conn_state: nnx.State,
    semantic_conn_graphdef: nnx.GraphDef,
    semantic_conn_state: nnx.State,
) -> jnp.ndarray:
    """JIT-compiled speech embedding combination"""
    # Reconstruct connectors
    acoustic_conn = nnx.merge(acoustic_conn_graphdef, acoustic_conn_state)
    semantic_conn = nnx.merge(semantic_conn_graphdef, semantic_conn_state)

    # Get embeddings
    acoustic_embed = acoustic_conn(speech_latents)
    semantic_embed = semantic_conn(semantic_features)

    return acoustic_embed + semantic_embed


def process_speech_inputs(
    speech_audio: jnp.ndarray,
    speech_mask: jnp.ndarray,
    acoustic_graphdef: nnx.GraphDef,
    acoustic_state: nnx.State,
    acoustic_conn_graphdef: nnx.GraphDef,
    acoustic_conn_state: nnx.State,
    scaling_factor: float,
    bias_factor: float,
) -> jnp.ndarray:
    """Process speech inputs (not JIT-compiled due to dynamic shapes)

    Args:
        speech_audio: [num_audios, audio_len] audio waveforms
        speech_mask: [total_vae_tok_len] boolean mask for valid speech tokens
        acoustic_graphdef: GraphDef of acoustic tokenizer
        acoustic_state: State of acoustic tokenizer
        acoustic_conn_graphdef: GraphDef of acoustic connector
        acoustic_conn_state: State of acoustic connector
        scaling_factor: Speech scaling factor
        bias_factor: Speech bias factor

    Returns:
        speech_embeds: [num_valid_speech_tokens, hidden_size] speech embeddings
    """
    # Reconstruct models
    acoustic_tokenizer = nnx.merge(acoustic_graphdef, acoustic_state)
    acoustic_conn = nnx.merge(acoustic_conn_graphdef, acoustic_conn_state)

    # Process all audio samples together
    all_features = []

    for i, audio in enumerate(speech_audio):
        # Encode audio to acoustic latents
        # audio: [audio_len] -> need [1, 1, audio_len] for encoder
        audio_3d = audio[None, None, :]
        encoder_output = acoustic_tokenizer.encode(audio_3d)

        # Sample from distribution like HF does (adds noise based on std_dist_type)
        # Note: Using deterministic seed per audio for reproducibility
        sample_rng = jax.random.key(i)
        acoustic_latents, _ = encoder_output.sample(
            sample_rng, dist_type=acoustic_tokenizer.config.std_dist_type
        )  # [1, time_steps, vae_dim]

        # Apply scaling and bias: scaled = (latent + bias) * scaling
        scaled_latents = (acoustic_latents + bias_factor) * scaling_factor

        # acoustic_latents is already [1, time_steps, vae_dim], no transpose needed!
        all_features.append(
            scaled_latents[0]
        )  # Remove batch dim -> [time_steps, vae_dim]

    # Concatenate all features: [total_time_steps, vae_dim]
    concatenated_features = jnp.concatenate(all_features, axis=0)

    # Pass through connector: [1, total_time_steps, hidden_size]
    acoustic_connected = acoustic_conn(concatenated_features[None, :, :])

    # Apply mask to filter to valid positions: [num_valid_tokens, hidden_size]
    # This matches HF: acoustic_connected = self.model.acoustic_connector(acoustic_features)[speech_masks.cpu()]
    speech_embeds = acoustic_connected[0][speech_mask]

    return speech_embeds


@jax.jit
def forward_with_hidden_states(
    input_embeds: jnp.ndarray,
    segment_ids: jnp.ndarray,
    llm_weights: llm.Weights,
    cache: llm.KVCache,
    llm_config: llm.Config,
) -> Tuple[jnp.ndarray, llm.KVCache, jnp.ndarray]:
    """Forward pass returning logits, cache, and last hidden states"""
    # input_embeds is already [B, T, D]
    x = input_embeds
    positions = llm.segment_ids_to_positions(segment_ids)

    if cache is not None:
        positions = cache.fill_len()[:, None] + positions

    sin, cos = llm._generate_pos_embeddings(positions, llm_config.head_dim, llm_config)
    sin, cos = sin.astype(llm_config.dtype), cos.astype(llm_config.dtype)

    all_cache_updates = []
    for idx, layer in enumerate(llm_weights.layers):
        x, cache_updates = llm.forward_layer(
            x, segment_ids, layer, sin, cos, idx, llm_config, cache
        )
        all_cache_updates.append(cache_updates)

    # Apply final norm before saving hidden states
    x = llm.rms_norm(x, llm_weights.gamma_final)

    # Save hidden states after final norm (matches HF implementation)
    hidden_states = x

    logits = jnp.einsum("btd,dv->btv", x, llm_weights.lm_head)

    if llm.is_type(cache, llm.KVCache):
        cache.k, cache.v = (
            [z[0] for z in all_cache_updates],
            [z[1] for z in all_cache_updates],
        )
        new_iter = (
            jnp.maximum(0, cache.iter)
            + jnp.max(llm._length_minus_right_padding(segment_ids))
        ) % cache.size
        cache = dataclasses.replace(cache, iter=new_iter)

    return logits, cache, hidden_states


def generate_speech(
    jit_model: JITCompiledModel,
    input_ids: jnp.ndarray,
    tokenizer,
    speech_audio: list[np.ndarray],
    speech_mask: np.ndarray,
    speech_input_mask: np.ndarray,
    max_new_tokens: int = 1000,
    cfg_scale: float = 1.3,
    compute_dtype: jnp.dtype = jnp.float32,
    rng_key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, list[jnp.ndarray]]:
    """Generate speech from text prompt with full audio generation

    Args:
        jit_model: JIT-compiled model components
        input_ids: Token IDs [batch, seq_len]
        tokenizer: Tokenizer for special tokens
        speech_audio: Optional list of voice audio arrays for cloning
        speech_mask: Optional [total_vae_tok_len] boolean mask for speech diffusion tokens
        speech_input_mask: Optional [batch, seq_len] boolean mask indicating speech positions
        max_new_tokens: Maximum number of tokens to generate
        cfg_scale: CFG scale for speech generation
        compute_dtype: Compute dtype for the model
        rng_key: Random key

    Returns:
        Generated tokens and list of audio chunks
    """
    if rng_key is None:
        rng_key = jax.random.key(0)

    batch_size = input_ids.shape[0]

    # Get special token IDs
    eos_token_id = tokenizer.eos_token_id
    speech_start_id = tokenizer.speech_start_id
    speech_diffusion_id = tokenizer.speech_diffusion_id
    speech_end_id = tokenizer.speech_end_id

    # Define valid tokens for generation (token constraints like HF)
    valid_tokens = tuple(
        [
            speech_start_id,
            speech_end_id,
            speech_diffusion_id,
            eos_token_id,
        ]
    )

    # Initialize cache
    cache_rng, rng_key = jax.random.split(rng_key)
    cache = llm.KVCache.init(cache_rng, jit_model.llm_config, batch_size)

    # Process speech inputs if provided
    if (
        speech_audio is not None
        and speech_mask is not None
        and speech_input_mask is not None
    ):
        # Pad audio to same length
        max_audio_len = max(audio.shape[0] for audio in speech_audio)
        padded_audio = jnp.zeros(
            (len(speech_audio), max_audio_len), dtype=compute_dtype
        )
        for i, audio in enumerate(speech_audio):
            padded_audio = padded_audio.at[i, : audio.shape[0]].set(audio)

        # Process speech inputs - returns [num_valid_tokens, hidden_size]
        speech_embeds = process_speech_inputs(
            padded_audio,
            jnp.array(speech_mask),
            jit_model.acoustic_graphdef,
            jit_model.acoustic_state,
            jit_model.acoustic_conn_graphdef,
            jit_model.acoustic_conn_state,
            jit_model.speech_scaling_factor,
            jit_model.speech_bias_factor,
        )

        # Get regular embeddings
        inputs_embeds = jit_model.llm_weights.embedding.at[input_ids, :].get()

        # Insert speech embeddings at masked positions
        # This matches HF: inputs_embeds[speech_input_mask] = speech_embeds
        speech_input_mask_jax = jnp.array(speech_input_mask)  # [batch, seq_len]
        # Cast to match dtype to avoid scatter warning
        speech_embeds_casted = speech_embeds.astype(inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.at[speech_input_mask_jax].set(
            speech_embeds_casted
        )

        # Prefill with custom embeddings
        segment_ids = jnp.ones((batch_size, input_ids.shape[1]), dtype=jnp.int32)
        logits, cache, _ = forward_with_hidden_states(
            inputs_embeds,
            segment_ids,
            jit_model.llm_weights,
            cache,
            jit_model.llm_config,
        )

    # Initialize tokens with input
    tokens = input_ids

    # Initialize generation state
    finished = jnp.zeros((batch_size,), dtype=jnp.bool_)
    audio_chunks = [[] for _ in range(batch_size)]
    inputs_embeds = None  # Will hold custom embeddings for speech tokens

    # Initialize negative cache for CFG
    neg_cache_rng, rng_key = jax.random.split(rng_key)
    neg_cache = llm.KVCache.init(neg_cache_rng, jit_model.llm_config, batch_size)
    neg_input_ids = jnp.full((batch_size, 1), speech_start_id, dtype=jnp.int32)

    # Prefill negative cache
    _, _, neg_cache = prefill(
        neg_input_ids, jit_model.llm_weights, neg_cache, jit_model.llm_config
    )

    # Track statistics for debugging
    speech_token_count = 0

    # Autoregressive generation loop
    for step in range(max_new_tokens):
        if finished.all():
            logger.info(f"All samples finished at step {step}")
            break

        # Prepare input (embeddings or tokens)
        segment_ids = jnp.ones((batch_size, 1), dtype=jnp.int32)

        # Forward pass - use custom embeddings if available from previous step
        if inputs_embeds is None:
            curr_token = tokens[:, -1:]
            input_embeds = jit_model.llm_weights.embedding.at[curr_token, :].get()
        else:
            # Use custom embeddings from previous step (e.g., speech diffusion embeddings)
            input_embeds = inputs_embeds

        logits, cache, hidden_states = forward_with_hidden_states(
            input_embeds,
            segment_ids,
            jit_model.llm_weights,
            cache,
            jit_model.llm_config,
        )

        # Sample next token with constraints (deterministic greedy, no RNG needed)
        next_token = sample_next_token(logits, finished, eos_token_id, valid_tokens)

        # Count speech tokens
        is_speech_token = (
            (next_token == speech_start_id)
            | (next_token == speech_diffusion_id)
            | (next_token == speech_end_id)
        )
        if is_speech_token.any():
            speech_token_count += int(is_speech_token.sum())

        # Update finished flags for EOS
        is_eos = next_token == eos_token_id
        finished = finished | is_eos

        # Append token
        tokens = jnp.concatenate([tokens, next_token[:, None]], axis=-1)

        # Handle speech_start tokens - refresh negative cache
        is_speech_start = (next_token == speech_start_id) & ~finished
        if is_speech_start.any():
            # For simplicity, reinitialize entire negative cache
            # In full implementation, would selectively reset per-sample
            neg_reset_rng, rng_key = jax.random.split(rng_key)
            neg_cache = llm.KVCache.init(
                neg_reset_rng, jit_model.llm_config, batch_size
            )
            neg_input_ids = jnp.full((batch_size, 1), speech_start_id, dtype=jnp.int32)
            # Prefill negative cache
            _, _, neg_cache = prefill(
                neg_input_ids, jit_model.llm_weights, neg_cache, jit_model.llm_config
            )

        # Prepare inputs_embeds for next iteration
        # Initialize with default embeddings for all tokens
        next_inputs_embeds = jit_model.llm_weights.embedding.at[
            next_token[:, None], :
        ].get()  # [batch, 1, hidden_size]

        # Handle speech diffusion tokens
        is_speech_diffusion = (next_token == speech_diffusion_id) & ~finished

        if is_speech_diffusion.any():
            # Get indices of samples generating speech
            speech_indices = jnp.where(is_speech_diffusion)[0]

            # Get positive conditioning from current hidden states
            positive_condition = hidden_states[:, -1, :]  # [batch, hidden_size]

            # Forward negative prompt for CFG
            neg_token = next_token[:, None]  # Use same token for negative
            neg_embeds = jit_model.llm_weights.embedding.at[neg_token, :].get()
            neg_segment_ids = jnp.ones_like(neg_token)
            _, neg_cache, neg_hidden_states = forward_with_hidden_states(
                neg_embeds,
                neg_segment_ids,
                jit_model.llm_weights,
                neg_cache,
                jit_model.llm_config,
            )

            negative_condition = neg_hidden_states[:, -1, :]  # [batch, hidden_size]

            # Sample speech latents using diffusion
            diffusion_rng, rng_key = jax.random.split(rng_key)
            speech_latents = sample_speech_latents_dpm_solver(
                positive_condition,
                negative_condition,
                jit_model.diffusion_graphdef,
                jit_model.diffusion_state,
                diffusion_rng,
                cfg_scale,
                acoustic_vae_dim=jit_model.acoustic_vae_dim,
            )  # [batch, acoustic_vae_dim]

            # Decode acoustic latents to audio
            audio_chunk = decode_audio(
                speech_latents,
                jit_model.acoustic_graphdef,
                jit_model.acoustic_state,
                jit_model.speech_scaling_factor,
                jit_model.speech_bias_factor,
            )  # [batch, 1, time]

            # Store audio chunks
            for idx in speech_indices:
                if idx < batch_size:
                    audio_chunks[idx].append(np.array(audio_chunk[idx]))

            # Re-encode audio to semantic features
            semantic_features = encode_audio_semantic(
                audio_chunk,
                jit_model.semantic_graphdef,
                jit_model.semantic_state,
            )  # [batch, seq_len, semantic_vae_dim]

            # Combine acoustic and semantic embeddings
            speech_embeds = combine_speech_embeddings(
                speech_latents[:, None, :],  # acoustic latents
                semantic_features,  # semantic features
                jit_model.acoustic_conn_graphdef,
                jit_model.acoustic_conn_state,
                jit_model.semantic_conn_graphdef,
                jit_model.semantic_conn_state,
            )  # [batch, 1, hidden_size]

            # Update embeddings for diffusion indices (matching HF line 691)
            # Cast to match dtype of next_inputs_embeds to avoid dtype mismatch warning
            speech_embeds_casted = speech_embeds.astype(next_inputs_embeds.dtype)
            next_inputs_embeds = next_inputs_embeds.at[speech_indices].set(
                speech_embeds_casted[speech_indices]
            )

        # Set inputs_embeds for next iteration (matching HF line 694)
        inputs_embeds = next_inputs_embeds

        if step > 0 and step % 100 == 0:
            logger.debug(f"Step {step}/{max_new_tokens}")

    # Log generation statistics
    num_generated = tokens.shape[1] - input_ids.shape[1]
    logger.info(
        f"Generated {num_generated} tokens ({speech_token_count} speech tokens)"
    )

    total_audio = sum(len(chunks) for chunks in audio_chunks)
    if total_audio > 0:
        logger.info(f"Generated {total_audio} audio chunks")
    else:
        logger.warning("No audio generated")

    return tokens, audio_chunks


def load_checkpoint(checkpoint_dir: Path, model: VibeVoiceModel):
    """Load model checkpoint

    Args:
        checkpoint_dir: Directory containing checkpoint
        model: Initialized model to load weights into
    """
    checkpointer = ocp.StandardCheckpointer()
    state = checkpointer.restore(checkpoint_dir.absolute().as_posix(), nnx.state(model))
    nnx.update(model, state)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="VibeVoice JAX Inference")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/media/data/projects/VibeVoice-1.5B",
        help="Path to the model checkpoint directory",
    )
    parser.add_argument(
        "--txt_path",
        type=str,
        default="sample.txt",
        help="Path to the txt file containing the script",
    )
    parser.add_argument(
        "--voice",
        type=str,
        nargs="+",
        default=None,
        help="Path(s) to voice audio file(s) for cloning (optional). Can specify multiple voices for different speakers, e.g., --voice voice1.wav voice2.wav",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory to save output audio files",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=1.3,
        help="CFG (Classifier-Free Guidance) scale for generation (default: 1.3)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1000,
        help="Maximum number of tokens to generate (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--weights_dir",
        type=str,
        default="weights/VibeVoice-1.5B",
        help="Directory containing Orbax checkpoint (default: weights)",
    )
    parser.add_argument(
        "--compute_dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Compute dtype for the model (default: float32)",
    )
    return parser.parse_args()


def main():
    """Main inference script"""

    args = parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )

    ckpt_path = Path(args.model_path)
    config = load_config(ckpt_path)

    logger.info("=" * 60)
    logger.info("VibeVoice JAX Inference")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_path}")
    logger.info(f"Script: {args.txt_path}")
    if args.voice:
        if isinstance(args.voice, list) and len(args.voice) > 1:
            logger.info(f"Voices: {len(args.voice)} speakers")
        else:
            voice_str = args.voice[0] if isinstance(args.voice, list) else args.voice
            logger.info(f"Voice: {voice_str}")
    logger.info(
        f"Output: {args.output_dir} | CFG: {args.cfg_scale} | Max tokens: {args.max_new_tokens}"
    )
    logger.info("=" * 60)

    # Create model
    logger.info("[1/5] Initializing model...")
    # Initialize with new JAX random API
    rng_key = jax.random.key(args.seed)
    init_rng, rng_key = jax.random.split(rng_key)

    llm_weights = llm.Weights.init(init_rng, config.llm_config)
    # Flax nnx.Rngs still needs integer seed
    rng = nnx.Rngs(args.seed)
    model = create_vibevoice_model(config, llm_weights, rng)
    logger.info("Model initialized")

    # Load weights from Orbax checkpoint
    logger.info("[2/5] Loading checkpoint...")
    orbax_path = Path(args.weights_dir)
    if not orbax_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {orbax_path}. "
            f"Run scripts/convert_weights.py to convert HuggingFace weights."
        )
    load_checkpoint(orbax_path, model)
    logger.info(f"Loaded from {orbax_path}")

    # Prepare JIT-compiled model
    logger.info("[3/5] Preparing JIT model...")
    jit_model = prepare_jit_model(model, config)

    # Load tokenizer
    logger.info("[4/5] Loading tokenizer...")
    from transformers import AutoTokenizer

    # Load the Tokenizer base
    base_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

    # And use it to add some custom tokens
    tokenizer = VibeVoiceTextTokenizer(
        base_tokenizer,
        speech_start_id=151652,
        speech_diffusion_id=151654,
        speech_end_id=151653,
    )

    processor = VibeVoiceInferenceProcessor(
        tokenizer=tokenizer,
        speech_tok_compress_ratio=3200,
        audio_sampling_rate=24000,
        normalize_audio=True,
    )

    logger.info(f"Tokenizer loaded (vocab size: {len(tokenizer)})")

    # Generate
    logger.info("[5/5] Running inference...")
    logger.info("-" * 60)

    # Read script
    if not Path(args.txt_path).exists():
        raise FileNotFoundError(f"Script file not found: {args.txt_path}")

    prompt = open(args.txt_path, "r").read()
    logger.info(f"Prompt: {prompt[:150]}{'...' if len(prompt) > 150 else ''}")

    # Voice input (optional) - supports multiple voices
    voice_audio_paths = None
    if args.voice:
        if isinstance(args.voice, list):
            voice_audio_paths = [Path(v) for v in args.voice]
            # Validate all voice files exist
            for i, voice_path in enumerate(voice_audio_paths):
                if not voice_path.exists():
                    raise FileNotFoundError(
                        f"Voice file not found for Speaker {i}: {voice_path}"
                    )
        else:
            voice_audio_paths = [Path(args.voice)]
            if not voice_audio_paths[0].exists():
                raise FileNotFoundError(f"Voice file not found: {voice_audio_paths[0]}")

    # Encode prompt using processor
    input_ids, _, speech_audio, speech_mask, speech_input_mask = (
        processor.encode_prompt(prompt, voice_audio_paths=voice_audio_paths)
    )
    if speech_audio is not None:
        num_voices = len(speech_audio) if isinstance(speech_audio, list) else 1
        if num_voices > 1:
            logger.info(
                f"Using {num_voices} voice samples ({speech_mask.sum()} diffusion tokens)"
            )
        else:
            logger.info(f"Using voice sample ({speech_mask.sum()} diffusion tokens)")
    else:
        logger.info("Using default voice (no cloning)")

    # Use set_mesh for proper context
    jax.sharding.set_mesh(config.llm_config.mesh)

    start_time = time.time()
    tokens, audio_chunks = generate_speech(
        jit_model,
        jnp.array(input_ids),
        tokenizer,
        speech_audio=speech_audio,
        speech_mask=speech_mask,
        speech_input_mask=speech_input_mask,
        max_new_tokens=args.max_new_tokens,
        cfg_scale=args.cfg_scale,
        compute_dtype=args.compute_dtype,
        rng_key=rng_key,
    )

    generation_time = time.time() - start_time

    logger.info("-" * 60)

    # Decode response
    input_tokens = input_ids.shape[1]
    generated_tokens = tokens.shape[1] - input_tokens

    if audio_chunks and audio_chunks[0]:
        os.makedirs(args.output_dir, exist_ok=True)

        # Generate output filename
        txt_filename = os.path.splitext(os.path.basename(args.txt_path))[0]
        output_audio_path = os.path.join(
            args.output_dir, f"{txt_filename}_generated.wav"
        )

        processor.save_audio(audio_chunks[0], output_audio_path, sampling_rate=24000)

        # Calculate metrics
        sample_rate = 24000
        total_samples = sum(
            chunk.shape[-1] if chunk.ndim >= 1 else len(chunk)
            for chunk in audio_chunks[0]
        )
        audio_duration = total_samples / sample_rate
        rtf = audio_duration / generation_time if generation_time > 0 else float("inf")

        # Log summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("GENERATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Output: {output_audio_path}")
        logger.info(
            f"Tokens: {input_tokens} input + {generated_tokens} generated = {tokens.shape[1]} total"
        )
        logger.info(f"Audio: {audio_duration:.2f}s ({len(audio_chunks[0])} chunks)")
        logger.info(f"Time: {generation_time:.2f}s (RTF: {rtf:.2f}x)")
        logger.info("=" * 60)
    else:
        logger.warning("No audio generated")


if __name__ == "__main__":
    main()
