"""Utilities for converting and saving VibeVoice weights between PyTorch and JAX"""

import numpy as np
import jax.numpy as jnp
from flax import nnx, serialization
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from vibevoice_jax import llm


def convert_conv_weight(torch_weight):
    """Convert PyTorch Conv weight to JAX format
    PyTorch: [out_channels, in_channels, kernel_size]
    JAX: [kernel_size, in_channels, out_channels]
    """
    weight = torch_weight.detach().cpu().float().numpy()
    return jnp.array(np.transpose(weight, (2, 1, 0)))


def convert_conv_transpose_weight(torch_weight):
    """Convert PyTorch ConvTranspose weight to JAX format
    PyTorch ConvTranspose: [in_channels, out_channels, kernel_size]
    JAX ConvTranspose: [kernel_size, in_channels, out_channels]
    IMPORTANT: JAX ConvTranspose applies kernel in reverse order, so we flip
    """
    weight = torch_weight.detach().cpu().float().numpy()
    # Transpose to JAX format
    weight_transposed = np.transpose(weight, (2, 0, 1))
    # Flip kernel dimension to match PyTorch behavior
    weight_flipped = np.flip(weight_transposed, axis=0)
    return jnp.array(weight_flipped)


def convert_linear_weight(torch_weight):
    """Convert PyTorch Linear weight to JAX format
    PyTorch: [out_features, in_features]
    JAX: [in_features, out_features]
    """
    weight = torch_weight.detach().cpu().float().numpy()
    return jnp.array(np.transpose(weight, (1, 0)))


def convert_bias(torch_bias):
    """Convert bias to JAX"""
    return jnp.array(torch_bias.detach().cpu().float().numpy())


def copy_conv(torch_conv, jax_conv):
    """Copy Conv layer"""
    # Get the target dtype from the JAX conv layer
    target_dtype = jax_conv.kernel.value.dtype
    jax_conv.kernel.value = convert_conv_weight(torch_conv.weight).astype(target_dtype)
    if hasattr(torch_conv, "bias") and torch_conv.bias is not None:
        jax_conv.bias.value = convert_bias(torch_conv.bias).astype(target_dtype)


def copy_conv_transpose(torch_conv, jax_conv):
    """Copy ConvTranspose layer"""
    # Get the target dtype from the JAX conv layer
    target_dtype = jax_conv.kernel.value.dtype
    jax_conv.kernel.value = convert_conv_transpose_weight(torch_conv.weight).astype(
        target_dtype
    )
    if hasattr(torch_conv, "bias") and torch_conv.bias is not None:
        jax_conv.bias.value = convert_bias(torch_conv.bias).astype(target_dtype)


def copy_linear(torch_linear, jax_linear):
    """Copy Linear layer"""
    # Get the target dtype from the JAX linear layer
    target_dtype = jax_linear.kernel.value.dtype
    jax_linear.kernel.value = convert_linear_weight(torch_linear.weight).astype(
        target_dtype
    )
    if hasattr(torch_linear, "bias") and torch_linear.bias is not None:
        jax_linear.bias.value = convert_bias(torch_linear.bias).astype(target_dtype)


def copy_norm(torch_norm, jax_norm):
    """Copy normalization layer (PyTorch weight -> JAX scale)"""
    if hasattr(torch_norm, "weight") and torch_norm.weight is not None:
        weight = convert_bias(torch_norm.weight)
        if hasattr(jax_norm, "scale"):
            target_dtype = jax_norm.scale.value.dtype
            jax_norm.scale.value = weight.astype(target_dtype)
        elif hasattr(jax_norm, "norm") and hasattr(jax_norm.norm, "scale"):
            target_dtype = jax_norm.norm.scale.value.dtype
            jax_norm.norm.scale.value = weight.astype(target_dtype)
        else:
            print(
                f"Warning: Could not copy norm weight, JAX norm has: {[x for x in dir(jax_norm) if not x.startswith('_')][:10]}"
            )


def copy_block(torch_block, jax_block):
    """Copy Block1D layer"""
    copy_norm(torch_block.norm, jax_block.norm)
    copy_norm(torch_block.ffn_norm, jax_block.ffn_norm)
    # PyTorch has mixer.conv -> NormConv1d -> actual conv
    copy_conv(torch_block.mixer.conv.conv.conv, jax_block.mixer.conv.conv)
    # PyTorch FFN has linear1 and linear2, JAX has fc1 and fc2
    copy_linear(torch_block.ffn.linear1, jax_block.ffn.fc1)
    copy_linear(torch_block.ffn.linear2, jax_block.ffn.fc2)

    if hasattr(torch_block, "gamma") and torch_block.gamma is not None:
        target_dtype = jax_block.gamma.value.dtype
        jax_block.gamma.value = convert_bias(torch_block.gamma).astype(target_dtype)
    if hasattr(torch_block, "ffn_gamma") and torch_block.ffn_gamma is not None:
        target_dtype = jax_block.ffn_gamma.value.dtype
        jax_block.ffn_gamma.value = convert_bias(torch_block.ffn_gamma).astype(
            target_dtype
        )


def convert_weights(torch_model, jax_model):
    """Convert all weights from PyTorch to JAX model"""

    # Encoder
    # Both PyTorch and JAX now have: downsample_layers[0]/downsamples[0] as stem
    # PyTorch encoder has: downsample_layers[i], stages[i]
    # JAX encoder has: downsamples[i], stage_blocks[i]

    # Copy stem and all stages
    for i in range(len(jax_model.encoder.stage_blocks)):
        t_down = torch_model.encoder.downsample_layers[i][
            0
        ]  # PyTorch uses Sequential wrapper
        t_blocks = torch_model.encoder.stages[i]
        j_down = jax_model.encoder.downsamples[i]
        j_blocks = jax_model.encoder.stage_blocks[i]

        copy_conv(t_down.conv.conv, j_down.conv)
        for t_block, j_block in zip(t_blocks, j_blocks):
            copy_block(t_block, j_block)

    copy_conv(torch_model.encoder.head.conv.conv, jax_model.encoder.head.conv)

    # Decoder (only if model has decoder)
    if hasattr(jax_model, "decoder") and hasattr(torch_model, "decoder"):
        # Both PyTorch and JAX now have: upsample_layers[0]/upsamples[0] as stem

        # Copy stem and all stages
        for i in range(len(jax_model.decoder.stage_blocks)):
            t_up = torch_model.decoder.upsample_layers[i][
                0
            ]  # PyTorch uses Sequential wrapper
            t_blocks = torch_model.decoder.stages[i]
            j_up = jax_model.decoder.upsamples[i]
            j_blocks = jax_model.decoder.stage_blocks[i]

            # First element is stem (SConv1d), rest are transpose convolutions
            if i == 0:
                copy_conv(t_up.conv.conv, j_up.conv)
            else:
                copy_conv_transpose(t_up.convtr.convtr, j_up.conv_transpose)
            for t_block, j_block in zip(t_blocks, j_blocks):
                copy_block(t_block, j_block)

        copy_conv(torch_model.decoder.head.conv.conv, jax_model.decoder.head.conv)


def save_weights(model, output_path):
    """Save JAX model weights to file"""
    state = nnx.state(model)
    with open(output_path, "wb") as f:
        f.write(serialization.to_bytes(state))


def load_weights(model, weights_path):
    """Load JAX model weights from file"""
    with open(weights_path, "rb") as f:
        state = serialization.from_bytes(nnx.state(model), f.read())
    nnx.update(model, state)


# LLM weight conversion utilities


def load_safetensors(model_dir: str) -> dict[str, Any]:
    """Load all safetensors files from a model directory.

    Args:
        model_dir: Path to directory containing safetensors files

    Returns:
        Dictionary mapping parameter names to numpy arrays
    """
    from pathlib import Path
    from safetensors import safe_open

    model_path = Path(model_dir)
    state_dict = {}

    # Find all safetensors files
    safetensor_files = sorted(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors files found in {model_dir}")

    for file_path in safetensor_files:
        with safe_open(file_path, framework="numpy") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

    return state_dict


def convert_vibevoice_llm_weights(
    state_dict: dict[str, Any], jax_weights: "llm.Weights"
) -> "llm.Weights":
    """Convert VibeVoice Qwen2.5 LLM weights from safetensors to JAX format.

    The VibeVoice model contains the LLM weights under the 'model.language_model.' prefix.

    Args:
        state_dict: Dictionary of weights loaded from safetensors
        jax_weights: JAX llm.Weights pytree structure

    Returns:
        Updated JAX llm.Weights pytree with converted weights
    """

    def to_jax(tensor):
        """Convert numpy array to JAX array"""
        return jnp.array(tensor)

    # Convert embedding
    jax_weights.embedding = to_jax(
        state_dict["model.language_model.embed_tokens.weight"]
    )

    # Convert layers
    for i, layer in enumerate(jax_weights.layers):
        prefix = f"model.language_model.layers.{i}"

        # Attention weights - Qwen uses q_proj, k_proj, v_proj, o_proj
        q_weight = to_jax(state_dict[f"{prefix}.self_attn.q_proj.weight"])
        k_weight = to_jax(state_dict[f"{prefix}.self_attn.k_proj.weight"])
        v_weight = to_jax(state_dict[f"{prefix}.self_attn.v_proj.weight"])
        o_weight = to_jax(state_dict[f"{prefix}.self_attn.o_proj.weight"])

        # Reshape from [out, in] to [in, heads, head_dim]
        embed_dim = q_weight.shape[1]
        num_q_heads = layer.q.shape[1]
        num_kv_heads = layer.k.shape[1]
        head_dim = layer.q.shape[2]

        layer.q = q_weight.T.reshape(embed_dim, num_q_heads, head_dim)
        layer.k = k_weight.T.reshape(embed_dim, num_kv_heads, head_dim)
        layer.v = v_weight.T.reshape(embed_dim, num_kv_heads, head_dim)

        # O projection: [heads, head_dim, embed]
        layer.o = o_weight.T.reshape(num_q_heads, head_dim, embed_dim)

        # Qwen2.5 has biases for QKV
        if f"{prefix}.self_attn.q_proj.bias" in state_dict:
            q_bias = to_jax(state_dict[f"{prefix}.self_attn.q_proj.bias"])
            k_bias = to_jax(state_dict[f"{prefix}.self_attn.k_proj.bias"])
            v_bias = to_jax(state_dict[f"{prefix}.self_attn.v_proj.bias"])

            layer.q_bias = q_bias.reshape(num_q_heads, head_dim)
            layer.k_bias = k_bias.reshape(num_kv_heads, head_dim)
            layer.v_bias = v_bias.reshape(num_kv_heads, head_dim)

        # FFN weights - Qwen uses gate_proj, up_proj, down_proj
        layer.w_gate = to_jax(state_dict[f"{prefix}.mlp.gate_proj.weight"]).T
        layer.w_up = to_jax(state_dict[f"{prefix}.mlp.up_proj.weight"]).T
        layer.w_down = to_jax(state_dict[f"{prefix}.mlp.down_proj.weight"]).T

        # RMS norms - Qwen uses input_layernorm and post_attention_layernorm
        # Convert to float32 to match PyTorch (stored as bfloat16 but PyTorch uses float32 for norms)
        layer.attn_pre_gamma = to_jax(
            state_dict[f"{prefix}.input_layernorm.weight"]
        ).astype(jnp.float32)
        layer.attn_post_gamma = to_jax(
            state_dict[f"{prefix}.post_attention_layernorm.weight"]
        ).astype(jnp.float32)

    # Final layer norm - also float32
    jax_weights.gamma_final = to_jax(
        state_dict["model.language_model.norm.weight"]
    ).astype(jnp.float32)

    # LM head (tied to embeddings in VibeVoice)
    # Use the embedding weights transposed
    jax_weights.lm_head = jax_weights.embedding.T

    return jax_weights


def load_vibevoice_llm_weights(
    model_dir: str, jax_weights: "llm.Weights"
) -> "llm.Weights":
    """Load VibeVoice LLM weights from safetensors and convert to JAX format.

    Args:
        model_dir: Path to VibeVoice model directory containing safetensors files
        jax_weights: JAX llm.Weights pytree structure to fill

    Returns:
        Updated JAX llm.Weights pytree with loaded weights
    """
    # Load all safetensors files
    state_dict = load_safetensors(model_dir)

    # Convert weights
    return convert_vibevoice_llm_weights(state_dict, jax_weights)


# Diffusion head weight conversion utilities


def copy_diffusion_linear(torch_linear, jax_linear):
    """Copy linear layer weights for diffusion head"""
    weight = torch_linear.weight.detach().cpu().numpy()
    # PyTorch: [out_features, in_features] -> JAX: [in_features, out_features]
    jax_linear.kernel.value = jnp.array(weight.T)


def copy_diffusion_rms_norm(torch_norm, jax_norm):
    """Copy RMSNorm layer weights for diffusion head (PyTorch weight -> JAX scale)"""
    if torch_norm.weight is not None:
        jax_norm.scale.value = jnp.array(torch_norm.weight.detach().cpu().numpy())


def copy_diffusion_timestep_embedder(torch_embedder, jax_embedder):
    """Copy TimestepEmbedder weights"""
    copy_diffusion_linear(torch_embedder.mlp[0], jax_embedder.linear1)
    copy_diffusion_linear(torch_embedder.mlp[2], jax_embedder.linear2)


def copy_diffusion_ffn(torch_ffn, jax_ffn):
    """Copy FeedForwardNetwork weights"""
    copy_diffusion_linear(torch_ffn.gate_proj, jax_ffn.gate_proj)
    copy_diffusion_linear(torch_ffn.up_proj, jax_ffn.up_proj)
    copy_diffusion_linear(torch_ffn.down_proj, jax_ffn.down_proj)


def copy_diffusion_head_layer(torch_layer, jax_layer):
    """Copy HeadLayer weights"""
    # FFN
    copy_diffusion_ffn(torch_layer.ffn, jax_layer.ffn)

    # Norm
    copy_diffusion_rms_norm(torch_layer.norm, jax_layer.norm)

    # AdaLN modulation
    copy_diffusion_linear(torch_layer.adaLN_modulation[1], jax_layer.modulation_linear)


def copy_diffusion_final_layer(torch_final, jax_final):
    """Copy FinalLayer weights"""
    # Linear
    copy_diffusion_linear(torch_final.linear, jax_final.linear)

    # AdaLN modulation
    copy_diffusion_linear(torch_final.adaLN_modulation[1], jax_final.modulation_linear)


def convert_diffusion_head_weights(torch_model, jax_model):
    """Convert all weights from PyTorch VibeVoiceDiffusionHead to JAX.

    Args:
        torch_model: PyTorch VibeVoiceDiffusionHead model
        jax_model: JAX VibeVoiceDiffusionHead model
    """
    # Copy projection layers
    copy_diffusion_linear(torch_model.noisy_images_proj, jax_model.noisy_images_proj)
    copy_diffusion_linear(torch_model.cond_proj, jax_model.cond_proj)

    # Copy timestep embedder
    copy_diffusion_timestep_embedder(torch_model.t_embedder, jax_model.t_embedder)

    # Copy intermediate layers
    for torch_layer, jax_layer in zip(torch_model.layers, jax_model.layers):
        copy_diffusion_head_layer(torch_layer, jax_layer)

    # Copy final layer
    copy_diffusion_final_layer(torch_model.final_layer, jax_model.final_layer)


# Complete VibeVoice model weight conversion


def _load_conv(state_dict, prefix, jax_conv, transpose_axes=(2, 1, 0)):
    """Helper to load conv weights with optional bias"""
    weight = state_dict[f"{prefix}.weight"]
    jax_conv.kernel.value = jnp.array(np.transpose(weight, transpose_axes))
    if f"{prefix}.bias" in state_dict:
        jax_conv.bias.value = jnp.array(state_dict[f"{prefix}.bias"])


def _load_linear(state_dict, prefix, jax_linear):
    """Helper to load linear weights with bias"""
    jax_linear.kernel.value = jnp.array(state_dict[f"{prefix}.weight"].T)
    jax_linear.bias.value = jnp.array(state_dict[f"{prefix}.bias"])


def _load_block(state_dict, prefix, jax_block):
    """Helper to load a Block1D"""
    jax_block.norm.scale.value = jnp.array(state_dict[f"{prefix}.norm.weight"])
    jax_block.ffn_norm.scale.value = jnp.array(state_dict[f"{prefix}.ffn_norm.weight"])
    _load_conv(state_dict, f"{prefix}.mixer.conv.conv.conv", jax_block.mixer.conv.conv)
    _load_linear(state_dict, f"{prefix}.ffn.linear1", jax_block.ffn.fc1)
    _load_linear(state_dict, f"{prefix}.ffn.linear2", jax_block.ffn.fc2)
    jax_block.gamma.value = jnp.array(state_dict[f"{prefix}.gamma"])
    jax_block.ffn_gamma.value = jnp.array(state_dict[f"{prefix}.ffn_gamma"])


def load_tokenizer_encoder_weights(state_dict: dict, jax_encoder, prefix: str):
    """Load tokenizer encoder weights from safetensors.

    Args:
        state_dict: Dictionary of weights from safetensors
        jax_encoder: JAX encoder model (Encoder1D)
        prefix: Prefix for keys (e.g., "model.acoustic_tokenizer.encoder")
    """
    for stage_idx, stage_blocks in enumerate(jax_encoder.stage_blocks):
        # Load downsample conv
        _load_conv(
            state_dict,
            f"{prefix}.downsample_layers.{stage_idx}.0.conv.conv",
            jax_encoder.downsamples[stage_idx].conv,
        )
        # Load stage blocks
        for block_idx, jax_block in enumerate(stage_blocks):
            _load_block(
                state_dict, f"{prefix}.stages.{stage_idx}.{block_idx}", jax_block
            )

    # Load head conv
    _load_conv(state_dict, f"{prefix}.head.conv.conv", jax_encoder.head.conv)


def load_tokenizer_decoder_weights(state_dict: dict, jax_decoder, prefix: str):
    """Load tokenizer decoder weights from safetensors.

    Args:
        state_dict: Dictionary of weights from safetensors
        jax_decoder: JAX decoder model (Decoder1D)
        prefix: Prefix for keys (e.g., "model.acoustic_tokenizer.decoder")
    """
    for stage_idx, stage_blocks in enumerate(jax_decoder.stage_blocks):
        # Load upsample layer
        if stage_idx == 0:
            # First stage uses regular conv (stem)
            _load_conv(
                state_dict,
                f"{prefix}.upsample_layers.{stage_idx}.0.conv.conv",
                jax_decoder.upsamples[stage_idx].conv,
            )
        else:
            # Other stages use transpose conv with flipped kernel
            _load_conv(
                state_dict,
                f"{prefix}.upsample_layers.{stage_idx}.0.convtr.convtr",
                jax_decoder.upsamples[stage_idx].conv_transpose,
                transpose_axes=(2, 0, 1),  # Will be flipped in _load_conv
            )
            # Flip kernel dimension for ConvTranspose
            kernel = jax_decoder.upsamples[stage_idx].conv_transpose.kernel.value
            jax_decoder.upsamples[stage_idx].conv_transpose.kernel.value = jnp.flip(
                kernel, axis=0
            )

        # Load stage blocks
        for block_idx, jax_block in enumerate(stage_blocks):
            _load_block(
                state_dict, f"{prefix}.stages.{stage_idx}.{block_idx}", jax_block
            )

    # Load head conv
    _load_conv(state_dict, f"{prefix}.head.conv.conv", jax_decoder.head.conv)


def _load_linear_no_bias(state_dict, prefix, jax_linear):
    """Helper to load linear weights without bias"""
    jax_linear.kernel.value = jnp.array(state_dict[f"{prefix}.weight"].T)


def load_diffusion_head_weights(
    state_dict: dict, jax_diffusion_head, prefix: str = "model.prediction_head"
):
    """Load diffusion head weights from safetensors.

    Args:
        state_dict: Dictionary of weights from safetensors
        jax_diffusion_head: JAX VibeVoiceDiffusionHead model
        prefix: Prefix for keys
    """
    # Load projection layers
    _load_linear_no_bias(
        state_dict, f"{prefix}.noisy_images_proj", jax_diffusion_head.noisy_images_proj
    )
    _load_linear_no_bias(
        state_dict, f"{prefix}.cond_proj", jax_diffusion_head.cond_proj
    )

    # Load timestep embedder
    _load_linear_no_bias(
        state_dict, f"{prefix}.t_embedder.mlp.0", jax_diffusion_head.t_embedder.linear1
    )
    _load_linear_no_bias(
        state_dict, f"{prefix}.t_embedder.mlp.2", jax_diffusion_head.t_embedder.linear2
    )

    # Load intermediate layers
    for layer_idx, jax_layer in enumerate(jax_diffusion_head.layers):
        lp = f"{prefix}.layers.{layer_idx}"
        _load_linear_no_bias(state_dict, f"{lp}.ffn.gate_proj", jax_layer.ffn.gate_proj)
        _load_linear_no_bias(state_dict, f"{lp}.ffn.up_proj", jax_layer.ffn.up_proj)
        _load_linear_no_bias(state_dict, f"{lp}.ffn.down_proj", jax_layer.ffn.down_proj)
        jax_layer.norm.scale.value = jnp.array(state_dict[f"{lp}.norm.weight"])
        _load_linear_no_bias(
            state_dict, f"{lp}.adaLN_modulation.1", jax_layer.modulation_linear
        )

    # Load final layer
    _load_linear_no_bias(
        state_dict,
        f"{prefix}.final_layer.linear",
        jax_diffusion_head.final_layer.linear,
    )
    _load_linear_no_bias(
        state_dict,
        f"{prefix}.final_layer.adaLN_modulation.1",
        jax_diffusion_head.final_layer.modulation_linear,
    )


def load_complete_vibevoice_weights(ckpt_path: str, jax_model: "VibeVoiceModel"):
    """Load all VibeVoice weights from safetensors and convert to JAX format.

    This function loads:
    - LLM (Qwen2.5) weights
    - Acoustic tokenizer weights (encoder + decoder)
    - Semantic tokenizer weights (encoder only)
    - Speech connectors (acoustic and semantic)
    - Diffusion head weights
    - Scaling factors

    Args:
        ckpt_path: Path to VibeVoice model directory containing safetensors files
        jax_model: JAX VibeVoiceModel instance to load weights into
    """
    from pathlib import Path

    ckpt_path = Path(ckpt_path)

    # Load all safetensors files
    state_dict = load_safetensors(str(ckpt_path))

    # 1. Load LLM weights
    jax_model.llm_weights.value = convert_vibevoice_llm_weights(
        state_dict, jax_model.llm_weights.value
    )

    # 2. Load acoustic tokenizer weights (encoder + decoder)
    load_tokenizer_encoder_weights(
        state_dict,
        jax_model.acoustic_tokenizer.encoder,
        "model.acoustic_tokenizer.encoder",
    )
    load_tokenizer_decoder_weights(
        state_dict,
        jax_model.acoustic_tokenizer.decoder,
        "model.acoustic_tokenizer.decoder",
    )

    # 3. Load semantic tokenizer weights (encoder only)
    load_tokenizer_encoder_weights(
        state_dict,
        jax_model.semantic_tokenizer.encoder,
        "model.semantic_tokenizer.encoder",
    )

    # 4. Load connectors
    for name in ["acoustic_connector", "semantic_connector"]:
        connector = getattr(jax_model, name)
        prefix = f"model.{name}"
        _load_linear(state_dict, f"{prefix}.fc1", connector.fc1)
        _load_linear(state_dict, f"{prefix}.fc2", connector.fc2)
        connector.norm.scale.value = jnp.array(state_dict[f"{prefix}.norm.weight"])

    # 5. Load diffusion head weights (stored as "prediction_head")
    load_diffusion_head_weights(state_dict, jax_model.diffusion_head)

    # 6. Load scaling factors
    jax_model.speech_bias_factor.value = float(
        state_dict["model.speech_bias_factor"].item()
    )

    jax_model.speech_scaling_factor.value = float(
        state_dict["model.speech_scaling_factor"].item()
    )
