#!/usr/bin/env python3
"""Convert PyTorch VibeVoice weights to JAX format"""

import sys
import json
import dataclasses
from pathlib import Path
from argparse import ArgumentParser
from flax import nnx
import jax

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parents[1]))

from vibevoice_jax.model import VibeVoiceConfig, create_vibevoice_model
from vibevoice_jax.tokenizer import (
    VibeVoiceAcousticTokenizerConfig,
    VibeVoiceSemanticTokenizerConfig,
)
from vibevoice_jax.diffusion_head import VibeVoiceDiffusionHeadConfig
from vibevoice_jax import llm
from vibevoice_jax.chkpt_util import load_complete_vibevoice_weights
import orbax.checkpoint as ocp


def filter_config(hf_dict, config_class, exclude=None):
    """Extract only fields that exist in the config dataclass"""
    field_names = {f.name for f in dataclasses.fields(config_class)}
    if exclude:
        field_names -= set(exclude)
    return {k: v for k, v in hf_dict.items() if k in field_names}


def load_config_from_hf(model_path: Path) -> VibeVoiceConfig:
    """Load VibeVoice configuration from HuggingFace checkpoint"""
    config_path = model_path / "config.json"
    hf_config = json.loads(config_path.read_text())

    # Convert HuggingFace Qwen2Config to JAX LLM Config
    decoder_config = hf_config["decoder_config"]
    llm_config = llm.hf_to_jax_config(decoder_config)

    # Create mesh and override settings
    mesh = jax.make_mesh((1,), ("x",), devices=jax.devices()[:1])
    llm_config = dataclasses.replace(
        llm_config,
        max_seq_len=decoder_config.get("max_position_embeddings", 32768),
        mesh=mesh,
        rules=llm.ShardingRules(batch=None),
    )

    # Create configs using dataclass field filtering
    acoustic_config = VibeVoiceAcousticTokenizerConfig(
        **filter_config(
            hf_config["acoustic_tokenizer_config"], VibeVoiceAcousticTokenizerConfig
        )
    )

    semantic_config = VibeVoiceSemanticTokenizerConfig(
        **filter_config(
            hf_config["semantic_tokenizer_config"], VibeVoiceSemanticTokenizerConfig
        )
    )

    diffusion_config = VibeVoiceDiffusionHeadConfig(
        **filter_config(
            hf_config["diffusion_head_config"], VibeVoiceDiffusionHeadConfig
        )
    )

    return VibeVoiceConfig(
        llm_config=llm_config,
        acoustic_tokenizer_config=acoustic_config,
        semantic_tokenizer_config=semantic_config,
        diffusion_head_config=diffusion_config,
        **filter_config(
            hf_config,
            VibeVoiceConfig,
            exclude=[
                "llm_config",
                "acoustic_tokenizer_config",
                "semantic_tokenizer_config",
                "diffusion_head_config",
            ],
        ),
    )


def main(source_path: str, dest_path: str):
    """Load PyTorch weights and convert to JAX"""
    source_path = Path(source_path).expanduser()
    dest_path = Path(dest_path).expanduser()

    print(f"Loading configuration from {source_path}")
    config = load_config_from_hf(source_path)

    print("Creating JAX model...")
    rng_key = jax.random.PRNGKey(0)
    rng_key, llm_rng = jax.random.split(rng_key)

    # Initialize LLM weights
    llm_weights = llm.Weights.init(llm_rng, config.llm_config)

    # Create nnx RNG for other components
    rng_key, model_rng = jax.random.split(rng_key)
    rng = nnx.Rngs(model_rng.tolist()[0])

    # Create VibeVoice model
    jax_model = create_vibevoice_model(config, llm_weights, rng)

    print("Converting weights from PyTorch to JAX...")
    load_complete_vibevoice_weights(str(source_path), jax_model)

    # Save JAX weights using Orbax StandardCheckpointer
    print(f"\nSaving JAX weights to Orbax checkpoint at {dest_path}")
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(
        dest_path.absolute().as_posix(),
        nnx.state(jax_model),
        force=True,  # Overwrite if exists
    )
    checkpointer.wait_until_finished()
    print(f"✓ Orbax checkpoint saved to {dest_path}")

    # Save config for reference
    config_file = dest_path / "config.json"
    print(f"Saving configuration to {config_file}")
    with open(config_file, "w") as f:
        config_dict = {
            "acoustic_vae_dim": config.acoustic_vae_dim,
            "semantic_vae_dim": config.semantic_vae_dim,
            "speech_scaling_factor": config.speech_scaling_factor,
            "speech_bias_factor": config.speech_bias_factor,
        }
        json.dump(config_dict, f, indent=2)
    print(f"✓ Configuration saved to {config_file}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Convert VibeVoice PyTorch weights to JAX")
    parser.add_argument(
        "--source-path",
        required=True,
        help="Path to HuggingFace VibeVoice model directory",
    )
    parser.add_argument(
        "--dest-path", required=True, help="Output directory for JAX weights"
    )
    args = parser.parse_args()
    main(args.source_path, args.dest_path)
