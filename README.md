# VibeVoice JAX

This is a WIP JAX implementation of the VibeVoice model. It is a port of the PyTorch implementation to JAX.

## Setup

```bash
uv sync # For CPU
uv sync --extra cuda # For CUDA
uv sync --extra tpu # For TPU
```

## Run

First copy the weights from the PyTorch model to the JAX model.

```bash
uv run python scripts/convert_weights.py --source-path ../VibeVoice-1.5B --dest-path weights/VibeVoice-1.5B
```

Then run the model.

```bash
uv run python vibevoice_jax/inference.py --txt_path sample.txt --model_path ../VibeVoice-1.5B --voice voices/en-Frank_man.wav
```