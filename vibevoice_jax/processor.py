"""JAX-compatible processor for VibeVoice inference

This processor handles prompt encoding and audio preprocessing for JAX inference,
using the HF audio processor for audio handling while keeping the rest JAX-native.
"""

import math
import re
from pathlib import Path
from typing import Optional, Tuple, Union, List

import numpy as np
import jax.numpy as jnp

from vibevoice_jax.hf.processor.vibevoice_tokenizer_processor import (
    VibeVoiceTokenizerProcessor,
)


class VibeVoiceInferenceProcessor:
    """Clean processor for JAX inference with VibeVoice

    Args:
        tokenizer: VibeVoice text tokenizer
        speech_tok_compress_ratio: Compression ratio for speech tokens (default: 3200)
        audio_sampling_rate: Expected audio sampling rate (default: 24000)
        normalize_audio: Whether to normalize audio inputs (default: True)
    """

    def __init__(
        self,
        tokenizer,
        speech_tok_compress_ratio: int = 3200,
        audio_sampling_rate: int = 24000,
        normalize_audio: bool = True,
    ):
        self.tokenizer = tokenizer
        self.speech_tok_compress_ratio = speech_tok_compress_ratio

        # Use HF audio processor for audio handling
        self.audio_processor = VibeVoiceTokenizerProcessor(
            sampling_rate=audio_sampling_rate,
            normalize_audio=normalize_audio,
        )

        # System prompt used by the model
        self.system_prompt = " Transform the text provided by various speakers into speech output, utilizing the distinct voice of each respective speaker.\n"

    def encode_prompt(
        self,
        prompt: str,
        voice_audio_paths: Optional[Union[str, Path, List[Union[str, Path]]]] = None,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Optional[List[np.ndarray]],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        """Encode text prompt for generation

        Args:
            prompt: Text prompt in format "Speaker 1: text\\nSpeaker 2: text"
            voice_audio_paths: Optional path(s) to voice audio for cloning. Can be:
                - Single path (str/Path): Used for Speaker 0
                - List of paths: One per speaker, in order (Speaker 0, Speaker 1, ...)

        Returns:
            Tuple of (input_ids, segment_ids, speech_audio, speech_mask, speech_input_mask)
            - input_ids: [1, seq_len] token IDs
            - segment_ids: [1, seq_len] segment IDs (all ones)
            - speech_audio: List of audio arrays or None
            - speech_mask: [total_vae_tok_len] boolean mask or None
            - speech_input_mask: [1, seq_len] boolean mask indicating speech positions or None
        """
        # System prompt
        system_tokens = self.tokenizer.encode(
            self.system_prompt, add_special_tokens=True
        )

        # Parse speaker lines from prompt
        parsed_lines = self._parse_script(prompt)

        # Build token sequence
        full_tokens = system_tokens.copy()
        speech_input_mask_list = [False] * len(system_tokens)

        # Voice input section (if provided)
        speech_audio = None
        speech_mask = None

        if voice_audio_paths is not None:
            # Normalize to list
            if isinstance(voice_audio_paths, (str, Path)):
                voice_paths_list = [voice_audio_paths]
            else:
                voice_paths_list = voice_audio_paths

            voice_tokens, voice_audio, voice_mask = self._create_voice_section(
                voice_paths_list
            )
            full_tokens.extend(voice_tokens)
            speech_input_mask_list.extend(voice_mask)
            speech_audio = voice_audio
            speech_mask = np.ones(len([m for m in voice_mask if m]), dtype=bool)

        # Text input section
        text_header = self.tokenizer.encode(" Text input:\n", add_special_tokens=False)
        full_tokens.extend(text_header)
        speech_input_mask_list.extend([False] * len(text_header))

        for speaker_id, speaker_text in parsed_lines:
            speaker_tokens = self.tokenizer.encode(
                f" Speaker {speaker_id}:{speaker_text}\n", add_special_tokens=False
            )
            full_tokens.extend(speaker_tokens)
            speech_input_mask_list.extend([False] * len(speaker_tokens))

        # Speech output section
        output_header = self.tokenizer.encode(
            " Speech output:\n", add_special_tokens=False
        )
        full_tokens.extend(output_header)
        full_tokens.append(self.tokenizer.speech_start_id)
        speech_input_mask_list.extend([False] * (len(output_header) + 1))

        # Convert to arrays
        input_ids = np.array([full_tokens], dtype=np.int32)
        segment_ids = np.ones_like(input_ids, dtype=np.int32)
        speech_input_mask = (
            np.array([speech_input_mask_list], dtype=bool)
            if speech_audio is not None
            else None
        )

        return input_ids, segment_ids, speech_audio, speech_mask, speech_input_mask

    def _create_voice_section(
        self,
        voice_audio_paths: List[Union[str, Path]],
    ) -> Tuple[List[int], List[np.ndarray], List[bool]]:
        """Create voice input section with audio for multiple speakers

        Args:
            voice_audio_paths: List of paths to voice audio files, one per speaker

        Returns:
            Tuple of (tokens, audio_arrays, speech_mask)
        """
        # Voice input header
        tokens = self.tokenizer.encode(" Voice input:\n", add_special_tokens=False)
        speech_mask = [False] * len(tokens)
        audio_arrays = []

        # Process each speaker's voice sample
        for speaker_id, voice_audio_path in enumerate(voice_audio_paths):
            # Speaker prefix
            speaker_prefix = self.tokenizer.encode(
                f" Speaker {speaker_id}:", add_special_tokens=False
            )
            tokens.extend(speaker_prefix)
            speech_mask.extend([False] * len(speaker_prefix))

            # Load and process audio
            audio_path_str = str(voice_audio_path)
            audio_array = self.audio_processor._load_audio_from_path(audio_path_str)

            # Apply normalization if enabled
            if self.audio_processor.normalize_audio:
                audio_array = self.audio_processor.normalizer(audio_array)

            # Calculate VAE token length
            vae_tok_len = math.ceil(
                audio_array.shape[0] / self.speech_tok_compress_ratio
            )

            # Speech tokens: <speech_start> + <speech_diffusion> * N + <speech_end>
            tokens.append(self.tokenizer.speech_start_id)
            speech_mask.append(False)

            tokens.extend([self.tokenizer.speech_diffusion_id] * vae_tok_len)
            speech_mask.extend(
                [True] * vae_tok_len
            )  # These positions need speech embeddings

            tokens.append(self.tokenizer.speech_end_id)
            speech_mask.append(False)

            # Newline
            newline_tokens = self.tokenizer.encode("\n", add_special_tokens=False)
            tokens.extend(newline_tokens)
            speech_mask.extend([False] * len(newline_tokens))

            audio_arrays.append(audio_array)

        return tokens, audio_arrays, speech_mask

    def _parse_script(self, script: str) -> List[Tuple[int, str]]:
        """Parse script into list of (speaker_id, text) tuples

        Args:
            script: Script text with format "Speaker X: text"

        Returns:
            List of (speaker_id, text) tuples with normalized speaker IDs
        """
        lines = script.strip().split("\n")
        parsed_lines = []
        speaker_ids = []

        for line in lines:
            if not line.strip():
                continue

            # Match "Speaker <number>: <text>"
            match = re.match(
                r"^Speaker\s+(\d+)\s*:\s*(.*)$", line.strip(), re.IGNORECASE
            )

            if match:
                speaker_id = int(match.group(1))
                text = " " + match.group(2).strip()
                parsed_lines.append((speaker_id, text))
                speaker_ids.append(speaker_id)

        if not parsed_lines:
            raise ValueError(f"No valid speaker lines found in script: {script}")

        # Normalize speaker IDs to start from 0
        min_speaker_id = min(speaker_ids)
        if min_speaker_id > 0:
            normalized_lines = [
                (speaker_id - min_speaker_id, text) for speaker_id, text in parsed_lines
            ]
            return normalized_lines

        return parsed_lines

    def load_audio(self, audio_path: Union[str, Path]) -> np.ndarray:
        """Load and preprocess audio file

        Args:
            audio_path: Path to audio file

        Returns:
            Preprocessed audio array [samples]
        """
        audio_path_str = str(audio_path)
        audio_array = self.audio_processor._load_audio_from_path(audio_path_str)

        # Apply normalization if enabled
        if self.audio_processor.normalize_audio:
            audio_array = self.audio_processor.normalizer(audio_array)

        return audio_array

    def save_audio(
        self,
        audio_chunks: List[np.ndarray],
        output_path: Union[str, Path],
        sampling_rate: Optional[int] = None,
    ) -> str:
        """Concatenate audio chunks and save to file

        Args:
            audio_chunks: List of audio arrays to concatenate
            output_path: Path to save audio file
            sampling_rate: Sampling rate (uses processor default if None)

        Returns:
            Path to saved audio file
        """
        if not audio_chunks:
            raise ValueError("No audio chunks to save")

        if sampling_rate is None:
            sampling_rate = self.audio_processor.sampling_rate

        # Concatenate chunks
        audio_data = []
        for chunk in audio_chunks:
            # Handle different dimensionalities
            if chunk.ndim == 3:  # [1, 1, time]
                chunk = chunk[0, 0, :]
            elif chunk.ndim == 2:  # [1, time]
                chunk = chunk[0, :]
            audio_data.append(chunk)

        full_audio = np.concatenate(audio_data, axis=0)

        # Save using audio processor
        try:
            import soundfile as sf

            sf.write(str(output_path), full_audio.astype(np.float32), sampling_rate)
            duration = full_audio.shape[0] / sampling_rate
            print(f"✓ Saved audio to {output_path} ({duration:.2f}s)")
            return str(output_path)
        except ImportError:
            raise ImportError(
                "soundfile is required to save audio files. "
                "Install it with: pip install soundfile"
            )
