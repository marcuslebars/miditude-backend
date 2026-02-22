"""AI Music Generation Pipeline — MusicGen + Basic Pitch."""

import logging
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pretty_midi
import torch
import torchaudio

from app.presets import get_separation_hints

logger = logging.getLogger(__name__)

# Track program numbers (General MIDI)
TRACK_PROGRAMS = {
    "drums": 0,    # Standard Kit (is_drum=True)
    "bass": 38,    # Synth Bass 1
    "chords": 89,  # Pad 2 (Warm)
    "melody": 81,  # Lead 2 (Sawtooth)
}

# Track-specific prompt hints for per-track regeneration
TRACK_PROMPT_HINTS = {
    "drums": "percussion, drum pattern, rhythmic hits",
    "bass": "bass line, sub bass, low register, monophonic",
    "chords": "chord progression, harmonic pads, polyphonic",
    "melody": "lead melody, single note line, high register, monophonic",
}

# Simultaneous note grouping threshold (seconds)
GROUP_TIME_THRESHOLD = 0.05


class GenerationError(Exception):
    """Raised when audio generation or conversion fails."""


class MusicGenerator:
    """Generates audio via MusicGen, converts to MIDI via Basic Pitch,
    and separates into multi-track output."""

    def __init__(
        self,
        model_size: str = "medium",
        device: Optional[str] = None,
    ) -> None:
        """Initialize MusicGen model.

        Args:
            model_size: 'small' (300M), 'medium' (1.5B), or 'large' (3.3B).
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading MusicGen %s on %s...", model_size, self.device)

        try:
            from audiocraft.models import MusicGen

            self.model = MusicGen.get_pretrained(f"facebook/musicgen-{model_size}")
            self.model.set_generation_params(use_sampling=True, top_k=250)
        except Exception as exc:
            logger.error("Failed to load MusicGen: %s", exc)
            raise GenerationError(f"Failed to load MusicGen model: {exc}") from exc

        if self.device == "cuda":
            vram_gb = torch.cuda.memory_allocated() / 1e9
            logger.info("MusicGen loaded. VRAM used: %.1fGB", vram_gb)
        else:
            logger.info("MusicGen loaded on CPU")

    def generate_audio(
        self,
        prompt: str,
        duration: float = 8.0,
        bpm: int = 140,
        progress_callback: Optional[Callable[[str, float, str], None]] = None,
    ) -> str:
        """Generate audio from a text prompt.

        Args:
            prompt: Text description of desired music.
            duration: Length in seconds.
            bpm: Beats per minute (added to prompt context).
            progress_callback: Optional (stage, progress, message) callback.

        Returns:
            Path to generated WAV file.

        Raises:
            GenerationError: If generation fails.
        """
        if progress_callback:
            progress_callback("generating_audio", 0.0, "Starting audio generation...")

        try:
            self.model.set_generation_params(duration=duration)
            full_prompt = f"{prompt}, {bpm} bpm"
            logger.info("Generating audio: '%s' (%.1fs)", full_prompt, duration)

            with torch.no_grad():
                wav = self.model.generate([full_prompt])

            # Save to temp file
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            output_path = tmp.name
            tmp.close()

            torchaudio.save(output_path, wav[0].cpu(), sample_rate=32000)
            logger.info("Audio saved to %s", output_path)

            if progress_callback:
                progress_callback(
                    "generating_audio", 1.0, "Audio generation complete"
                )

            return output_path

        except Exception as exc:
            logger.error("Audio generation failed: %s", exc)
            raise GenerationError(f"Audio generation failed: {exc}") from exc

    def generate_from_reference(
        self,
        reference_path: str,
        style: str,
        bpm: int = 140,
        progress_callback: Optional[Callable[[str, float, str], None]] = None,
    ) -> str:
        """Generate audio conditioned on a reference track + style prompt.

        Args:
            reference_path: Path to reference audio file.
            style: Style description.
            bpm: Beats per minute.
            progress_callback: Optional progress callback.

        Returns:
            Path to generated WAV file.

        Raises:
            GenerationError: If generation fails.
        """
        if progress_callback:
            progress_callback(
                "generating_audio", 0.0, "Generating from reference..."
            )

        try:
            melody_waveform, sr = torchaudio.load(reference_path)

            # Resample to 32kHz if needed
            if sr != 32000:
                resampler = torchaudio.transforms.Resample(sr, 32000)
                melody_waveform = resampler(melody_waveform)

            # Convert to mono
            if melody_waveform.shape[0] > 1:
                melody_waveform = melody_waveform.mean(dim=0, keepdim=True)

            prompt = f"{style}, {bpm} bpm"
            logger.info("Generating from reference with style: '%s'", prompt)

            with torch.no_grad():
                wav = self.model.generate_with_chroma(
                    [prompt],
                    melody_waveform.unsqueeze(0).to(self.device),
                    32000,
                )

            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            output_path = tmp.name
            tmp.close()

            torchaudio.save(output_path, wav[0].cpu(), sample_rate=32000)
            logger.info("Reference-conditioned audio saved to %s", output_path)

            if progress_callback:
                progress_callback(
                    "generating_audio", 1.0, "Audio generation complete"
                )

            return output_path

        except Exception as exc:
            logger.error("Reference generation failed: %s", exc)
            raise GenerationError(f"Reference generation failed: {exc}") from exc

    def audio_to_midi(
        self,
        audio_path: str,
        progress_callback: Optional[Callable[[str, float, str], None]] = None,
    ) -> pretty_midi.PrettyMIDI:
        """Convert audio to MIDI using Basic Pitch.

        Args:
            audio_path: Path to audio file.
            progress_callback: Optional progress callback.

        Returns:
            PrettyMIDI object with detected notes.

        Raises:
            GenerationError: If conversion fails.
        """
        if progress_callback:
            progress_callback("converting_midi", 0.0, "Converting audio to MIDI...")

        try:
            from basic_pitch.inference import predict

            logger.info("Running Basic Pitch on %s", audio_path)
            model_output, midi_data, note_events = predict(audio_path)

            note_count = sum(
                len(inst.notes) for inst in midi_data.instruments
            )
            logger.info("Basic Pitch detected %d notes", note_count)

            if progress_callback:
                progress_callback(
                    "converting_midi", 1.0, f"Detected {note_count} notes"
                )

            return midi_data

        except Exception as exc:
            logger.error("Audio to MIDI conversion failed: %s", exc)
            raise GenerationError(f"MIDI conversion failed: {exc}") from exc

    def separate_tracks(
        self,
        midi_data: pretty_midi.PrettyMIDI,
        bpm: int = 140,
        genre: Optional[str] = None,
        progress_callback: Optional[Callable[[str, float, str], None]] = None,
    ) -> Dict[str, pretty_midi.Instrument]:
        """Separate a single MIDI stream into drum/bass/chord/melody tracks.

        Uses a weighted scoring system considering:
        - Pitch range (continuous, not hard thresholds)
        - Polyphony (3+ simultaneous notes → chords)
        - Note duration (short → drums, long → pads)
        - Note density (rapid repeats in low register → bass)
        - Genre-aware thresholds from presets

        Args:
            midi_data: Input PrettyMIDI object.
            bpm: Beats per minute.
            genre: Optional genre for genre-aware separation.
            progress_callback: Optional progress callback.

        Returns:
            Dict mapping track name to PrettyMIDI Instrument.
        """
        if progress_callback:
            progress_callback(
                "separating_tracks", 0.0, "Separating into tracks..."
            )

        hints = get_separation_hints(genre)

        tracks = {
            "drums": pretty_midi.Instrument(
                program=TRACK_PROGRAMS["drums"], is_drum=True, name="Drums"
            ),
            "bass": pretty_midi.Instrument(
                program=TRACK_PROGRAMS["bass"], name="Bass"
            ),
            "chords": pretty_midi.Instrument(
                program=TRACK_PROGRAMS["chords"], name="Chords"
            ),
            "melody": pretty_midi.Instrument(
                program=TRACK_PROGRAMS["melody"], name="Melody"
            ),
        }

        # Collect all non-drum notes
        all_notes: List[pretty_midi.Note] = []
        for instrument in midi_data.instruments:
            if instrument.is_drum:
                tracks["drums"].notes.extend(instrument.notes)
                continue
            all_notes.extend(instrument.notes)

        if not all_notes:
            logger.info("No melodic notes to separate")
            if progress_callback:
                progress_callback(
                    "separating_tracks", 1.0, "Track separation complete"
                )
            return tracks

        # Sort by start time then pitch
        all_notes.sort(key=lambda n: (n.start, n.pitch))

        # Group simultaneous notes (within threshold)
        groups = _group_simultaneous_notes(all_notes)

        # Pre-compute note density map for context
        density_map = _compute_density_map(all_notes)

        # Score and assign each group
        for group in groups:
            scores = _score_group(group, hints, density_map)
            best_track = max(scores, key=scores.get)

            for note in group:
                tracks[best_track].notes.append(note)

        # Log results
        for name, inst in tracks.items():
            logger.info("Track '%s': %d notes", name, len(inst.notes))

        if progress_callback:
            progress_callback(
                "separating_tracks", 1.0, "Track separation complete"
            )

        return tracks

    def generate_track(
        self,
        prompt: str,
        track_name: str,
        duration: float,
        bpm: int,
        genre: Optional[str] = None,
        progress_callback: Optional[Callable[[str, float, str], None]] = None,
    ) -> pretty_midi.Instrument:
        """Generate a single track focused on a specific role.

        Args:
            prompt: User prompt for the track.
            track_name: One of 'drums', 'bass', 'chords', 'melody'.
            duration: Duration in seconds.
            bpm: Beats per minute.
            genre: Optional genre hint.
            progress_callback: Optional progress callback.

        Returns:
            PrettyMIDI Instrument for the specified track.

        Raises:
            GenerationError: If generation fails.
            ValueError: If track_name is invalid.
        """
        if track_name not in TRACK_PROGRAMS:
            raise ValueError(
                f"Invalid track name '{track_name}'. "
                f"Must be one of: {list(TRACK_PROGRAMS.keys())}"
            )

        # Build focused prompt
        track_hint = TRACK_PROMPT_HINTS[track_name]
        focused_prompt = f"{track_hint}. {prompt}"
        logger.info("Generating single track '%s': %s", track_name, focused_prompt)

        # Generate and convert
        audio_path = self.generate_audio(
            focused_prompt, duration, bpm, progress_callback
        )
        midi_data = self.audio_to_midi(audio_path, progress_callback)

        # Separate and return only the target track
        tracks = self.separate_tracks(midi_data, bpm, genre, progress_callback)

        # Clean up temp audio
        import os

        try:
            os.unlink(audio_path)
        except OSError:
            pass

        return tracks[track_name]


def _group_simultaneous_notes(
    notes: List[pretty_midi.Note],
) -> List[List[pretty_midi.Note]]:
    """Group notes that start within GROUP_TIME_THRESHOLD of each other."""
    if not notes:
        return []

    groups: List[List[pretty_midi.Note]] = []
    current_group = [notes[0]]

    for note in notes[1:]:
        if abs(note.start - current_group[0].start) < GROUP_TIME_THRESHOLD:
            current_group.append(note)
        else:
            groups.append(current_group)
            current_group = [note]
    groups.append(current_group)

    return groups


def _compute_density_map(
    notes: List[pretty_midi.Note], window: float = 0.5
) -> Dict[float, int]:
    """Compute local note density (notes per window) at each note start time.

    Returns a dict mapping note start time (rounded) to count of notes
    within the window centered on that time.
    """
    density: Dict[float, int] = {}
    starts = [n.start for n in notes]

    for t in starts:
        key = round(t, 2)
        if key not in density:
            count = sum(1 for s in starts if abs(s - t) <= window / 2)
            density[key] = count

    return density


def _score_group(
    group: List[pretty_midi.Note],
    hints: Dict[str, Any],
    density_map: Dict[float, int],
) -> Dict[str, float]:
    """Score a note group for each track using weighted features.

    Returns dict of track_name -> score (higher = better fit).
    """
    pitches = [n.pitch for n in group]
    avg_pitch = sum(pitches) / len(pitches)
    min_pitch = min(pitches)
    group_size = len(group)
    avg_duration = sum(n.end - n.start for n in group) / group_size
    avg_velocity = sum(n.velocity for n in group) / group_size

    # Local density
    ref_time = round(group[0].start, 2)
    local_density = density_map.get(ref_time, 1)

    # Genre-aware thresholds
    bass_ceiling = hints.get("bass_pitch_ceiling", 48)
    melody_floor = hints.get("melody_pitch_floor", 60)
    chord_poly_min = hints.get("chord_polyphony_min", 3)

    scores: Dict[str, float] = {"drums": 0.0, "bass": 0.0, "chords": 0.0, "melody": 0.0}

    # --- Pitch scoring ---
    # Bass: score increases as pitch decreases below ceiling
    if avg_pitch < bass_ceiling:
        scores["bass"] += 3.0 + (bass_ceiling - avg_pitch) * 0.1
    elif avg_pitch < bass_ceiling + 12:
        # Transition zone
        scores["bass"] += 1.0

    # Melody: score increases as pitch rises above floor
    if avg_pitch >= melody_floor:
        scores["melody"] += 2.0 + (avg_pitch - melody_floor) * 0.05

    # Mid-range gets some chord score
    if bass_ceiling <= avg_pitch < melody_floor + 12:
        scores["chords"] += 1.0

    # --- Polyphony scoring ---
    if group_size >= chord_poly_min:
        scores["chords"] += 3.0 + (group_size - chord_poly_min) * 0.5
    elif group_size == 1:
        scores["melody"] += 1.5
        scores["bass"] += 0.5

    # --- Duration scoring ---
    # Very short notes suggest percussive/drum-like behavior
    if avg_duration < 0.08:
        scores["drums"] += 2.0
    elif avg_duration < 0.15:
        scores["drums"] += 0.5
        scores["bass"] += 0.5

    # Long sustained notes suggest pads/chords
    if avg_duration > 0.5:
        scores["chords"] += 1.5
    elif avg_duration > 1.0:
        scores["chords"] += 2.5

    # Medium duration, single notes → melody
    if 0.1 <= avg_duration <= 0.8 and group_size == 1:
        scores["melody"] += 1.0

    # --- Density scoring ---
    # High density in low register → bass arpeggios
    if local_density > 8 and avg_pitch < bass_ceiling + 12:
        scores["bass"] += 1.5

    # High density with high pitch → melody runs
    if local_density > 8 and avg_pitch >= melody_floor:
        scores["melody"] += 1.0

    # --- Velocity scoring ---
    # High velocity + short duration → percussive
    if avg_velocity > 100 and avg_duration < 0.15:
        scores["drums"] += 1.0

    # Apply genre weight multipliers
    for track_name in scores:
        weight_key = f"{track_name}_weight"
        if weight_key in hints:
            scores[track_name] *= hints[weight_key]

    return scores
