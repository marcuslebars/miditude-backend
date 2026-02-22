"""Magenta MIDI Generation — Direct MIDI output for each track."""

import pretty_midi
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)

# Musical scales as semitone intervals from root
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "blues": [0, 3, 5, 6, 7, 10],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
}

NOTE_NAMES = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}

DRUM_MAP = {
    "kick": 36, "snare": 38, "closed_hihat": 42, "open_hihat": 46,
    "clap": 39, "rim": 37, "crash": 49, "ride": 51,
    "tom_low": 45, "tom_mid": 47, "tom_high": 50,
}

DENSITY_MAP = {"sparse": 0.3, "moderate": 0.6, "dense": 0.85}


def get_scale_notes(key: str, scale: str, octave_low: int, octave_high: int) -> List[int]:
    """Get all MIDI note numbers in a scale within an octave range."""
    root = NOTE_NAMES.get(key, 0)
    intervals = SCALES.get(scale, SCALES["minor"])
    notes = []
    for octave in range(octave_low, octave_high + 1):
        for interval in intervals:
            midi_note = (octave + 1) * 12 + root + interval
            if 0 <= midi_note <= 127:
                notes.append(midi_note)
    return notes


class MagentaGenerator:
    """Generates MIDI for individual tracks using genre-aware algorithmic generation."""

    def __init__(self):
        logger.info("MagentaGenerator initialized (algorithmic mode)")

    def generate_all_tracks(self, orchestration: dict) -> dict:
        """Generate all 4 tracks from orchestration instructions.
        
        Returns dict of track_name -> pretty_midi.Instrument
        """
        global_settings = orchestration["global"]
        track_instructions = orchestration["tracks"]

        tracks = {
            "drums": self.generate_drums(track_instructions.get("drums", {}), global_settings),
            "bass": self.generate_bass(track_instructions.get("bass", {}), global_settings),
            "chords": self.generate_chords(track_instructions.get("chords", {}), global_settings),
            "melody": self.generate_melody(track_instructions.get("melody", {}), global_settings),
        }

        for name, inst in tracks.items():
            logger.info("Generated %s: %d notes", name, len(inst.notes))

        return tracks

    # ── Drums ─────────────────────────────────────────────────────────

    def generate_drums(self, instructions: dict, g: dict) -> pretty_midi.Instrument:
        """Generate a drum pattern based on genre and instructions."""
        inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        tempo, bars = g["tempo"], g["bars"]
        density = DENSITY_MAP.get(instructions.get("note_density", "moderate"), 0.6)
        genre = g.get("genre", "dubstep")
        feel = g.get("feel", "straight")

        generators = {
            "dubstep": self._dubstep_drums,
            "trap": self._dubstep_drums,
            "drum-and-bass": self._dnb_drums,
            "house": self._four_on_floor,
            "techno": self._four_on_floor,
            "trance": self._four_on_floor,
            "future-bass": self._dubstep_drums,
        }
        fn = generators.get(genre, self._four_on_floor)
        return fn(inst, tempo, bars, density, feel)

    def _dubstep_drums(self, inst, tempo, bars, density, feel="halftime"):
        beat = 60.0 / tempo
        bar = beat * 4
        for b in range(bars):
            t = b * bar
            _add(inst, DRUM_MAP["kick"], t, beat * 0.5, 120)
            if np.random.random() < 0.8:
                _add(inst, DRUM_MAP["kick"], t + beat * 2, beat * 0.5, 110)
            if feel == "halftime":
                _add(inst, DRUM_MAP["snare"], t + beat * 2, beat * 0.25, 110)
            else:
                _add(inst, DRUM_MAP["snare"], t + beat, beat * 0.25, 100)
                _add(inst, DRUM_MAP["snare"], t + beat * 3, beat * 0.25, 105)
            for i in range(8):
                if np.random.random() < density:
                    vel = 70 + int(np.random.random() * 30)
                    hat = DRUM_MAP["closed_hihat"] if np.random.random() > 0.15 else DRUM_MAP["open_hihat"]
                    _add(inst, hat, t + i * beat * 0.5, beat * 0.25, vel)
            if b % 4 == 3 and np.random.random() < 0.7:
                for i in range(4):
                    _add(inst, DRUM_MAP["snare"], t + beat * 3 + i * beat * 0.25, beat * 0.125, 90 + i * 5)
        return inst

    def _dnb_drums(self, inst, tempo, bars, density, _feel="straight"):
        beat = 60.0 / tempo
        bar = beat * 4
        for b in range(bars):
            t = b * bar
            _add(inst, DRUM_MAP["kick"], t, beat * 0.25, 120)
            _add(inst, DRUM_MAP["kick"], t + beat * 1.5, beat * 0.25, 110)
            _add(inst, DRUM_MAP["kick"], t + beat * 2.75, beat * 0.25, 105)
            _add(inst, DRUM_MAP["snare"], t + beat, beat * 0.25, 110)
            _add(inst, DRUM_MAP["snare"], t + beat * 3, beat * 0.25, 110)
            for i in range(16):
                if np.random.random() < density:
                    _add(inst, DRUM_MAP["closed_hihat"], t + i * beat * 0.25, beat * 0.125, 60 + int(np.random.random() * 40))
        return inst

    def _four_on_floor(self, inst, tempo, bars, density, _feel="straight"):
        beat = 60.0 / tempo
        bar = beat * 4
        for b in range(bars):
            t = b * bar
            for i in range(4):
                _add(inst, DRUM_MAP["kick"], t + i * beat, beat * 0.5, 120)
            _add(inst, DRUM_MAP["clap"], t + beat, beat * 0.25, 100)
            _add(inst, DRUM_MAP["clap"], t + beat * 3, beat * 0.25, 100)
            for i in range(8):
                if np.random.random() < density:
                    hat = DRUM_MAP["open_hihat"] if (i % 2 == 1 and np.random.random() > 0.5) else DRUM_MAP["closed_hihat"]
                    _add(inst, hat, t + i * beat * 0.5, beat * 0.25, 80)
        return inst

    # ── Bass ──────────────────────────────────────────────────────────

    def generate_bass(self, instructions: dict, g: dict) -> pretty_midi.Instrument:
        inst = pretty_midi.Instrument(program=38, name="Bass")
        tempo, bars = g["tempo"], g["bars"]
        key, scale = g.get("key", "C"), g.get("scale", "minor")
        beat, bar = 60.0 / tempo, 60.0 / tempo * 4
        octave_range = instructions.get("octave_range", [1, 3])
        notes = get_scale_notes(key, scale, octave_range[0], octave_range[1])
        density = DENSITY_MAP.get(instructions.get("note_density", "moderate"), 0.6)
        genre = g.get("genre", "dubstep")

        if not notes:
            return inst

        for b in range(bars):
            t = b * bar
            if genre in ("dubstep", "trap", "future-bass"):
                positions = [0, 1.5, 2, 3.5] if np.random.random() > 0.5 else [0, 0.75, 2, 2.75]
                for pos in positions:
                    if np.random.random() < density:
                        n = np.random.choice(notes[:4])
                        _add(inst, n, t + pos * beat, beat * (0.25 + np.random.random() * 0.5), 100 + int(np.random.random() * 27))
            elif genre == "drum-and-bass":
                for i in range(8):
                    if np.random.random() < density:
                        n = np.random.choice(notes[:5])
                        _add(inst, n, t + i * beat * 0.5, beat * 0.4, 90 + int(np.random.random() * 30))
            else:
                for i in range(4):
                    if np.random.random() < density or i == 0:
                        n = notes[0] if i == 0 else np.random.choice(notes[:4])
                        _add(inst, n, t + i * beat, beat * (0.5 + np.random.random() * 0.5), 100 + int(np.random.random() * 20))
        return inst

    # ── Chords ────────────────────────────────────────────────────────

    def generate_chords(self, instructions: dict, g: dict) -> pretty_midi.Instrument:
        inst = pretty_midi.Instrument(program=89, name="Chords")
        tempo, bars = g["tempo"], g["bars"]
        key, scale = g.get("key", "C"), g.get("scale", "minor")
        beat, bar = 60.0 / tempo, 60.0 / tempo * 4
        octave_range = instructions.get("octave_range", [3, 5])
        scale_notes = get_scale_notes(key, scale, octave_range[0], octave_range[1])
        density = DENSITY_MAP.get(instructions.get("note_density", "sparse"), 0.3)
        note_length = instructions.get("note_length", "staccato")

        if not scale_notes:
            return inst

        # Build triads on scale degrees
        prog = [[0, 2, 4], [3, 5, 0], [5, 0, 2], [4, 6, 1]] if scale == "minor" else [[0, 2, 4], [3, 5, 0], [4, 6, 1], [5, 0, 2]]

        for b in range(bars):
            t = b * bar
            chord_degrees = prog[b % len(prog)]
            chord_notes = [scale_notes[d % len(scale_notes)] for d in chord_degrees if d % len(scale_notes) < len(scale_notes)]
            if not chord_notes:
                continue

            if note_length == "legato":
                for n in chord_notes:
                    _add(inst, n, t, bar * 0.95, 70 + int(np.random.random() * 20))
            elif note_length == "staccato":
                positions = [0] if density < 0.4 else [0, 2]
                for pos in positions:
                    if np.random.random() < density or pos == 0:
                        for n in chord_notes:
                            _add(inst, n, t + pos * beat, beat * 0.5, 85 + int(np.random.random() * 25))
            else:
                for n in chord_notes:
                    dur = bar * 0.5 if np.random.random() > 0.5 else beat * 0.5
                    _add(inst, n, t, dur, 80 + int(np.random.random() * 20))
        return inst

    # ── Melody ────────────────────────────────────────────────────────

    def generate_melody(self, instructions: dict, g: dict) -> pretty_midi.Instrument:
        inst = pretty_midi.Instrument(program=81, name="Melody")
        tempo, bars = g["tempo"], g["bars"]
        key, scale = g.get("key", "C"), g.get("scale", "minor")
        beat, bar = 60.0 / tempo, 60.0 / tempo * 4
        octave_range = instructions.get("octave_range", [4, 6])
        scale_notes = get_scale_notes(key, scale, octave_range[0], octave_range[1])
        density = DENSITY_MAP.get(instructions.get("note_density", "moderate"), 0.6)

        if not scale_notes:
            return inst

        idx = len(scale_notes) // 2
        for b in range(bars):
            t = b * bar
            notes_in_bar = int(4 + density * 8)
            for i in range(notes_in_bar):
                if np.random.random() > density and i > 0:
                    continue
                step = np.random.choice([-2, -1, 0, 1, 1, 2])
                idx = max(0, min(len(scale_notes) - 1, idx + step))
                note_time = t + i * (bar / notes_in_bar)
                dur = beat * (0.25 + np.random.random() * 0.5)
                if np.random.random() < 0.15:
                    dur = beat * (1.0 + np.random.random())
                _add(inst, scale_notes[idx], note_time, dur, 80 + int(np.random.random() * 30))
        return inst


# ── Helpers ───────────────────────────────────────────────────────────

def _add(inst: pretty_midi.Instrument, pitch: int, start: float, duration: float, velocity: int):
    """Add a note with bounds checking."""
    inst.notes.append(pretty_midi.Note(
        velocity=max(1, min(127, int(velocity))),
        pitch=max(0, min(127, int(pitch))),
        start=max(0.0, float(start)),
        end=max(0.0, float(start)) + max(0.01, float(duration)),
    ))
