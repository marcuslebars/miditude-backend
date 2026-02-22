"""Genre Presets — Prompt templates, BPM defaults, and track separation hints."""

from typing import Any, Dict, Optional

# Default track separation hints (used when no genre specified)
DEFAULT_SEPARATION_HINTS: Dict[str, Any] = {
    "bass_pitch_ceiling": 48,   # Notes below this are likely bass
    "melody_pitch_floor": 60,   # Notes above this are likely melody
    "chord_polyphony_min": 3,   # Min simultaneous notes for chord detection
    "bass_weight": 1.0,
    "chords_weight": 1.0,
    "melody_weight": 1.0,
    "drums_weight": 1.0,
}

GENRE_PRESETS: Dict[str, Dict[str, Any]] = {
    "dubstep": {
        "bpm_range": (140, 150),
        "default_bpm": 140,
        "prompt_prefix": "aggressive dubstep",
        "prompt_hints": "wobble bass, heavy sidechain, halftime drums, distorted synths",
        "description": "Heavy wobble bass, halftime drums, aggressive drops",
        "separation_hints": {
            "bass_pitch_ceiling": 55,   # Dubstep bass sits higher
            "melody_pitch_floor": 65,
            "chord_polyphony_min": 3,
            "bass_weight": 1.3,         # Emphasize bass detection
            "chords_weight": 0.9,
            "melody_weight": 1.0,
            "drums_weight": 1.0,
        },
    },
    "dnb": {
        "bpm_range": (170, 180),
        "default_bpm": 174,
        "prompt_prefix": "drum and bass",
        "prompt_hints": "fast breakbeats, rolling bassline, amen break, reese bass",
        "description": "Fast breakbeats, rolling bass, high energy",
        "separation_hints": {
            "bass_pitch_ceiling": 50,
            "melody_pitch_floor": 60,
            "chord_polyphony_min": 3,
            "bass_weight": 1.2,
            "chords_weight": 0.8,
            "melody_weight": 1.0,
            "drums_weight": 1.3,        # DnB is drum-heavy
        },
    },
    "house": {
        "bpm_range": (120, 130),
        "default_bpm": 125,
        "prompt_prefix": "house music",
        "prompt_hints": "four on the floor kick, groovy bassline, disco influence",
        "description": "Four-on-the-floor, groovy, dance-floor ready",
        "separation_hints": {
            "bass_pitch_ceiling": 48,
            "melody_pitch_floor": 60,
            "chord_polyphony_min": 3,
            "bass_weight": 1.0,
            "chords_weight": 1.1,
            "melody_weight": 1.0,
            "drums_weight": 1.0,
        },
    },
    "techno": {
        "bpm_range": (130, 145),
        "default_bpm": 135,
        "prompt_prefix": "techno",
        "prompt_hints": "driving kick, industrial, hypnotic, repetitive, acid",
        "description": "Dark, driving, industrial, hypnotic",
        "separation_hints": {
            "bass_pitch_ceiling": 50,
            "melody_pitch_floor": 62,
            "chord_polyphony_min": 3,
            "bass_weight": 1.1,
            "chords_weight": 0.8,
            "melody_weight": 0.9,
            "drums_weight": 1.3,
        },
    },
    "trance": {
        "bpm_range": (135, 145),
        "default_bpm": 140,
        "prompt_prefix": "trance music",
        "prompt_hints": "euphoric pads, arpeggiated synths, uplifting melody, supersaw",
        "description": "Euphoric, uplifting, big melodies",
        "separation_hints": {
            "bass_pitch_ceiling": 48,
            "melody_pitch_floor": 58,
            "chord_polyphony_min": 2,   # Trance uses big stacked chords
            "bass_weight": 1.0,
            "chords_weight": 1.2,
            "melody_weight": 1.3,       # Melody-heavy genre
            "drums_weight": 0.9,
        },
    },
    "lofi": {
        "bpm_range": (70, 90),
        "default_bpm": 80,
        "prompt_prefix": "lo-fi hip hop",
        "prompt_hints": "vinyl crackle, jazzy chords, mellow drums, warm",
        "description": "Chill, jazzy, warm, vinyl aesthetic",
        "separation_hints": {
            "bass_pitch_ceiling": 50,
            "melody_pitch_floor": 55,
            "chord_polyphony_min": 2,
            "bass_weight": 1.0,
            "chords_weight": 1.3,       # Jazzy chords are key
            "melody_weight": 1.0,
            "drums_weight": 0.9,
        },
    },
    "trap": {
        "bpm_range": (130, 170),
        "default_bpm": 150,
        "prompt_prefix": "trap beat",
        "prompt_hints": "808 bass, hi-hat rolls, snare rolls, dark",
        "description": "808s, hi-hat rolls, hard-hitting",
        "separation_hints": {
            "bass_pitch_ceiling": 52,   # 808s sit pretty low but can go higher
            "melody_pitch_floor": 60,
            "chord_polyphony_min": 3,
            "bass_weight": 1.4,         # 808 bass is central
            "chords_weight": 0.8,
            "melody_weight": 1.0,
            "drums_weight": 1.2,
        },
    },
    "future-bass": {
        "bpm_range": (140, 160),
        "default_bpm": 150,
        "prompt_prefix": "future bass",
        "prompt_hints": "supersaws, chopped vocals, lush chords, sidechain",
        "description": "Lush chords, supersaws, emotional drops",
        "separation_hints": {
            "bass_pitch_ceiling": 50,
            "melody_pitch_floor": 58,
            "chord_polyphony_min": 2,
            "bass_weight": 1.0,
            "chords_weight": 1.4,       # Chord-driven genre
            "melody_weight": 1.1,
            "drums_weight": 0.9,
        },
    },
}


def get_full_prompt(genre: Optional[str], user_prompt: str) -> str:
    """Combine genre preset with user prompt for better generation.

    Args:
        genre: Genre key (e.g. 'dubstep') or None.
        user_prompt: User's text prompt.

    Returns:
        Enhanced prompt string.
    """
    if not genre:
        return user_prompt

    preset = GENRE_PRESETS.get(genre)
    if not preset:
        return user_prompt

    return f"{preset['prompt_prefix']}. {preset['prompt_hints']}. {user_prompt}"


def get_default_bpm(genre: Optional[str]) -> int:
    """Get default BPM for a genre.

    Args:
        genre: Genre key or None.

    Returns:
        Default BPM (140 if genre not found).
    """
    if not genre:
        return 140

    preset = GENRE_PRESETS.get(genre)
    return preset["default_bpm"] if preset else 140


def get_separation_hints(genre: Optional[str] = None) -> Dict[str, Any]:
    """Get track separation hints for a genre.

    Args:
        genre: Genre key or None for defaults.

    Returns:
        Dict of separation hint parameters.
    """
    if not genre:
        return DEFAULT_SEPARATION_HINTS.copy()

    preset = GENRE_PRESETS.get(genre)
    if not preset or "separation_hints" not in preset:
        return DEFAULT_SEPARATION_HINTS.copy()

    # Merge with defaults so all keys are present
    hints = DEFAULT_SEPARATION_HINTS.copy()
    hints.update(preset["separation_hints"])
    return hints
