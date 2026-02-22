"""Shared test fixtures for Miditude backend tests."""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pretty_midi


@pytest.fixture
def sample_midi() -> pretty_midi.PrettyMIDI:
    """Create a sample PrettyMIDI object with notes across different registers."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=140)

    inst = pretty_midi.Instrument(program=0, name="Piano")

    # Bass notes (C2-B2, pitch 36-47)
    for i in range(4):
        inst.notes.append(
            pretty_midi.Note(velocity=80, pitch=36 + i * 3, start=i * 0.5, end=i * 0.5 + 0.4)
        )

    # Chord notes (3 simultaneous, C4-E4-G4, pitch 60-64-67)
    for i in range(4):
        t = i * 1.0
        for p in [60, 64, 67]:
            inst.notes.append(
                pretty_midi.Note(velocity=70, pitch=p, start=t, end=t + 0.8)
            )

    # Melody notes (C5-G5, pitch 72-79)
    for i in range(8):
        inst.notes.append(
            pretty_midi.Note(velocity=90, pitch=72 + i, start=i * 0.25, end=i * 0.25 + 0.2)
        )

    midi.instruments.append(inst)
    return midi


@pytest.fixture
def sample_drum_midi() -> pretty_midi.PrettyMIDI:
    """Create a sample PrettyMIDI object with drum notes."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=140)

    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for i in range(8):
        drums.notes.append(
            pretty_midi.Note(velocity=100, pitch=36, start=i * 0.5, end=i * 0.5 + 0.1)
        )
    midi.instruments.append(drums)

    return midi


@pytest.fixture
def empty_midi() -> pretty_midi.PrettyMIDI:
    """Create an empty PrettyMIDI object."""
    return pretty_midi.PrettyMIDI(initial_tempo=120)


@pytest.fixture
def mock_torch():
    """Mock torch to avoid GPU requirements."""
    with patch("app.generator.torch") as mock:
        mock.cuda.is_available.return_value = False
        mock.no_grad.return_value.__enter__ = MagicMock()
        mock.no_grad.return_value.__exit__ = MagicMock()
        yield mock


@pytest.fixture
def mock_musicgen():
    """Mock the MusicGen model to avoid loading the actual model."""
    with patch("app.generator.MusicGenerator.__init__", return_value=None) as mock_init:
        yield mock_init


@pytest.fixture
def mock_rtmidi():
    """Mock rtmidi to avoid needing real MIDI ports."""
    with patch("app.midi_router.rtmidi") as mock:
        mock_out = MagicMock()
        mock_out.get_ports.return_value = []
        mock.MidiOut.return_value = mock_out
        yield mock


@pytest.fixture
def mock_generator():
    """Create a fully mocked MusicGenerator."""
    gen = MagicMock()
    gen.device = "cpu"
    gen.generate_audio.return_value = "/tmp/fake_audio.wav"

    # Return a valid PrettyMIDI object from audio_to_midi
    midi = pretty_midi.PrettyMIDI(initial_tempo=140)
    inst = pretty_midi.Instrument(program=0)
    for i in range(4):
        inst.notes.append(
            pretty_midi.Note(velocity=80, pitch=40 + i * 10, start=i * 0.5, end=i * 0.5 + 0.3)
        )
    midi.instruments.append(inst)
    gen.audio_to_midi.return_value = midi

    # separate_tracks returns proper dict
    tracks = {
        "drums": pretty_midi.Instrument(program=0, is_drum=True, name="Drums"),
        "bass": pretty_midi.Instrument(program=38, name="Bass"),
        "chords": pretty_midi.Instrument(program=89, name="Chords"),
        "melody": pretty_midi.Instrument(program=81, name="Melody"),
    }
    tracks["bass"].notes.append(
        pretty_midi.Note(velocity=80, pitch=40, start=0, end=0.5)
    )
    gen.separate_tracks.return_value = tracks

    return gen


@pytest.fixture
def mock_router():
    """Create a fully mocked MidiRouter."""
    router = MagicMock()
    router.available_ports = ["drums", "bass", "chords", "melody"]
    router.send_tracks.return_value = {"drums": 0, "bass": 1, "chords": 0, "melody": 0}
    router.is_playing = False
    return router
