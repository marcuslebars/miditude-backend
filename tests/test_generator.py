"""Tests for the music generator — track separation logic."""

import pretty_midi

from app.generator import (
    MusicGenerator,
    _compute_density_map,
    _group_simultaneous_notes,
    _score_group,
)
from app.presets import DEFAULT_SEPARATION_HINTS


class TestGroupSimultaneousNotes:
    def test_single_note(self):
        notes = [pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.5)]
        groups = _group_simultaneous_notes(notes)
        assert len(groups) == 1
        assert len(groups[0]) == 1

    def test_simultaneous_notes(self):
        notes = [
            pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.5),
            pretty_midi.Note(velocity=80, pitch=64, start=0.01, end=0.5),
            pretty_midi.Note(velocity=80, pitch=67, start=0.02, end=0.5),
        ]
        groups = _group_simultaneous_notes(notes)
        assert len(groups) == 1
        assert len(groups[0]) == 3

    def test_sequential_notes(self):
        notes = [
            pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.5),
            pretty_midi.Note(velocity=80, pitch=64, start=0.5, end=1.0),
            pretty_midi.Note(velocity=80, pitch=67, start=1.0, end=1.5),
        ]
        groups = _group_simultaneous_notes(notes)
        assert len(groups) == 3

    def test_empty(self):
        assert _group_simultaneous_notes([]) == []


class TestScoreGroup:
    def test_low_pitch_scores_bass(self):
        notes = [pretty_midi.Note(velocity=80, pitch=36, start=0.0, end=0.4)]
        hints = DEFAULT_SEPARATION_HINTS.copy()
        density = {0.0: 1}

        scores = _score_group(notes, hints, density)
        assert scores["bass"] > scores["melody"]
        assert scores["bass"] > scores["chords"]

    def test_high_pitch_scores_melody(self):
        notes = [pretty_midi.Note(velocity=90, pitch=75, start=0.0, end=0.3)]
        hints = DEFAULT_SEPARATION_HINTS.copy()
        density = {0.0: 1}

        scores = _score_group(notes, hints, density)
        assert scores["melody"] > scores["bass"]

    def test_polyphony_scores_chords(self):
        notes = [
            pretty_midi.Note(velocity=70, pitch=60, start=0.0, end=0.8),
            pretty_midi.Note(velocity=70, pitch=64, start=0.0, end=0.8),
            pretty_midi.Note(velocity=70, pitch=67, start=0.0, end=0.8),
        ]
        hints = DEFAULT_SEPARATION_HINTS.copy()
        density = {0.0: 3}

        scores = _score_group(notes, hints, density)
        assert scores["chords"] > scores["bass"]
        assert scores["chords"] > scores["melody"]

    def test_short_notes_score_drums(self):
        notes = [pretty_midi.Note(velocity=110, pitch=50, start=0.0, end=0.05)]
        hints = DEFAULT_SEPARATION_HINTS.copy()
        density = {0.0: 1}

        scores = _score_group(notes, hints, density)
        assert scores["drums"] > 0

    def test_genre_weights_affect_scores(self):
        notes = [pretty_midi.Note(velocity=80, pitch=45, start=0.0, end=0.4)]
        density = {0.0: 1}

        default_scores = _score_group(notes, DEFAULT_SEPARATION_HINTS.copy(), density)

        boosted_hints = DEFAULT_SEPARATION_HINTS.copy()
        boosted_hints["bass_weight"] = 2.0
        boosted_scores = _score_group(notes, boosted_hints, density)

        assert boosted_scores["bass"] > default_scores["bass"]


class TestSeparateTracks:
    def test_produces_four_tracks(self, sample_midi):
        gen = MusicGenerator.__new__(MusicGenerator)
        tracks = gen.separate_tracks(sample_midi, bpm=140)

        assert "drums" in tracks
        assert "bass" in tracks
        assert "chords" in tracks
        assert "melody" in tracks

    def test_drum_notes_separated(self, sample_drum_midi):
        gen = MusicGenerator.__new__(MusicGenerator)
        tracks = gen.separate_tracks(sample_drum_midi, bpm=140)

        assert len(tracks["drums"].notes) == 8
        assert len(tracks["bass"].notes) == 0

    def test_empty_midi_returns_empty_tracks(self, empty_midi):
        gen = MusicGenerator.__new__(MusicGenerator)
        tracks = gen.separate_tracks(empty_midi, bpm=140)

        for inst in tracks.values():
            assert len(inst.notes) == 0

    def test_bass_notes_go_to_bass(self):
        """Notes in low register should be classified as bass."""
        midi = pretty_midi.PrettyMIDI(initial_tempo=140)
        inst = pretty_midi.Instrument(program=0)
        # All notes below pitch 48
        for i in range(4):
            inst.notes.append(
                pretty_midi.Note(velocity=80, pitch=36 + i, start=i * 0.5, end=i * 0.5 + 0.3)
            )
        midi.instruments.append(inst)

        gen = MusicGenerator.__new__(MusicGenerator)
        tracks = gen.separate_tracks(midi, bpm=140)
        assert len(tracks["bass"].notes) == 4

    def test_chord_detection(self):
        """3+ simultaneous notes in mid register should be chords."""
        midi = pretty_midi.PrettyMIDI(initial_tempo=120)
        inst = pretty_midi.Instrument(program=0)
        # C major chord at C4
        for pitch in [60, 64, 67]:
            inst.notes.append(
                pretty_midi.Note(velocity=70, pitch=pitch, start=0.0, end=1.0)
            )
        midi.instruments.append(inst)

        gen = MusicGenerator.__new__(MusicGenerator)
        tracks = gen.separate_tracks(midi, bpm=120)
        assert len(tracks["chords"].notes) == 3

    def test_genre_aware_separation(self):
        """Different genres should potentially classify the same notes differently."""
        midi = pretty_midi.PrettyMIDI(initial_tempo=140)
        inst = pretty_midi.Instrument(program=0)
        # Notes at pitch 50 — borderline bass/mid depending on genre
        for i in range(4):
            inst.notes.append(
                pretty_midi.Note(velocity=80, pitch=50, start=i * 0.5, end=i * 0.5 + 0.3)
            )
        midi.instruments.append(inst)

        gen = MusicGenerator.__new__(MusicGenerator)

        # Dubstep has bass_pitch_ceiling=55, so pitch 50 should be bass
        dubstep_tracks = gen.separate_tracks(midi, bpm=140, genre="dubstep")
        # House has bass_pitch_ceiling=48, so pitch 50 should NOT be bass
        house_tracks = gen.separate_tracks(midi, bpm=125, genre="house")

        dubstep_bass_count = len(dubstep_tracks["bass"].notes)
        house_bass_count = len(house_tracks["bass"].notes)

        # Dubstep should classify more (or all) as bass
        assert dubstep_bass_count >= house_bass_count


class TestComputeDensityMap:
    def test_single_note(self):
        notes = [pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.5)]
        density = _compute_density_map(notes)
        assert density[0.0] == 1

    def test_dense_cluster(self):
        notes = [
            pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.1),
            pretty_midi.Note(velocity=80, pitch=62, start=0.1, end=0.2),
            pretty_midi.Note(velocity=80, pitch=64, start=0.2, end=0.3),
        ]
        density = _compute_density_map(notes, window=0.5)
        # All within 0.5s window of each other
        assert density[0.0] >= 2
