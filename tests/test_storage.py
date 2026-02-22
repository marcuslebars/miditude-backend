"""Tests for generation storage."""

import pretty_midi

from app.storage import GenerationStore


def _make_tracks():
    """Helper to create a minimal tracks dict."""
    return {
        "drums": pretty_midi.Instrument(program=0, is_drum=True, name="Drums"),
        "bass": pretty_midi.Instrument(program=38, name="Bass"),
        "chords": pretty_midi.Instrument(program=89, name="Chords"),
        "melody": pretty_midi.Instrument(program=81, name="Melody"),
    }


class TestGenerationStore:
    def test_save_and_get(self):
        store = GenerationStore(max_size=10)
        tracks = _make_tracks()
        gen_id = store.save(tracks, bpm=140, prompt="test")

        result = store.get(gen_id)
        assert result is not None
        assert result["bpm"] == 140
        assert result["prompt"] == "test"
        assert "drums" in result["tracks"]

    def test_get_nonexistent(self):
        store = GenerationStore()
        assert store.get("nonexistent-id") is None

    def test_max_capacity_eviction(self):
        store = GenerationStore(max_size=3)

        ids = []
        for i in range(5):
            gen_id = store.save(_make_tracks(), bpm=120, prompt=f"gen {i}")
            ids.append(gen_id)

        # First two should be evicted
        assert store.get(ids[0]) is None
        assert store.get(ids[1]) is None
        # Last three should exist
        assert store.get(ids[2]) is not None
        assert store.get(ids[3]) is not None
        assert store.get(ids[4]) is not None
        assert store.count == 3

    def test_delete(self):
        store = GenerationStore()
        gen_id = store.save(_make_tracks(), bpm=140, prompt="test")

        assert store.delete(gen_id) is True
        assert store.get(gen_id) is None
        assert store.delete(gen_id) is False

    def test_update_track(self):
        store = GenerationStore()
        gen_id = store.save(_make_tracks(), bpm=140, prompt="test")

        new_bass = pretty_midi.Instrument(program=38, name="New Bass")
        new_bass.notes.append(
            pretty_midi.Note(velocity=100, pitch=36, start=0, end=1.0)
        )

        assert store.update_track(gen_id, "bass", new_bass) is True
        gen = store.get(gen_id)
        assert len(gen["tracks"]["bass"].notes) == 1

    def test_update_track_nonexistent(self):
        store = GenerationStore()
        new_inst = pretty_midi.Instrument(program=0)
        assert store.update_track("bad-id", "bass", new_inst) is False

    def test_list_generations(self):
        store = GenerationStore()
        store.save(_make_tracks(), bpm=140, prompt="first")
        store.save(_make_tracks(), bpm=170, prompt="second")

        gens = store.list_generations()
        assert len(gens) == 2
        # Newest first
        assert gens[0]["prompt"] == "second"
        assert gens[1]["prompt"] == "first"

    def test_list_generations_includes_metadata(self):
        store = GenerationStore()
        store.save(_make_tracks(), bpm=140, prompt="test", genre="dubstep")

        gens = store.list_generations()
        assert gens[0]["genre"] == "dubstep"
        assert gens[0]["bpm"] == 140
        assert "timestamp" in gens[0]
        assert "tracks" in gens[0]
        assert "generation_id" in gens[0]
