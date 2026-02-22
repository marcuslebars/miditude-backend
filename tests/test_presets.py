"""Tests for genre presets."""

from app.presets import (
    GENRE_PRESETS,
    get_default_bpm,
    get_full_prompt,
    get_separation_hints,
)


class TestGetFullPrompt:
    def test_known_genre(self):
        result = get_full_prompt("dubstep", "heavy drops")
        assert "aggressive dubstep" in result
        assert "wobble bass" in result
        assert "heavy drops" in result

    def test_unknown_genre(self):
        result = get_full_prompt("polka", "accordion solo")
        assert result == "accordion solo"

    def test_none_genre(self):
        result = get_full_prompt(None, "some music")
        assert result == "some music"

    def test_all_genres_produce_output(self):
        for genre in GENRE_PRESETS:
            result = get_full_prompt(genre, "test")
            assert len(result) > len("test")


class TestGetDefaultBpm:
    def test_known_genre(self):
        assert get_default_bpm("dubstep") == 140
        assert get_default_bpm("dnb") == 174
        assert get_default_bpm("house") == 125

    def test_unknown_genre(self):
        assert get_default_bpm("polka") == 140

    def test_none_genre(self):
        assert get_default_bpm(None) == 140


class TestGetSeparationHints:
    def test_defaults_returned_for_none(self):
        hints = get_separation_hints(None)
        assert "bass_pitch_ceiling" in hints
        assert "melody_pitch_floor" in hints
        assert hints["bass_pitch_ceiling"] == 48

    def test_genre_overrides(self):
        hints = get_separation_hints("dubstep")
        assert hints["bass_pitch_ceiling"] == 55  # Dubstep bass sits higher

    def test_unknown_genre_returns_defaults(self):
        hints = get_separation_hints("polka")
        assert hints == get_separation_hints(None)

    def test_all_required_keys_present(self):
        required = {"bass_pitch_ceiling", "melody_pitch_floor", "chord_polyphony_min"}
        for genre in GENRE_PRESETS:
            hints = get_separation_hints(genre)
            assert required.issubset(hints.keys()), f"Missing keys for {genre}"
