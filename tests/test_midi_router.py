"""Tests for the MIDI router."""

import sys
from unittest.mock import MagicMock, patch, call

import pretty_midi

from app.midi_router import MidiRouter, TRACK_CHANNELS, TRACK_NAMES


class TestMidiRouterSetup:
    def test_opens_existing_ports(self, mock_rtmidi):
        """If loopMIDI ports exist, they should be opened."""
        mock_out = mock_rtmidi.MidiOut.return_value
        mock_out.get_ports.return_value = [
            "Miditude-Drums 0",
            "Miditude-Bass 1",
            "Miditude-Chords 2",
            "Miditude-Melody 3",
        ]

        router = MidiRouter(port_prefix="Miditude")

        # Should have opened 4 ports
        assert mock_out.open_port.call_count == 4

    @patch("app.midi_router.sys")
    def test_windows_no_virtual_ports(self, mock_sys, mock_rtmidi):
        """On Windows, missing ports should log warning, not crash."""
        mock_sys.platform = "win32"
        mock_out = mock_rtmidi.MidiOut.return_value
        mock_out.get_ports.return_value = []  # No loopMIDI ports

        router = MidiRouter(port_prefix="Miditude")

        # All ports should be None
        for name in TRACK_NAMES:
            assert router.ports[name] is None

        # virtual_port should NOT have been called
        mock_out.open_virtual_port.assert_not_called()

    @patch("app.midi_router.sys")
    def test_linux_creates_virtual_ports(self, mock_sys, mock_rtmidi):
        """On Linux/macOS, virtual ports should be created."""
        mock_sys.platform = "linux"
        mock_out = mock_rtmidi.MidiOut.return_value
        mock_out.get_ports.return_value = []

        router = MidiRouter(port_prefix="Miditude")

        assert mock_out.open_virtual_port.call_count == 4

    def test_available_ports(self, mock_rtmidi):
        """available_ports should list tracks with active ports."""
        mock_out = mock_rtmidi.MidiOut.return_value
        mock_out.get_ports.return_value = ["Miditude-Bass 0"]

        # We need to handle the case where only one port is found
        # Since each track creates its own MidiOut, we need all to find the port
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {
            "drums": None,
            "bass": MagicMock(),
            "chords": None,
            "melody": MagicMock(),
        }
        router._stop_event = MagicMock()
        router._playback_thread = None

        assert sorted(router.available_ports) == ["bass", "melody"]


class TestSendTracks:
    def test_sends_note_on_off(self, mock_rtmidi):
        """send_tracks should send note_on and note_off messages."""
        mock_port = MagicMock()
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {"bass": mock_port}
        router._stop_event = MagicMock()
        router._playback_thread = None

        bass = pretty_midi.Instrument(program=38, name="Bass")
        bass.notes.append(
            pretty_midi.Note(velocity=100, pitch=40, start=0.0, end=0.5)
        )

        result = router.send_tracks({"bass": bass}, bpm=140)

        assert result["bass"] == 1
        assert mock_port.send_message.call_count == 2  # note_on + note_off

    def test_skips_none_ports(self):
        """Tracks with None ports should be skipped."""
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {"drums": None, "bass": MagicMock()}
        router._stop_event = MagicMock()
        router._playback_thread = None

        drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        drums.notes.append(
            pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.1)
        )
        bass = pretty_midi.Instrument(program=38, name="Bass")

        result = router.send_tracks({"drums": drums, "bass": bass}, bpm=140)

        assert result["drums"] == 0  # Skipped
        assert result["bass"] == 0

    def test_empty_notes(self):
        """Tracks with no notes should report 0."""
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {"melody": MagicMock()}
        router._stop_event = MagicMock()
        router._playback_thread = None

        melody = pretty_midi.Instrument(program=81, name="Melody")
        result = router.send_tracks({"melody": melody}, bpm=140)

        assert result["melody"] == 0


class TestPanic:
    def test_sends_all_notes_off(self):
        """Panic should send CC 123 on all 16 channels for each port."""
        mock_port = MagicMock()
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {"bass": mock_port}
        router._stop_event = MagicMock()
        router._playback_thread = None

        router.panic()

        assert mock_port.send_message.call_count == 16
        # Verify CC 123 was sent
        for ch in range(16):
            mock_port.send_message.assert_any_call([0xB0 | ch, 123, 0])

    def test_panic_skips_none_ports(self):
        """Panic should not crash on None ports."""
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {"drums": None, "bass": MagicMock()}
        router._stop_event = MagicMock()
        router._playback_thread = None

        # Should not raise
        router.panic()


class TestClose:
    def test_close_calls_panic_and_close_port(self):
        """Close should panic, then close all ports."""
        mock_port = MagicMock()
        router = MidiRouter.__new__(MidiRouter)
        router.ports = {"bass": mock_port}
        router._stop_event = MagicMock()
        router._playback_thread = None
        router.port_prefix = "Miditude"

        router.close()

        mock_port.close_port.assert_called_once()
        assert len(router.ports) == 0
