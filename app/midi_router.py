"""MIDI Router — Sends generated tracks to DAW via virtual MIDI ports."""

import logging
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import pretty_midi
import rtmidi

logger = logging.getLogger(__name__)

# MIDI channel assignments (0-indexed)
TRACK_CHANNELS: Dict[str, int] = {
    "drums": 9,   # Channel 10 — GM drums
    "bass": 0,    # Channel 1
    "chords": 1,  # Channel 2
    "melody": 2,  # Channel 3
}

# Track names in standard order
TRACK_NAMES = ("drums", "bass", "chords", "melody")


class MidiRouter:
    """Manages virtual MIDI output ports and routes track data to DAW."""

    def __init__(self, port_prefix: str = "Miditude") -> None:
        """Initialize MIDI output ports.

        Args:
            port_prefix: Prefix for virtual port names (e.g. 'Miditude' →
                        'Miditude-Drums', 'Miditude-Bass', etc.).
        """
        self.port_prefix = port_prefix
        self.ports: Dict[str, Optional[rtmidi.MidiOut]] = {}
        self._stop_event = threading.Event()
        self._playback_thread: Optional[threading.Thread] = None
        self._setup_ports()

    def _setup_ports(self) -> None:
        """Open or create virtual MIDI ports for each track."""
        is_windows = sys.platform == "win32"

        for track_name in TRACK_NAMES:
            port_name = f"{self.port_prefix}-{track_name.capitalize()}"
            midi_out = rtmidi.MidiOut()
            available = midi_out.get_ports()

            # Try to find existing port (e.g. from loopMIDI on Windows)
            port_idx = None
            for i, name in enumerate(available):
                if port_name.lower() in name.lower():
                    port_idx = i
                    break

            if port_idx is not None:
                midi_out.open_port(port_idx)
                logger.info("Opened existing MIDI port: %s", available[port_idx])
            elif is_windows:
                # Windows doesn't support virtual MIDI ports natively.
                # User must create them in loopMIDI.
                logger.warning(
                    "MIDI port '%s' not found. "
                    "Please create it in loopMIDI (https://www.tobias-erichsen.de/software/loopmidi.html)",
                    port_name,
                )
                midi_out.close_port()
                self.ports[track_name] = None
                continue
            else:
                # macOS / Linux: create virtual port
                midi_out.open_virtual_port(port_name)
                logger.info("Created virtual MIDI port: %s", port_name)

            self.ports[track_name] = midi_out

    @property
    def available_ports(self) -> List[str]:
        """Return list of track names that have active MIDI ports."""
        return [name for name, port in self.ports.items() if port is not None]

    def send_tracks(
        self,
        tracks: Dict[str, pretty_midi.Instrument],
        bpm: int = 140,
    ) -> Dict[str, int]:
        """Send all tracks to DAW via MIDI (non-realtime blast).

        Sends note-on/note-off messages as fast as possible with small
        delays to prevent MIDI buffer overflow.

        Args:
            tracks: Dict of track_name → PrettyMIDI Instrument.
            bpm: Tempo (for reference, not used in timing here).

        Returns:
            Dict of track_name → note count sent.
        """
        track_info: Dict[str, int] = {}

        for track_name, instrument in tracks.items():
            port = self.ports.get(track_name)
            if port is None:
                logger.debug("Skipping track '%s' (no MIDI port)", track_name)
                track_info[track_name] = 0
                continue

            channel = TRACK_CHANNELS.get(track_name, 0)
            notes = instrument.notes
            track_info[track_name] = len(notes)

            if not notes:
                continue

            # Build event list (note_on and note_off)
            events: List[Tuple[float, str, int, int]] = []
            for note in notes:
                events.append((note.start, "on", note.pitch, note.velocity))
                events.append((note.end, "off", note.pitch, 0))

            # Sort by time
            events.sort(key=lambda e: e[0])

            # Send all events with small delay between each
            for _, event_type, pitch, velocity in events:
                try:
                    if event_type == "on":
                        port.send_message([0x90 | channel, pitch, velocity])
                    else:
                        port.send_message([0x80 | channel, pitch, 0])
                except Exception as exc:
                    logger.error(
                        "Failed to send MIDI message on '%s': %s",
                        track_name,
                        exc,
                    )
                    break
                time.sleep(0.001)

        total = sum(track_info.values())
        logger.info(
            "Sent %d notes across %d tracks", total, len(track_info)
        )
        return track_info

    def send_realtime(
        self,
        tracks: Dict[str, pretty_midi.Instrument],
        bpm: int = 140,
        position_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        """Send tracks in real-time at actual tempo (for live preview).

        Blocks until playback completes or is stopped via stop_playback().

        Args:
            tracks: Dict of track_name → PrettyMIDI Instrument.
            bpm: Tempo (for reference).
            position_callback: Called with current playback position in seconds.
        """
        self._stop_event.clear()

        # Collect all events across all tracks with port info
        all_events: List[Tuple[float, str, Optional[rtmidi.MidiOut], int, int, int]] = []

        for track_name, instrument in tracks.items():
            port = self.ports.get(track_name)
            if port is None:
                continue

            channel = TRACK_CHANNELS.get(track_name, 0)

            for note in instrument.notes:
                all_events.append(
                    (note.start, "on", port, channel, note.pitch, note.velocity)
                )
                all_events.append(
                    (note.end, "off", port, channel, note.pitch, 0)
                )

        if not all_events:
            return

        # Sort by time
        all_events.sort(key=lambda e: e[0])

        logger.info("Starting real-time playback (%d events)", len(all_events))

        # Play in real time
        start_time = time.time()
        for event_time, event_type, port, channel, pitch, velocity in all_events:
            if self._stop_event.is_set():
                logger.info("Playback stopped by user")
                self.panic()
                return

            # Wait until event time
            wait = event_time - (time.time() - start_time)
            if wait > 0:
                # Use small sleep intervals so we can check stop flag
                while wait > 0.01 and not self._stop_event.is_set():
                    time.sleep(0.01)
                    wait = event_time - (time.time() - start_time)
                if self._stop_event.is_set():
                    self.panic()
                    return
                if wait > 0:
                    time.sleep(wait)

            try:
                if event_type == "on":
                    port.send_message([0x90 | channel, pitch, velocity])
                else:
                    port.send_message([0x80 | channel, pitch, 0])
            except Exception as exc:
                logger.error("Realtime MIDI send error: %s", exc)

            if position_callback:
                try:
                    position_callback(time.time() - start_time)
                except Exception:
                    pass

        logger.info("Playback complete")

    def start_preview(
        self,
        tracks: Dict[str, pretty_midi.Instrument],
        bpm: int = 140,
        position_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        """Start real-time playback in a background thread.

        Args:
            tracks: Dict of track_name → PrettyMIDI Instrument.
            bpm: Tempo.
            position_callback: Called with current position in seconds.
        """
        self.stop_playback()  # Stop any existing playback

        self._playback_thread = threading.Thread(
            target=self.send_realtime,
            args=(tracks, bpm, position_callback),
            daemon=True,
        )
        self._playback_thread.start()
        logger.info("Preview playback started in background thread")

    def stop_playback(self) -> None:
        """Stop any running preview playback."""
        self._stop_event.set()
        if self._playback_thread and self._playback_thread.is_alive():
            self._playback_thread.join(timeout=2.0)
            logger.info("Preview playback stopped")
        self._playback_thread = None

    @property
    def is_playing(self) -> bool:
        """Check if preview playback is currently active."""
        return (
            self._playback_thread is not None
            and self._playback_thread.is_alive()
        )

    def panic(self) -> None:
        """Send all-notes-off on all ports/channels (MIDI panic)."""
        for port in self.ports.values():
            if port is None:
                continue
            try:
                for ch in range(16):
                    port.send_message([0xB0 | ch, 123, 0])
            except Exception as exc:
                logger.error("MIDI panic error: %s", exc)

    def close(self) -> None:
        """Stop playback and close all MIDI ports."""
        self.stop_playback()
        self.panic()
        for name, port in self.ports.items():
            if port is not None:
                try:
                    port.close_port()
                except Exception as exc:
                    logger.error("Error closing port '%s': %s", name, exc)
        self.ports.clear()
        logger.info("All MIDI ports closed")
