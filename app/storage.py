"""Generation Storage — In-memory store for generated MIDI data."""

import logging
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import pretty_midi

logger = logging.getLogger(__name__)

DEFAULT_MAX_GENERATIONS = 50


class GenerationStore:
    """Thread-safe in-memory store for generation results with LRU eviction."""

    def __init__(self, max_size: int = DEFAULT_MAX_GENERATIONS) -> None:
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._max_size = max_size

    def save(
        self,
        tracks: Dict[str, pretty_midi.Instrument],
        bpm: int,
        prompt: str,
        genre: Optional[str] = None,
    ) -> str:
        """Save a generation and return its ID."""
        gen_id = str(uuid.uuid4())

        # Evict oldest if at capacity
        while len(self._store) >= self._max_size:
            evicted_id, _ = self._store.popitem(last=False)
            logger.debug("Evicted generation %s (capacity limit)", evicted_id)

        self._store[gen_id] = {
            "tracks": tracks,
            "bpm": bpm,
            "prompt": prompt,
            "genre": genre,
            "timestamp": time.time(),
        }
        logger.info("Saved generation %s (%d stored)", gen_id, len(self._store))
        return gen_id

    def get(self, gen_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a generation by ID. Returns None if not found."""
        return self._store.get(gen_id)

    def delete(self, gen_id: str) -> bool:
        """Delete a generation. Returns True if it existed."""
        if gen_id in self._store:
            del self._store[gen_id]
            return True
        return False

    def update_track(
        self, gen_id: str, track_name: str, instrument: pretty_midi.Instrument
    ) -> bool:
        """Replace a single track in a stored generation."""
        gen = self._store.get(gen_id)
        if gen is None:
            return False
        gen["tracks"][track_name] = instrument
        return True

    def list_generations(self) -> List[Dict[str, Any]]:
        """Return metadata for all stored generations (newest first)."""
        result = []
        for gen_id, data in reversed(self._store.items()):
            track_info = {
                name: len(inst.notes) for name, inst in data["tracks"].items()
            }
            result.append(
                {
                    "generation_id": gen_id,
                    "prompt": data["prompt"],
                    "bpm": data["bpm"],
                    "genre": data["genre"],
                    "timestamp": data["timestamp"],
                    "tracks": track_info,
                }
            )
        return result

    @property
    def count(self) -> int:
        return len(self._store)
