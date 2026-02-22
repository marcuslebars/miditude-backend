"""LLM Orchestrator — Interprets prompts into per-track generation instructions."""

import json
import os
import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM_PROMPT = """You are a music production AI assistant. Given a user's description of the music they want, you must break it down into specific generation instructions for 4 tracks: drums, bass, chords, and melody.

For each track, provide:
- description: A detailed musical description for that track
- octave_range: [low, high] MIDI octave range
- note_density: "sparse", "moderate", "dense"
- note_length: "staccato", "normal", "legato", "mixed"
- style_hints: genre-specific playing style notes
- musicgen_prompt: A text prompt optimized for MusicGen audio generation

Also provide global settings:
- key: overall key (e.g. "C", "F#")
- scale: scale type (minor, major, dorian, phrygian, etc.)
- tempo: BPM
- time_signature: e.g. "4/4"
- bars: number of bars to generate
- genre: detected/specified genre
- energy: low/medium/high
- feel: straight/swing/halftime/doubletime

Respond ONLY with valid JSON. No explanation, no markdown.

Example output:
{
  "global": {
    "key": "C",
    "scale": "minor",
    "tempo": 150,
    "time_signature": "4/4",
    "bars": 8,
    "genre": "dubstep",
    "energy": "high",
    "feel": "halftime"
  },
  "tracks": {
    "drums": {
      "description": "Halftime dubstep drums with heavy kick on 1 and 3, sharp snare on 3, sparse hi-hats with occasional rolls",
      "octave_range": [1, 3],
      "note_density": "moderate",
      "note_length": "staccato",
      "style_hints": "halftime feel, heavy sidechain, leave space for bass drops",
      "musicgen_prompt": "dubstep halftime drum pattern, heavy kick, sharp snare, 150 bpm"
    },
    "bass": {
      "description": "Aggressive wobble bass in C minor, low register, rhythmic modulation",
      "octave_range": [1, 3],
      "note_density": "moderate",
      "note_length": "mixed",
      "style_hints": "wobble bass rhythm, pitch bends, aggressive tone",
      "musicgen_prompt": "aggressive dubstep wobble bass, deep sub bass, 150 bpm, dark"
    },
    "chords": {
      "description": "Dark minor chord stabs, sparse hits on downbeats",
      "octave_range": [3, 5],
      "note_density": "sparse",
      "note_length": "staccato",
      "style_hints": "minor chord stabs, atmospheric, tension building",
      "musicgen_prompt": "dark dubstep chord stabs, atmospheric pads, minor key, 150 bpm"
    },
    "melody": {
      "description": "Aggressive lead melody in C minor, fast arpeggiated runs",
      "octave_range": [4, 6],
      "note_density": "dense",
      "note_length": "staccato",
      "style_hints": "aggressive lead, pitch bends, screaming synth feel",
      "musicgen_prompt": "aggressive dubstep lead synth melody, high pitched, 150 bpm"
    }
  }
}"""


class Orchestrator:
    """LLM-powered prompt interpreter that breaks down music requests into per-track instructions."""

    def __init__(self):
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = "claude-sonnet-4-20250514"
        self.has_llm = bool(self.api_key)

        if self.has_llm:
            logger.info("Orchestrator: Using Claude API")
        else:
            logger.warning("Orchestrator: No ANTHROPIC_API_KEY — using rule-based fallback")

    async def interpret_prompt(
        self, prompt: str, bpm: int = 140, duration: float = 8.0, genre: Optional[str] = None
    ) -> dict:
        """Interpret a user prompt into per-track generation instructions."""
        if self.has_llm:
            return await self._llm_interpret(prompt, bpm, duration, genre)
        return self._rule_based_interpret(prompt, bpm, duration, genre)

    async def _llm_interpret(
        self, prompt: str, bpm: int, duration: float, genre: Optional[str] = None
    ) -> dict:
        """Use Claude to interpret the prompt."""
        bars = max(4, int((bpm / 60) * duration / 4))
        user_message = f"User wants: {prompt}"
        if genre:
            user_message += f"\nGenre: {genre}"
        user_message += f"\nTempo: {bpm} BPM\nDuration: {duration}s\nApproximate bars: {bars}"

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "max_tokens": 2000,
                        "system": ORCHESTRATOR_SYSTEM_PROMPT,
                        "messages": [{"role": "user", "content": user_message}],
                    },
                    timeout=30.0,
                )

                if response.status_code != 200:
                    logger.warning("LLM API error %d, falling back to rules", response.status_code)
                    return self._rule_based_interpret(prompt, bpm, duration, genre)

                text = response.json()["content"][0]["text"]
                return json.loads(text)

        except Exception as e:
            logger.warning("LLM error: %s, falling back to rules", e)
            return self._rule_based_interpret(prompt, bpm, duration, genre)

    def _rule_based_interpret(
        self, prompt: str, bpm: int, duration: float, genre: Optional[str] = None
    ) -> dict:
        """Fallback rule-based interpretation when no LLM is available."""
        from app.presets import GENRE_PRESETS

        if not genre:
            prompt_lower = prompt.lower()
            for g in GENRE_PRESETS:
                if g.replace("-", " ") in prompt_lower or g.replace("-", "") in prompt_lower:
                    genre = g
                    break
            if not genre:
                genre = "dubstep"

        preset = GENRE_PRESETS.get(genre, GENRE_PRESETS["dubstep"])
        bars = max(4, int((bpm / 60) * duration / 4))
        key, scale = self._detect_key(prompt)
        energy = self._detect_energy(prompt)

        return {
            "global": {
                "key": key,
                "scale": scale,
                "tempo": bpm,
                "time_signature": "4/4",
                "bars": bars,
                "genre": genre,
                "energy": energy,
                "feel": "halftime" if genre in ("dubstep", "trap") else "straight",
            },
            "tracks": {
                "drums": {
                    "description": f"{genre} drum pattern, {bpm} bpm",
                    "octave_range": [1, 3],
                    "note_density": "dense" if energy == "high" else "moderate",
                    "note_length": "staccato",
                    "style_hints": preset.get("prompt_hints", ""),
                    "musicgen_prompt": f"{preset['prompt_prefix']} drums, {bpm} bpm, {energy} energy",
                },
                "bass": {
                    "description": f"{genre} bassline in {key} {scale}, {bpm} bpm",
                    "octave_range": [1, 3],
                    "note_density": "moderate",
                    "note_length": "mixed",
                    "style_hints": preset.get("prompt_hints", ""),
                    "musicgen_prompt": f"{preset['prompt_prefix']} bass, {key} {scale}, {bpm} bpm",
                },
                "chords": {
                    "description": f"{genre} chords in {key} {scale}, {bpm} bpm",
                    "octave_range": [3, 5],
                    "note_density": "sparse",
                    "note_length": "legato" if energy == "low" else "staccato",
                    "style_hints": preset.get("prompt_hints", ""),
                    "musicgen_prompt": f"{preset['prompt_prefix']} chords pads, {key} {scale}, {bpm} bpm",
                },
                "melody": {
                    "description": f"{genre} melody in {key} {scale}, {bpm} bpm",
                    "octave_range": [4, 6],
                    "note_density": "moderate",
                    "note_length": "mixed",
                    "style_hints": preset.get("prompt_hints", ""),
                    "musicgen_prompt": f"{preset['prompt_prefix']} lead melody, {key} {scale}, {bpm} bpm",
                },
            },
        }

    @staticmethod
    def _detect_key(prompt: str) -> tuple:
        key, scale = "C", "minor"
        for k in ["C#", "Db", "D#", "Eb", "F#", "Gb", "G#", "Ab", "A#", "Bb",
                   "C", "D", "E", "F", "G", "A", "B"]:
            if k.lower() in prompt.lower():
                key = k
                break
        if "major" in prompt.lower():
            scale = "major"
        return key, scale

    @staticmethod
    def _detect_energy(prompt: str) -> str:
        p = prompt.lower()
        if any(w in p for w in ("chill", "soft", "mellow", "ambient", "calm")):
            return "low"
        if any(w in p for w in ("moderate", "groovy", "smooth")):
            return "medium"
        return "high"
