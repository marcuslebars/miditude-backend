"""Miditude Backend — AI Music Generation Server."""

import asyncio
import io
import logging
import os
import queue
import tempfile
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import pretty_midi
from fastapi import FastAPI, HTTPException, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings, startup_check
from app.generator import GenerationError, MusicGenerator
from app.midi_router import MidiRouter
from app.presets import GENRE_PRESETS, get_default_bpm, get_full_prompt
from app.storage import GenerationStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — initialize models on startup, cleanup on shutdown."""
    settings = get_settings()
    startup_check(settings)

    logger.info("Loading Miditude (model=%s)...", settings.musicgen_model_size)

    app.state.settings = settings
    app.state.generator = MusicGenerator(
        model_size=settings.musicgen_model_size,
        device=settings.device,
    )
    app.state.store = GenerationStore(max_size=settings.max_generations)

    if settings.midi_enabled:
        app.state.router = MidiRouter(port_prefix=settings.midi_port_prefix)
    else:
        app.state.router = None
        logger.info("MIDI routing disabled")

    logger.info("Miditude ready!")
    yield

    # Shutdown
    if app.state.router:
        app.state.router.close()
    logger.info("Miditude shut down")


app = FastAPI(title="Miditude", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str
    bpm: int = 140
    duration: float = 8.0
    genre: Optional[str] = None


class GenerateResponse(BaseModel):
    status: str
    message: str
    tracks: Dict[str, int]
    generation_id: Optional[str] = None


class RegenerateTrackRequest(BaseModel):
    generation_id: str
    track_name: str = Field(..., pattern=r"^(drums|bass|chords|melody)$")
    prompt: Optional[str] = None
    duration: Optional[float] = None


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health")
async def health() -> Dict[str, Any]:
    """Health check endpoint."""
    generator: Optional[MusicGenerator] = getattr(app.state, "generator", None)
    router: Optional[MidiRouter] = getattr(app.state, "router", None)

    return {
        "status": "ok",
        "gpu": generator.device if generator else "not loaded",
        "midi_ports": router.available_ports if router else [],
        "generations_cached": app.state.store.count if hasattr(app.state, "store") else 0,
    }


# ---------------------------------------------------------------------------
# Generate from Text
# ---------------------------------------------------------------------------
@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    """Generate multi-track MIDI from a text prompt and send to DAW."""
    generator: MusicGenerator = app.state.generator
    router: Optional[MidiRouter] = app.state.router
    store: GenerationStore = app.state.store
    settings: Settings = app.state.settings

    # Validate duration
    if req.duration > settings.max_duration:
        raise HTTPException(
            status_code=400,
            detail=f"Duration {req.duration}s exceeds maximum {settings.max_duration}s",
        )

    # Build prompt with genre context
    full_prompt = get_full_prompt(req.genre, req.prompt)

    try:
        # Generate audio
        logger.info("Generating: '%s' @ %dbpm, %.1fs", full_prompt, req.bpm, req.duration)
        audio_path = await asyncio.to_thread(
            generator.generate_audio, full_prompt, req.duration, req.bpm
        )

        # Convert to MIDI
        logger.info("Converting audio to MIDI...")
        midi_data = await asyncio.to_thread(generator.audio_to_midi, audio_path)

        # Separate into tracks
        logger.info("Separating into tracks...")
        tracks = generator.separate_tracks(midi_data, req.bpm, genre=req.genre)

        # Store generation
        gen_id = store.save(tracks, req.bpm, req.prompt, req.genre)

        # Send to DAW
        track_info: Dict[str, int] = {}
        if router:
            logger.info("Sending to DAW...")
            track_info = router.send_tracks(tracks, req.bpm)
        else:
            track_info = {name: len(inst.notes) for name, inst in tracks.items()}

        # Cleanup temp audio
        try:
            os.unlink(audio_path)
        except OSError:
            pass

        total = sum(track_info.values())
        logger.info("Done! %d notes across %d tracks (id=%s)", total, len(track_info), gen_id)

        return GenerateResponse(
            status="ok",
            message=f"Generated and sent to DAW @ {req.bpm}bpm",
            tracks=track_info,
            generation_id=gen_id,
        )

    except GenerationError as exc:
        logger.error("Generation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during generation")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc


# ---------------------------------------------------------------------------
# Generate from Audio Reference
# ---------------------------------------------------------------------------
@app.post("/generate-from-audio")
async def generate_from_audio(
    file: UploadFile = File(...),
    bpm: int = 140,
    style: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate MIDI from a reference audio file."""
    generator: MusicGenerator = app.state.generator
    router: Optional[MidiRouter] = app.state.router
    store: GenerationStore = app.state.store

    # Save uploaded file
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Generate from reference if style provided
        if style:
            logger.info("Generating from reference with style: '%s'", style)
            audio_path = await asyncio.to_thread(
                generator.generate_from_reference, tmp_path, style, bpm
            )
        else:
            audio_path = tmp_path

        # Convert to MIDI
        logger.info("Converting to MIDI...")
        midi_data = await asyncio.to_thread(generator.audio_to_midi, audio_path)

        # Separate and route
        tracks = generator.separate_tracks(midi_data, bpm)
        gen_id = store.save(tracks, bpm, style or "audio reference")

        track_info: Dict[str, int] = {}
        if router:
            track_info = router.send_tracks(tracks, bpm)
        else:
            track_info = {name: len(inst.notes) for name, inst in tracks.items()}

        return {
            "status": "ok",
            "message": f"Converted and sent to DAW @ {bpm}bpm",
            "tracks": track_info,
            "generation_id": gen_id,
        }

    except GenerationError as exc:
        logger.error("Generation from audio failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during audio generation")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc
    finally:
        # Cleanup temp files
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        if style and "audio_path" in dir():
            try:
                os.unlink(audio_path)
            except (OSError, UnboundLocalError):
                pass


# ---------------------------------------------------------------------------
# MIDI File Export
# ---------------------------------------------------------------------------
@app.get("/export/{generation_id}")
async def export_midi(generation_id: str) -> StreamingResponse:
    """Export a stored generation as a downloadable .mid file."""
    store: GenerationStore = app.state.store
    gen = store.get(generation_id)

    if gen is None:
        raise HTTPException(status_code=404, detail="Generation not found")

    # Build multi-track MIDI file
    bpm = gen["bpm"]
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)

    for track_name, instrument in gen["tracks"].items():
        # Clone instrument into the new MIDI file
        new_inst = pretty_midi.Instrument(
            program=instrument.program,
            is_drum=instrument.is_drum,
            name=instrument.name or track_name.capitalize(),
        )
        new_inst.notes = list(instrument.notes)
        midi.instruments.append(new_inst)

    # Write to bytes buffer
    tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        midi.write(tmp_path)
        with open(tmp_path, "rb") as f:
            midi_bytes = f.read()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    short_id = generation_id[:8]
    filename = f"miditude_{short_id}.mid"

    return StreamingResponse(
        io.BytesIO(midi_bytes),
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# List Generations
# ---------------------------------------------------------------------------
@app.get("/generations")
async def list_generations() -> Dict[str, Any]:
    """List all stored generation metadata."""
    store: GenerationStore = app.state.store
    return {"status": "ok", "generations": store.list_generations()}


# ---------------------------------------------------------------------------
# Preview Playback
# ---------------------------------------------------------------------------
@app.post("/preview/{generation_id}")
async def start_preview(generation_id: str) -> Dict[str, Any]:
    """Start real-time MIDI playback of a stored generation."""
    router: Optional[MidiRouter] = app.state.router
    store: GenerationStore = app.state.store

    if not router:
        raise HTTPException(status_code=503, detail="MIDI routing not available")

    gen = store.get(generation_id)
    if gen is None:
        raise HTTPException(status_code=404, detail="Generation not found")

    router.start_preview(gen["tracks"], gen["bpm"])

    return {
        "status": "ok",
        "message": "Playback started",
        "generation_id": generation_id,
    }


@app.post("/preview/stop")
async def stop_preview() -> Dict[str, Any]:
    """Stop any active MIDI preview playback."""
    router: Optional[MidiRouter] = app.state.router

    if router:
        router.stop_playback()

    return {"status": "ok", "message": "Playback stopped"}


# ---------------------------------------------------------------------------
# Per-Track Regeneration
# ---------------------------------------------------------------------------
@app.post("/regenerate-track")
async def regenerate_track(req: RegenerateTrackRequest) -> Dict[str, Any]:
    """Regenerate a single track while keeping the others."""
    generator: MusicGenerator = app.state.generator
    router: Optional[MidiRouter] = app.state.router
    store: GenerationStore = app.state.store

    gen = store.get(req.generation_id)
    if gen is None:
        raise HTTPException(status_code=404, detail="Generation not found")

    prompt = req.prompt or gen["prompt"]
    duration = req.duration or 8.0
    bpm = gen["bpm"]
    genre = gen.get("genre")

    try:
        logger.info(
            "Regenerating track '%s' for generation %s",
            req.track_name,
            req.generation_id,
        )
        new_instrument = await asyncio.to_thread(
            generator.generate_track, prompt, req.track_name, duration, bpm, genre
        )

        # Update stored generation
        store.update_track(req.generation_id, req.track_name, new_instrument)

        # Re-send to DAW
        if router:
            router.send_tracks({req.track_name: new_instrument}, bpm)

        return {
            "status": "ok",
            "message": f"Regenerated track '{req.track_name}'",
            "generation_id": req.generation_id,
            "track": req.track_name,
            "note_count": len(new_instrument.notes),
        }

    except (GenerationError, ValueError) as exc:
        logger.error("Track regeneration failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
@app.get("/presets")
async def list_presets() -> Dict[str, Any]:
    """List available genre presets."""
    presets = {}
    for key, preset in GENRE_PRESETS.items():
        presets[key] = {
            "description": preset["description"],
            "default_bpm": preset["default_bpm"],
            "bpm_range": preset["bpm_range"],
        }
    return {"status": "ok", "presets": presets}


# ---------------------------------------------------------------------------
# WebSocket — Generation with Progress
# ---------------------------------------------------------------------------
@app.websocket("/ws/generate")
async def ws_generate(websocket: WebSocket) -> None:
    """WebSocket endpoint for generation with real-time progress updates.

    Client sends a JSON generation request, server streams progress updates.
    """
    await websocket.accept()

    try:
        # Receive generation request
        data = await websocket.receive_json()
        prompt = data.get("prompt", "")
        bpm = data.get("bpm", 140)
        duration = data.get("duration", 8.0)
        genre = data.get("genre")

        if not prompt:
            await websocket.send_json(
                {"stage": "error", "message": "Prompt is required"}
            )
            return

        generator: MusicGenerator = app.state.generator
        router: Optional[MidiRouter] = app.state.router
        store: GenerationStore = app.state.store
        settings: Settings = app.state.settings

        if duration > settings.max_duration:
            await websocket.send_json(
                {"stage": "error", "message": f"Duration exceeds max ({settings.max_duration}s)"}
            )
            return

        # Queue-based progress reporting (thread-safe)
        progress_queue: queue.Queue = queue.Queue()

        def progress_cb(stage: str, progress: float, message: str) -> None:
            progress_queue.put(
                {"stage": stage, "progress": progress, "message": message}
            )

        # Run pipeline in background thread
        full_prompt = get_full_prompt(genre, prompt)

        async def run_pipeline() -> Dict[str, Any]:
            audio_path = await asyncio.to_thread(
                generator.generate_audio, full_prompt, duration, bpm, progress_cb
            )

            midi_data = await asyncio.to_thread(
                generator.audio_to_midi, audio_path, progress_cb
            )

            tracks = generator.separate_tracks(midi_data, bpm, genre, progress_cb)

            gen_id = store.save(tracks, bpm, prompt, genre)

            # Route to DAW
            progress_cb("routing_midi", 0.0, "Sending to DAW...")
            track_info: Dict[str, int] = {}
            if router:
                track_info = router.send_tracks(tracks, bpm)
            else:
                track_info = {name: len(inst.notes) for name, inst in tracks.items()}
            progress_cb("routing_midi", 1.0, "Sent to DAW")

            # Cleanup
            try:
                os.unlink(audio_path)
            except OSError:
                pass

            return {
                "generation_id": gen_id,
                "tracks": track_info,
            }

        pipeline_task = asyncio.create_task(run_pipeline())

        # Poll progress queue while pipeline runs
        while not pipeline_task.done():
            try:
                msg = progress_queue.get_nowait()
                await websocket.send_json(msg)
            except queue.Empty:
                await asyncio.sleep(0.1)

        # Drain remaining messages
        while not progress_queue.empty():
            msg = progress_queue.get_nowait()
            await websocket.send_json(msg)

        # Send final result
        try:
            result = pipeline_task.result()
            await websocket.send_json(
                {
                    "stage": "complete",
                    "progress": 1.0,
                    "generation_id": result["generation_id"],
                    "tracks": result["tracks"],
                }
            )
        except Exception as exc:
            await websocket.send_json(
                {"stage": "error", "message": str(exc)}
            )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as exc:
        logger.exception("WebSocket error")
        try:
            await websocket.send_json(
                {"stage": "error", "message": str(exc)}
            )
        except Exception:
            pass
