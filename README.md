# Miditude Backend

AI-powered music generation server that creates multi-track MIDI and sends it to your DAW via virtual MIDI ports.

## Architecture

```
                        ┌─────────────────────────────────────────┐
                        │           Miditude Backend              │
                        │                                         │
  User/Frontend ───────►│  FastAPI Server (main.py)               │
  (REST + WebSocket)    │    │                                    │
                        │    ├─► MusicGenerator (generator.py)    │
                        │    │     ├─ MusicGen (audio generation) │
                        │    │     ├─ Basic Pitch (audio→MIDI)    │
                        │    │     └─ Track Separator (scoring)   │
                        │    │                                    │
                        │    ├─► GenerationStore (storage.py)     │
                        │    │     └─ In-memory cache (50 gens)   │
                        │    │                                    │
                        │    └─► MidiRouter (midi_router.py)      │
                        │          └─ Virtual MIDI ports ────────►│──► DAW
                        │                                         │
                        │  Config (config.py) + Presets (presets)  │
                        └─────────────────────────────────────────┘
```

## Prerequisites

- **Python 3.10+**
- **NVIDIA GPU** with 8GB+ VRAM (RTX 3070 or better recommended)
- **CUDA 12.x** installed
- **loopMIDI** (Windows only) — for virtual MIDI ports
- **Git** — required for audiocraft installation

## Setup

### 1. Clone and Install

```bash
cd miditude/backend
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env to customize settings
```

Key settings:
| Variable | Default | Description |
|----------|---------|-------------|
| `MIDITUDE_MUSICGEN_MODEL_SIZE` | `medium` | Model size: `small`/`medium`/`large` |
| `MIDITUDE_DEVICE` | auto | `cuda` or `cpu` |
| `MIDITUDE_MIDI_ENABLED` | `true` | Enable MIDI output |
| `MIDITUDE_MIDI_PORT_PREFIX` | `Miditude` | Prefix for MIDI port names |
| `MIDITUDE_MAX_DURATION` | `30.0` | Max generation duration (seconds) |
| `MIDITUDE_MAX_GENERATIONS` | `50` | Max cached generations |

### 3. Set Up loopMIDI (Windows)

1. Download [loopMIDI](https://www.tobias-erichsen.de/software/loopmidi.html)
2. Install and launch loopMIDI
3. Create 4 ports with these exact names:
   - `Miditude-Drums`
   - `Miditude-Bass`
   - `Miditude-Chords`
   - `Miditude-Melody`
4. Keep loopMIDI running while using Miditude

On macOS/Linux, virtual MIDI ports are created automatically.

### 4. Start the Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The first startup will download the MusicGen model (~1.5GB for medium).

## API Reference

### Health Check
```
GET /health
→ {"status": "ok", "gpu": "cuda", "midi_ports": [...], "generations_cached": 0}
```

### Generate from Text
```
POST /generate
{
  "prompt": "epic dubstep drop with heavy wobble bass",
  "bpm": 140,
  "duration": 8.0,
  "genre": "dubstep"   // optional
}
→ {"status": "ok", "message": "...", "tracks": {"drums": 12, "bass": 8, ...}, "generation_id": "uuid"}
```

### Generate from Audio
```
POST /generate-from-audio
Content-Type: multipart/form-data
- file: <audio file>
- bpm: 140
- style: "dubstep remix"  // optional
→ {"status": "ok", "tracks": {...}, "generation_id": "uuid"}
```

### Export MIDI File
```
GET /export/{generation_id}
→ MIDI file download (.mid)
```

### List Generations
```
GET /generations
→ {"status": "ok", "generations": [{...}, ...]}
```

### Preview Playback
```
POST /preview/{generation_id}
→ {"status": "ok", "message": "Playback started"}

POST /preview/stop
→ {"status": "ok", "message": "Playback stopped"}
```

### Regenerate Single Track
```
POST /regenerate-track
{
  "generation_id": "uuid",
  "track_name": "bass",      // drums, bass, chords, melody
  "prompt": "deeper wobble bass"
}
→ {"status": "ok", "track": "bass", "note_count": 15}
```

### List Presets
```
GET /presets
→ {"status": "ok", "presets": {"dubstep": {...}, "house": {...}, ...}}
```

### WebSocket — Generation with Progress
```
WS /ws/generate

// Send:
{"prompt": "...", "bpm": 140, "duration": 8.0, "genre": "dubstep"}

// Receive progress updates:
{"stage": "generating_audio", "progress": 0.0, "message": "Starting audio generation..."}
{"stage": "generating_audio", "progress": 1.0, "message": "Audio generation complete"}
{"stage": "converting_midi", "progress": 0.0, "message": "Converting audio to MIDI..."}
{"stage": "converting_midi", "progress": 1.0, "message": "Detected 47 notes"}
{"stage": "separating_tracks", "progress": 0.0, "message": "Separating into tracks..."}
{"stage": "separating_tracks", "progress": 1.0, "message": "Track separation complete"}
{"stage": "routing_midi", "progress": 0.0, "message": "Sending to DAW..."}
{"stage": "routing_midi", "progress": 1.0, "message": "Sent to DAW"}
{"stage": "complete", "progress": 1.0, "generation_id": "uuid", "tracks": {...}}

// On error:
{"stage": "error", "message": "..."}
```

## DAW Configuration

### Ableton Live
1. Open Preferences → Link/Tempo/MIDI
2. Under MIDI Ports, enable **Track** and **Remote** for each Miditude port
3. Create 4 MIDI tracks, assign each to a Miditude input port
4. Add instruments to each track (drum rack, bass synth, pad, lead)

### FL Studio
1. Open Options → MIDI Settings
2. Under Input, enable each Miditude port
3. In the Channel Rack, assign MIDI inputs to each generator
4. Or use MIDI Out plugins routed to each port

### Logic Pro (macOS)
1. Virtual MIDI ports appear automatically via IAC Driver
2. Open Preferences → MIDI → Inputs
3. Enable each Miditude port
4. Create Software Instrument tracks for each port

## Docker

```bash
# Build and run (requires nvidia-container-toolkit)
docker compose up --build

# MIDI routing is disabled in Docker by default.
# Use the API to generate and export MIDI files.
```

## Development

### Running Tests
```bash
pytest tests/ -v
```

### Project Structure
```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py          — FastAPI server, all endpoints
│   ├── generator.py     — MusicGen + Basic Pitch + track separation
│   ├── midi_router.py   — Virtual MIDI port management
│   ├── presets.py       — Genre presets and separation hints
│   ├── config.py        — Pydantic Settings configuration
│   └── storage.py       — In-memory generation cache
├── tests/
│   ├── conftest.py      — Shared fixtures
│   ├── test_main.py     — API endpoint tests
│   ├── test_generator.py — Track separation tests
│   ├── test_midi_router.py — MIDI routing tests
│   ├── test_presets.py  — Preset tests
│   └── test_storage.py  — Storage tests
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Troubleshooting

### MIDI ports not showing in DAW
- **Windows**: Ensure loopMIDI is running with the correct port names
- **macOS/Linux**: Check that python-rtmidi is installed correctly
- Run `/health` to check which ports are active

### Out of GPU memory
- Try `MIDITUDE_MUSICGEN_MODEL_SIZE=small` (300M params, ~2GB VRAM)
- Reduce `duration` in requests
- Close other GPU-intensive applications

### audiocraft installation fails
- Ensure `git` is installed (audiocraft installs from GitHub)
- On Windows, you may need Visual Studio Build Tools for C++ compilation
- Try: `pip install audiocraft --no-build-isolation`

### Basic Pitch errors
- Ensure `basic-pitch==0.6.1` is installed
- The `predict()` function expects a file path, not a URL or bytes

### Generation produces silence or noise
- MusicGen works best with descriptive prompts
- Include genre, instruments, mood, and BPM in your prompt
- Try different `top_k` values (configured in generator.py)

### WebSocket connection drops
- Ensure your client handles reconnection
- Long generations (30s+) may timeout — check proxy/reverse-proxy timeouts
