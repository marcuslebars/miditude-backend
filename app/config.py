"""Miditude Configuration — Pydantic Settings with .env support."""

import logging
import shutil
import sys
from typing import Optional

from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    # Model
    musicgen_model_size: str = "medium"  # small, medium, large
    device: Optional[str] = None  # auto-detect if None

    # MIDI
    midi_enabled: bool = True
    midi_port_prefix: str = "Miditude"
    midi_send_delay: float = 0.001  # seconds between MIDI messages

    # Storage
    max_generations: int = 50

    # Generation defaults
    default_bpm: int = 140
    default_duration: float = 8.0
    max_duration: float = 30.0

    model_config = {"env_prefix": "MIDITUDE_", "env_file": ".env"}


def get_settings() -> Settings:
    """Create and return application settings."""
    return Settings()


def startup_check(settings: Settings) -> None:
    """Validate environment on startup. Logs warnings for issues."""
    import torch

    # Auto-detect device
    if settings.device is None:
        settings.device = "cuda" if torch.cuda.is_available() else "cpu"

    # CUDA check
    if settings.device == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            settings.device = "cpu"
        else:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / 1e9
            logger.info("GPU: %s, VRAM: %.1fGB", gpu_name, vram)
            if vram < 8:
                logger.warning(
                    "Low VRAM (%.1fGB). Consider MIDITUDE_MUSICGEN_MODEL_SIZE=small",
                    vram,
                )
    else:
        logger.info("Running on CPU (no CUDA available)")

    # Model size validation
    valid_sizes = ("small", "medium", "large")
    if settings.musicgen_model_size not in valid_sizes:
        logger.warning(
            "Invalid model size '%s', defaulting to 'medium'",
            settings.musicgen_model_size,
        )
        settings.musicgen_model_size = "medium"

    # Disk space check
    disk = shutil.disk_usage(".")
    free_gb = disk.free / 1e9
    if free_gb < 5:
        logger.warning("Low disk space: %.1fGB free", free_gb)

    # Platform info
    logger.info("Platform: %s", sys.platform)
    if sys.platform == "win32" and settings.midi_enabled:
        logger.info(
            "Windows detected. Ensure loopMIDI is running with ports: "
            "%s-Drums, %s-Bass, %s-Chords, %s-Melody",
            settings.midi_port_prefix,
            settings.midi_port_prefix,
            settings.midi_port_prefix,
            settings.midi_port_prefix,
        )
