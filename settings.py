import os
from pathlib import Path


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_DIARIZATION_ENABLED = os.getenv("OPENAI_DIARIZATION_ENABLED", "1") == "1"
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")

AUDIO_DIR = Path(os.getenv("AUDIO_DIR", "./audio_dir")).expanduser()
RECURSIVE = os.getenv("RECURSIVE", "1") == "1"

MODEL_NAME = "Systran/faster-whisper-medium"


def __getattr__(name):
    """Загружает Whisper только для скриптов, которым он действительно нужен."""
    if name == "asr_model":
        from faster_whisper import WhisperModel

        use_cuda = os.getenv("USE_CUDA", "0") == "1"
        model = WhisperModel(
            MODEL_NAME,
            device="cuda" if use_cuda else "cpu",
            compute_type="float16" if use_cuda else "int8",
        )
        globals()["asr_model"] = model
        return model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".ogg"}
TIMEOUT = int(os.getenv("DEEPGRAM_TIMEOUT", "600"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))
