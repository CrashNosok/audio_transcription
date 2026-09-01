"""Транскрибация + диаризация папки с аудио через Deepgram.

Почему файл выглядел как «зависает бесконечно»:
  1. `import settings` поднимал WhisperModel — ходил в huggingface.co и грузил
     ~1.5 ГБ модели молча, хотя здесь whisper не нужен (починено в settings.py).
  2. Исходник заливал оригинальный файл целиком (25–66 МБ). На медленном аплоаде
     это 4–15 минут без единой строчки вывода, а Deepgram обрывает такую заливку
     своим серверным дедлайном: 408 SLOW_UPLOAD. Дальше цикл молча брался за
     следующий файл — снаружи неотличимо от вечного зависания.
Лечится пережатием в mono/16k/opus перед отправкой (~3x меньше байт) и логами
на каждом шаге.
"""

import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from deepgram import DeepgramClient

from settings import DEEPGRAM_API_KEY, AUDIO_DIR, AUDIO_EXTS, TIMEOUT, RECURSIVE


# ================== НАСТРОЙКИ ==================

DG_MODEL = "nova-3"
DG_LANGUAGE = "ru"
USE_DIARIZATION = True

# Тариф Deepgram:
PRICE_PER_MIN = 0.0043   # $ per minute

# Пережимать перед отправкой в mono / 16 кГц / opus.
# ponytail: не украшательство, а обязательное условие — у Deepgram есть серверный
# дедлайн на заливку (408 SLOW_UPLOAD), и оригинальные m4a в него не влезали.
# Если аплоад быстрый и хочется отправлять оригинал — поставь False.
COMPRESS_BEFORE_UPLOAD = True
UPLOAD_BITRATE = "24k"       # речь при 24k mono/16k разбирается без потерь качества
UPLOAD_SAMPLE_RATE = "16000"

# Как часто печатать «ещё жду» во время блокирующих шагов, сек.
HEARTBEAT_SEC = 15


# ================== ЛОГИ ==================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("deepgram")


@contextmanager
def heartbeat(label: str):
    """Печатает «ещё жду» пока идёт блокирующий шаг.

    Без этого молчание на 4 минуты неотличимо от зависшего процесса — ровно то,
    из-за чего скрипт и выглядел мёртвым.
    """
    stop = threading.Event()
    started = time.monotonic()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_SEC):
            log.info("      ... %s, прошло %.0f с", label, time.monotonic() - started)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


# ================== ИНИЦИАЛИЗАЦИЯ ==================

if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY не найден в переменных окружения.")

client = DeepgramClient(api_key=DEEPGRAM_API_KEY, timeout=TIMEOUT)


# ================== ВСПОМОГАТЕЛЬНОЕ ==================

def _require_ffmpeg() -> None:
    """Проверка на границе: без ffmpeg/ffprobe работать нечем."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} не найден в PATH. Поставь: brew install ffmpeg")


def get_audio_minutes(audio_path: Path) -> float:
    """Длительность аудио в минутах.

    ponytail: ffprobe вместо pydub — pydub декодировал весь файл в RAM
    (50 мин стерео ≈ 500 МБ) только чтобы узнать длительность.
    """
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", str(audio_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe не смог прочитать {audio_path.name}: {proc.stderr.strip()}")
    return float(json.loads(proc.stdout)["format"]["duration"]) / 60


def compress_for_upload(audio_path: Path, dst: Path) -> Path:
    """Пережимает в mono/16k/opus, чтобы заливка укладывалась в дедлайн Deepgram."""
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(audio_path),
            "-ac", "1",
            "-ar", UPLOAD_SAMPLE_RATE,
            "-c:a", "libopus",
            "-b:a", UPLOAD_BITRATE,
            str(dst),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg не смог пережать {audio_path.name}: {proc.stderr.strip()}")
    return dst


def fmt_ts(seconds: float) -> str:
    """Форматирует секунды в [MM:SS] (или [HH:MM:SS] если нужно)."""
    seconds = max(0.0, float(seconds or 0.0))
    total = int(seconds + 0.5)  # округление до ближайшей секунды
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"[{h:02d}:{m:02d}:{s:02d}]" if h > 0 else f"[{m:02d}:{s:02d}]"


def build_grouped_diarization(response) -> str:
    """Группирует подряд идущие реплики одного спикера и добавляет таймкоды."""
    utterances = getattr(response.results, "utterances", None)
    if not utterances:
        return "Utterances не вернулись от Deepgram."

    blocks = []
    current_speaker = None
    current_lines: list[str] = []

    for utt in utterances:
        # speaker может быть int/float/None
        spk = getattr(utt, "speaker", None)
        speaker_label = f"Speaker {spk}" if spk is not None else "Speaker ?"

        text = (getattr(utt, "transcript", "") or "").strip()
        if not text:
            continue

        ts = fmt_ts(getattr(utt, "start", 0.0))
        line = f"{ts} {text}"

        if speaker_label != current_speaker:
            if current_speaker is not None:
                blocks.append((current_speaker, current_lines))
            current_speaker = speaker_label
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_speaker and current_lines:
        blocks.append((current_speaker, current_lines))

    out_lines = []
    for speaker_label, lines in blocks:
        out_lines.append(speaker_label)
        out_lines.extend(lines)
        out_lines.append("")

    return "\n".join(out_lines).strip()


def out_paths(audio_path: Path) -> tuple[Path, Path]:
    """Пути результатов. ponytail: имя без суффикса + расширение вручную —
    with_suffix() съедает всё после последней точки ('Созвон 12.05.m4a')."""
    stem = audio_path.name[: -len(audio_path.suffix)] if audio_path.suffix else audio_path.name
    return (
        audio_path.with_name(stem + ".txt"),
        audio_path.with_name(stem + "_diarization.txt"),
    )


# ================== ГЛАВНАЯ ОБРАБОТКА ==================

def transcribe_and_diarize(audio_path: Path) -> float:
    """Транскрибирует, создаёт диаризацию и возвращает стоимость."""
    src_mb = audio_path.stat().st_size / 1024 / 1024

    log.info("  [1/5] длительность через ffprobe...")
    minutes = get_audio_minutes(audio_path)
    cost = minutes * PRICE_PER_MIN
    log.info("  [1/5] %.1f мин, исходник %.1f МБ, ориентир по цене $%.4f", minutes, src_mb, cost)

    with tempfile.TemporaryDirectory() as tmpdir:
        if COMPRESS_BEFORE_UPLOAD:
            log.info("  [2/5] пережимаю в mono/%s Гц/opus %s...", UPLOAD_SAMPLE_RATE, UPLOAD_BITRATE)
            t0 = time.monotonic()
            with heartbeat("пережимаю"):
                upload_path = compress_for_upload(audio_path, Path(tmpdir) / "upload.ogg")
            up_mb = upload_path.stat().st_size / 1024 / 1024
            log.info(
                "  [2/5] готово за %.0f с: %.1f МБ (в %.1f раза меньше исходника)",
                time.monotonic() - t0, up_mb, src_mb / up_mb if up_mb else 1.0,
            )
        else:
            log.info("  [2/5] пережатие выключено, отправляю оригинал")
            upload_path = audio_path
            up_mb = src_mb

        log.info("  [3/5] читаю %.1f МБ в память...", up_mb)
        audio_bytes = upload_path.read_bytes()

        log.info(
            "  [4/5] POST в Deepgram (model=%s, diarize=%s, timeout=%s с). "
            "Это самый долгий шаг — сначала уходит аплоад, потом считает модель.",
            DG_MODEL, USE_DIARIZATION, TIMEOUT,
        )
        t0 = time.monotonic()
        with heartbeat("жду Deepgram (аплоад + распознавание)"):
            response = client.listen.v1.media.transcribe_file(
                request=audio_bytes,
                model=DG_MODEL,
                diarize=USE_DIARIZATION,
                utterances=True,
                smart_format=True,
                language=DG_LANGUAGE,
            )
        log.info("  [4/5] ответ получен за %.0f с", time.monotonic() - t0)

    transcript = response.results.channels[0].alternatives[0].transcript
    diar_text = build_grouped_diarization(response)
    n_utt = len(getattr(response.results, "utterances", None) or [])
    log.info("  [5/5] распознано %d символов, реплик (utterances): %d", len(transcript), n_utt)

    plain_txt_path, diar_txt_path = out_paths(audio_path)
    plain_txt_path.write_text(transcript, encoding="utf-8")
    diar_txt_path.write_text(diar_text, encoding="utf-8")
    log.info("  [5/5] записано: %s + %s", plain_txt_path.name, diar_txt_path.name)

    return cost


# ================== MAIN ==================

def collect_audio_files(audio_root: Path, recursive: bool) -> list[Path]:
    """Собирает аудиофайлы из директории (рекурсивно или нет)."""
    if recursive:
        return sorted(
            p for p in audio_root.rglob("*")
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
    return sorted(
        p for p in audio_root.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


def main() -> None:
    _require_ffmpeg()

    audio_root = Path(AUDIO_DIR)
    log.info("Папка: %s", audio_root)
    if not audio_root.exists():
        raise FileNotFoundError(f"Папка {audio_root} не найдена")

    mode = "рекурсивно" if RECURSIVE else "только корень"
    audio_files = collect_audio_files(audio_root, recursive=RECURSIVE)
    log.info("Найдено аудиофайлов: %d (%s)", len(audio_files), mode)
    if not audio_files:
        log.info("Аудиофайлы не найдены — выхожу.")
        return

    todo = [p for p in audio_files if not all(o.exists() for o in out_paths(p))]
    log.info("Уже обработано, пропускаю: %d", len(audio_files) - len(todo))
    log.info("К обработке: %d", len(todo))
    for i, p in enumerate(todo, 1):
        log.info("   %d. %s (%.1f МБ)", i, p.name, p.stat().st_size / 1024 / 1024)
    if not todo:
        return

    total_cost = 0.0
    failed: list[str] = []

    for i, audio_path in enumerate(todo, 1):
        log.info("")
        log.info("=== [%d/%d] %s ===", i, len(todo), audio_path.name)
        file_started = time.monotonic()
        try:
            total_cost += transcribe_and_diarize(audio_path)
            log.info("=== [%d/%d] готов за %.0f с ===", i, len(todo), time.monotonic() - file_started)
        except Exception as e:
            failed.append(audio_path.name)
            # log.exception, а не print(e): без трейсбека причина падения теряется
            log.exception("=== [%d/%d] ОШИБКА через %.0f с: %s", i, len(todo), time.monotonic() - file_started, e)
            if "SLOW_UPLOAD" in str(e):
                log.error(
                    "    Deepgram оборвал заливку по своему дедлайну — аплоад слишком медленный. "
                    "Понизь UPLOAD_BITRATE (например до '16k') и запусти снова."
                )

    log.info("")
    log.info("========== ИТОГ ==========")
    log.info("Успешно: %d, с ошибкой: %d", len(todo) - len(failed), len(failed))
    for name in failed:
        log.info("   не удалось: %s", name)
    log.info("Всего потрачено: $%.4f USD", total_cost)


def selfcheck() -> None:
    """Проверка чистой логики без сети: python transcribe_folder_deepgram.py --selfcheck"""
    from types import SimpleNamespace

    assert fmt_ts(0) == "[00:00]"
    assert fmt_ts(65.4) == "[01:05]"
    assert fmt_ts(3661) == "[01:01:01]"

    # точка в имени файла не должна съедать часть имени
    assert out_paths(Path("/a/Созвон 12.05.m4a"))[0].name == "Созвон 12.05.txt"
    assert out_paths(Path("/a/Созвон 12.05.m4a"))[1].name == "Созвон 12.05_diarization.txt"

    resp = SimpleNamespace(results=SimpleNamespace(utterances=[
        SimpleNamespace(speaker=0, transcript="привет", start=0.0),
        SimpleNamespace(speaker=0, transcript="как дела", start=2.0),
        SimpleNamespace(speaker=1, transcript="норм", start=5.0),
    ]))
    assert build_grouped_diarization(resp) == (
        "Speaker 0\n[00:00] привет\n[00:02] как дела\n\nSpeaker 1\n[00:05] норм"
    )
    assert build_grouped_diarization(SimpleNamespace(results=SimpleNamespace(utterances=[]))).startswith("Utterances")
    print("selfcheck OK")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        selfcheck()
    else:
        started = time.monotonic()
        main()
        log.info("Общее время: %.0f с", time.monotonic() - started)
