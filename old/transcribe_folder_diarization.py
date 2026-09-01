"""
Перед использованием необходимо в обязательном порядке получить права на использование репозитория

1. Открыть страницу модели в браузере:
    https://huggingface.co/pyannote/speaker-diarization
    https://huggingface.co/pyannote/speaker-diarization-3.1
    https://huggingface.co/pyannote/segmentation-3.0
    https://huggingface.co/pyannote/speaker-diarization-community-1
2. Нажать кнопку типа "Access repository" / "Agree to terms" (или аналогичную) и принять условия.
    Там же могут попросить указать, как ты собираешься использовать модель — заполни форму.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile

from pyannote.audio import Pipeline
from pydub import AudioSegment
from tqdm import tqdm
import numpy as np
import torch
import warnings

from settings import AUDIO_DIR, AUDIO_EXTS, HUGGINGFACE_API_KEY, asr_model


# diarization_pipeline = Pipeline.from_pretrained(
#     checkpoint="pyannote/speaker-diarization",
#     token=HUGGINGFACE_API_KEY,
# )

diarization_pipeline = Pipeline.from_pretrained(
    checkpoint="pyannote/speaker-diarization-3.1",  # ВАЖНО: не просто speaker-diarization
    token=HUGGINGFACE_API_KEY,
)

# Заглушаем конкретное предупреждение про torchcodec
# warnings.filterwarnings(
#     "ignore",
#     message="torchcodec is not installed correctly so built-in audio decoding will fail.*",
#     category=UserWarning,
#     module="pyannote.audio.core.io",
# )
#
# warnings.filterwarnings(
#     "ignore",
#     message="std\\(\\): degrees of freedom is <= 0.*",
#     category=UserWarning,
# )


def run_diarization(audio_path: Path):
    # Читаем аудио через pydub (использует ffmpeg из системы)
    audio = AudioSegment.from_file(str(audio_path))

    # Делаем моно, чтобы не мучиться с каналами
    audio = audio.set_channels(1)

    sample_rate = audio.frame_rate

    # Получаем "сырые" сэмплы
    samples = np.array(audio.get_array_of_samples()).astype("float32")

    # Нормализуем в [-1, 1] (предполагаем 16-bit PCM, что нормально для mp3/wav после декодирования)
    samples /= 32768.0

    # Превращаем в тензор формы (1, T)
    waveform = torch.from_numpy(samples).unsqueeze(0)

    # Кормим pyannote уже готовый тензор
    diarization = diarization_pipeline({
        "waveform": waveform,
        "sample_rate": sample_rate,
    })

    return diarization


def diarize_and_transcribe(audio_path: Path, txt_path: Path) -> None:
    print(f"\n[+] Обработка (диаризация + ASR): {audio_path.name}")

    # 1) Диаризация
    diarization_output = run_diarization(audio_path)
    annotation = diarization_output.speaker_diarization

    # 2) Загружаем аудио целиком (для нарезки по временам)
    audio = AudioSegment.from_file(str(audio_path))

    # Мапа label ("SPEAKER_00") -> номер спикера (1, 2, 3…)
    speaker_ids: dict[str, int] = {}

    def get_speaker_num(label: str) -> int:
        if label not in speaker_ids:
            speaker_ids[label] = len(speaker_ids) + 1
        return speaker_ids[label]

    # Здесь будем копить реплики в порядке времени:
    # (start_sec, speaker_num, text)
    utterances: list[tuple[float, int, str]] = []

    # 3) Идём по сегментам аннотации
    for turn, _, speaker_label in annotation.itertracks(yield_label=True):
        start_sec = turn.start
        end_sec = turn.end

        speaker_num = get_speaker_num(speaker_label)

        # Вырезаем сегмент по времени
        start_ms = int(start_sec * 1000)
        end_ms = int(end_sec * 1000)
        chunk = audio[start_ms:end_ms]

        # Сохраняем во временный файл для ASR
        with NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
            chunk.export(tmp_wav.name, format="wav")

            segments, info = asr_model.transcribe(
                tmp_wav.name,
                language="ru",
                beam_size=1,
                vad_filter=False,
                word_timestamps=False,
            )

            text_parts = [seg.text.strip() for seg in segments]
            text = " ".join(text_parts).strip()

            if not text:
                continue

            # Добавляем реплику в общий список
            utterances.append((start_sec, speaker_num, text))

    # 4) Сортируем реплики по времени начала (на всякий случай)
    utterances.sort(key=lambda x: x[0])

    # 5) Собираем финальный текст как диалог
    lines: list[str] = []
    last_speaker: int | None = None

    for start_sec, speaker_num, text in utterances:
        # Если спикер поменялся — вставляем заголовок
        if speaker_num != last_speaker:
            if last_speaker is not None:
                lines.append("")  # пустая строка между блоками
            lines.append(f"Speaker {speaker_num}")
            last_speaker = speaker_num

        # Добавляем текст этой реплики
        lines.append(text)

    final_text = "\n".join(lines).strip()
    txt_path.write_text(final_text, encoding="utf-8")

    print(f"[+] Готово: {txt_path.name}")


def main():
    import time

    t1 = time.time()
    if not AUDIO_DIR.exists():
        raise FileNotFoundError(f"Папка {AUDIO_DIR} не найдена")

    audio_files = [
        p for p in AUDIO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]

    if not audio_files:
        print("Аудиофайлы не найдены.")
        return

    print(f"Найдено аудиофайлов: {len(audio_files)}")

    for audio_path in tqdm(audio_files, desc="Обработка файлов"):
        txt_path = audio_path.with_suffix(".txt")

        if txt_path.exists():
            continue

        try:
            diarize_and_transcribe(audio_path, txt_path)
        except Exception as e:
            print(f"[!] Ошибка при обработке {audio_path.name}: {e}")
    t2 = time.time()
    print('time:', t2 - t1)


if __name__ == "__main__":
    main()
