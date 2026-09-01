"""
Подготовка окружения:
Нужен Python 3.9+ и ffmpeg в системе

pip install faster-whisper tqdm

# ffmpeg (macOS)
brew install ffmpeg
"""

from pathlib import Path

from tqdm import tqdm

from settings import AUDIO_DIR, AUDIO_EXTS, asr_model


def transcribe_file(audio_path: Path, txt_path: Path) -> None:
    """
    Делает транскрибацию одного файла и сохраняет текст в txt_path.
    """
    print(f"\n[+] Транскрибация: {audio_path.name}")

    # language="ru" – насильно говорим, что язык русский
    # если в записях иногда другой язык, можно поставить language=None
    # segments, info = model.transcribe(
    #     str(audio_path),
    #     language="ru",
    #     beam_size=5,
    #     vad_filter=True,       # фильтр тишины/шумов
    #     vad_parameters=dict(min_silence_duration_ms=500),
    # )

    # Для скорости меняем:
    segments, info = asr_model.transcribe(
        str(audio_path),
        language="ru",
        beam_size=1,  # вместо 5 — почти greedy
        vad_filter=False,  # можно отключить VAD для ускорения
        word_timestamps=False  # если не нужны таймкоды по словам
    )

    # Можно собрать текст без таймкодов
    lines = []
    for segment in segments:
        # segment.text уже без таймкодов
        lines.append(segment.text.strip())

    full_text = "\n".join(lines).strip()

    # Сохраняем в UTF-8
    txt_path.write_text(full_text, encoding="utf-8")

    print(f"[+] Готово: {txt_path.name}")


def main():
    if not AUDIO_DIR.exists():
        raise FileNotFoundError(f"Папка {AUDIO_DIR} не найдена")

    # Собираем все аудио-файлы
    audio_files = [
        p for p in AUDIO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]

    if not audio_files:
        print("В папке нет аудиофайлов подходящих форматов.")
        return

    print(f"Найдено аудио файлов: {len(audio_files)}")

    for audio_path in tqdm(audio_files, desc="Обработка файлов"):
        txt_path = audio_path.with_suffix(".txt")

        # Если txt уже есть — пропускаем
        if txt_path.exists():
            # Можно раскомментировать для логов
            # print(f"[=] Пропуск, уже есть: {txt_path.name}")
            continue

        try:
            transcribe_file(audio_path, txt_path)
        except Exception as e:
            print(f"[!] Ошибка при обработке {audio_path.name}: {e}")


if __name__ == "__main__":
    import time
    t1 = time.time()
    main()
    t2 = time.time()
    print('time:', t2 - t1)
