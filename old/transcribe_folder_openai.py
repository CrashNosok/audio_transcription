from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
from pydub import AudioSegment

from settings import (
    OPENAI_API_KEY,
    AUDIO_DIR,
    AUDIO_EXTS,
    OPENAI_DIARIZATION_ENABLED,
)


client = OpenAI(api_key=OPENAI_API_KEY)

PRICE_PER_MIN = 0.006   # Whisper API price


def get_audio_minutes(audio_path: Path) -> float:
    """Возвращает длительность аудио в минутах."""
    audio = AudioSegment.from_file(str(audio_path))
    return (len(audio) / 1000.0) / 60.0


def text_diarization(full_transcript: str) -> str:
    """Размечает спикеров в тексте с помощью GPT и возвращает диалог."""
    system_prompt = "Ты аккуратно размечаешь спикеров в тексте диалога."

    user_prompt = """
    У меня есть транскрипт разговора без разделения на спикеров.

    Раздели его на реплики участников и оформи в формате:

    Speaker 1
    фраза...

    Speaker 2
    фраза...

    Speaker 1
    следующая фраза...

    Важно:
    - сохраняй порядок реплик;
    - не придумывай текст, только переразбей;
    - если не уверен, всё равно последовательно чередуй спикеров так, чтобы диалог читался;
    - не добавляй комментариев от себя.
    """

    full_prompt = (
        system_prompt
        + "\n\n"
        + user_prompt.strip()
        + "\n\nТекст:\n"
        + full_transcript
    )

    completion = client.responses.create(
        model="gpt-4.1-mini",
        input=full_prompt,
    )

    return completion.output[0].content[0].text


def transcribe_openai(audio_path: Path, txt_path: Path) -> float:
    """Транскрибирует файл, сохраняет name.txt и при необходимости name_diarization.txt.
       Возвращает стоимость."""
    print(f"[+] Транскрибация через Whisper API: {audio_path.name}")

    minutes = get_audio_minutes(audio_path)
    cost = minutes * PRICE_PER_MIN

    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text",
        )

    # Сохраняем чистую транскрипцию
    txt_path.write_text(transcript, encoding="utf-8")
    print(f"[+] Готово: {txt_path.name}")

    # Если включена диаризация — делаем её
    if OPENAI_DIARIZATION_ENABLED:
        diarized_text = text_diarization(transcript)
        diarization_path = txt_path.with_name(txt_path.stem + "_diarization.txt")
        diarization_path.write_text(diarized_text, encoding="utf-8")

        print(f"[+] Готово: {diarization_path.name} (диаризация)")

    print(f"    Длительность: {minutes:.2f} мин")
    print(f"    Стоимость:   ${cost:.4f} USD\n")

    return cost


def main():
    audio_files = [
        p for p in AUDIO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]

    print(f"Найдено аудиофайлов: {len(audio_files)}")
    print(f"Диаризация включена: {OPENAI_DIARIZATION_ENABLED}\n")

    total_cost = 0.0

    for audio_path in tqdm(audio_files, desc="Обработка файлов"):
        txt_path = audio_path.with_suffix(".txt")

        if txt_path.exists():
            continue

        try:
            cost = transcribe_openai(audio_path, txt_path)
            total_cost += cost
        except Exception as e:
            print(f"[Ошибка] {audio_path.name}: {e}")

    print("\n====== ИТОГ ======")
    print(f"Всего потрачено: ${total_cost:.4f} USD")


if __name__ == "__main__":
    import time
    t1 = time.time()
    main()
    t2 = time.time()
    print("time:", t2 - t1)
