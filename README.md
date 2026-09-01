# Audio Transcription

Набор Python-скриптов для пакетной транскрибации аудиофайлов. Основной сценарий использует Deepgram Nova-3, разделяет речь по спикерам и сохраняет рядом с каждым аудиофайлом два результата:

- `<имя>.txt` — сплошной транскрипт;
- `<имя>_diarization.txt` — реплики по спикерам с таймкодами.

Поддерживаются `.mp3`, `.m4a`, `.wav` и `.ogg`. Уже обработанные файлы пропускаются.

## Установка

Нужны Python и `ffmpeg`/`ffprobe`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

На macOS `ffmpeg` можно установить командой:

```bash
brew install ffmpeg
```

## Запуск через Deepgram

Перед запуском задайте ключ и папку с аудио через переменные окружения:

```bash
export DEEPGRAM_API_KEY="ваш_ключ"
export AUDIO_DIR="/путь/к/папке/с/аудио"
export RECURSIVE=1
python transcribe_folder_deepgram.py
```

`RECURSIVE=1` включает поиск во вложенных папках, `RECURSIVE=0` обрабатывает только указанную папку. Исходники перед загрузкой пережимаются в mono/16 kHz Opus, чтобы уменьшить размер и риск тайм-аута.

Быстрая локальная проверка без обращения к API:

```bash
python transcribe_folder_deepgram.py --selfcheck
```

## Другие варианты

В папке `old/` сохранены прежние реализации:

- `transcribe_folder.py` — локальный Faster Whisper;
- `transcribe_folder_openai.py` — OpenAI Whisper API;
- `transcribe_folder_diarization.py` — Faster Whisper и pyannote.audio.

Для них используются переменные `OPENAI_API_KEY`, `HUGGINGFACE_API_KEY`, `OPENAI_DIARIZATION_ENABLED` и `USE_CUDA` из `settings.py`.

Не записывайте API-ключи в исходники и не коммитьте их в Git.
