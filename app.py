#!/usr/bin/env python3
"""
app.py — Audio File → Whisper → LLM → TTS → Speakers

Simple single-shot pipeline:
  1. Reads input_audio.mp3
  2. Transcribes with Groq Whisper
  3. Generates reply with Groq LLM
  4. Speaks reply via Cartesia TTS + pygame

Usage:  venv/Scripts/python app.py
"""
import os
import io
import sys
import time

from dotenv import load_dotenv
from groq import Groq
from cartesia import Cartesia

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
import pygame

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

GROQ_KEY = os.getenv("GROQ_API_KEY")
CARTESIA_KEY = os.getenv("CARTESIA_API_KEY")

if not GROQ_KEY or not CARTESIA_KEY:
    print("ERROR: Missing API keys in .env")
    sys.exit(1)

groq = Groq(api_key=GROQ_KEY)
cartesia = Cartesia(api_key=CARTESIA_KEY)

AUDIO_FILE = "input_audio.mp3"
STT_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "llama-3.1-8b-instant"
VOICE_ID = "6ccbfb76-1fc6-48f7-b71d-91ac6298247b"
TTS_FORMAT = {"container": "mp3", "sample_rate": 24000, "bit_rate": 64000}

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def transcribe(filepath: str) -> str:
    """Transcribe audio file via Groq Whisper."""
    with open(filepath, "rb") as f:
        audio_data = f.read()
    audio_file = io.BytesIO(audio_data)
    audio_file.name = os.path.basename(filepath)

    resp = groq.audio.transcriptions.create(
        file=audio_file,
        model=STT_MODEL,
        response_format="text",
        temperature=0.0,
    )
    text = resp.strip() if isinstance(resp, str) else resp.text.strip()
    print(f">>> You: {text}")
    return text


def ask_llm(text: str) -> str:
    """Get LLM response from Groq."""
    resp = groq.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a brief, helpful voice assistant. Answer in 1-2 sentences."},
            {"role": "user", "content": text},
        ],
        temperature=0.7,
        max_tokens=200,
    )
    reply = resp.choices[0].message.content.strip()
    print(f">>> AI: {reply}")
    return reply


def speak(text: str) -> None:
    """Convert text to speech via Cartesia and play through speakers."""
    response = cartesia.tts.generate(
        model_id="sonic-2",
        transcript=text,
        voice={"mode": "id", "id": VOICE_ID},
        output_format=TTS_FORMAT,
    )
    audio_bytes = response.read()
    print(f">>> Playing ({len(audio_bytes) // 1024} KB)")

    audio_stream = io.BytesIO(audio_bytes)
    pygame.mixer.music.load(audio_stream)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)


def main():
    print("=" * 50)
    print("  Audio File Pipeline")
    print(f"  File: {AUDIO_FILE}")
    print("=" * 50)

    if not os.path.isfile(AUDIO_FILE):
        print(f"ERROR: '{AUDIO_FILE}' not found.")
        sys.exit(1)

    pygame.mixer.init()

    try:
        print("\n1. Transcribing...", flush=True)
        t0 = time.perf_counter()
        text = transcribe(AUDIO_FILE)
        print(f"   [STT: {time.perf_counter() - t0:.2f}s]")
        if not text or len(text) <= 1:
            print("No speech detected.")
            return

        print("\n2. Generating response...", flush=True)
        t0 = time.perf_counter()
        reply = ask_llm(text)
        print(f"   [LLM: {time.perf_counter() - t0:.2f}s]")
        if not reply:
            print("No response generated.")
            return

        print("\n3. Speaking...", flush=True)
        t0 = time.perf_counter()
        speak(reply)
        print(f"   [TTS: {time.perf_counter() - t0:.2f}s]")
        print()

        print("\n" + "=" * 50)
        print("  Done!")

    except KeyboardInterrupt:
        print("\nCancelled.")
    except Exception as e:
        print(f"\nERROR: {e}")
    finally:
        if pygame.mixer.get_init():
            pygame.mixer.quit()


if __name__ == "__main__":
    main()
