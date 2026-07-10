#!/usr/bin/env python3
"""
Simple Voice Assistant
Mic -> Whisper (Groq) -> LLM (Groq) -> TTS (Cartesia) -> Speakers

Usage: venv/Scripts/python mic_to_llm.py
"""
import os
import sys
import io
import wave
import time
from collections import deque

import pyaudio
import numpy as np
from groq import Groq
from cartesia import Cartesia
from dotenv import load_dotenv

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
import pygame

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CARTESIA_API_KEY = os.getenv("CARTESIA_API_KEY")

if not GROQ_API_KEY:
    sys.exit("GROQ_API_KEY not set in .env")
if not CARTESIA_API_KEY:
    sys.exit("CARTESIA_API_KEY not set in .env")

groq = Groq(api_key=GROQ_API_KEY)
cartesia = Cartesia(api_key=CARTESIA_API_KEY)

STT_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "llama-3.1-8b-instant"
VOICE_ID = "6ccbfb76-1fc6-48f7-b71d-91ac6298247b"
TTS_FORMAT = {"container": "mp3", "sample_rate": 24000, "bit_rate": 64000}

# Audio settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
SILENCE_THRESHOLD = 500          # RMS below this = silence
SILENCE_TIMEOUT = 1.0            # seconds of silence to stop recording
MAX_RECORD_SECONDS = 15
CONTEXT_SIZE = 3

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rms(data):
    """Compute RMS of int16 audio."""
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(audio ** 2)))


def normalize_audio(raw_bytes):
    """
    Normalize PCM int16 audio to prevent clipping distortion.

    When speaking loudly, the raw signal can exceed the int16 range,
    causing clipping (flat-topped waveforms) that garbles transcription.
    This scales audio down when clipping is detected, boosting quietly
    when the signal is weak. Normal-level audio is left untouched.
    """
    audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    max_peak = np.max(np.abs(audio))

    if max_peak == 0:
        return raw_bytes

    max_int16 = 32767
    adjusted = False

    # Detect clipping -- samples pegged at the int16 limit
    clipped_count = int(np.sum(np.abs(audio) >= max_int16))
    if clipped_count > 10:
        print(f"  [!] Audio clipping detected ({clipped_count} distorted samples). Try speaking a bit softer.",
              flush=True)

    if max_peak >= 30000:
        # Near-clipping or clipping: scale down to leave headroom
        gain = 0.8 * max_int16 / max_peak
        audio = audio * gain
        adjusted = True
        print(f"  [adj] Level reduced to {gain:.0%} of original (preventing distortion).", flush=True)
    elif max_peak < 5000:
        # Very quiet: boost up to a usable level
        target_peak = 0.5 * max_int16  # ~16383
        gain = min(target_peak / max_peak, 4.0)
        audio = audio * gain
        adjusted = True

    if adjusted:
        audio = np.clip(audio, -max_int16, max_int16)

    # Always convert back to int16 before returning
    return audio.astype(np.int16).tobytes()


def record():
    """Record audio from microphone. Stops after SILENCE_TIMEOUT seconds of silence."""
    audio = pyaudio.PyAudio()
    try:
        stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                            input=True, frames_per_buffer=CHUNK)
    except Exception as e:
        print(f"  [!] Mic error: {e}", flush=True)
        audio.terminate()
        return None

    frames = []
    silent_chunks = 0
    chunks_to_stop = int(RATE / CHUNK * SILENCE_TIMEOUT)
    max_chunks = int(RATE / CHUNK * MAX_RECORD_SECONDS)

    print("  Listening... speak now", flush=True)

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            level = rms(data)

            # Show simple level meter
            bars = int(min(level / 100, 20))
            print(f"\r  [{('#' * bars).ljust(20)}] {level:5.0f}", end="", flush=True)

            if level > SILENCE_THRESHOLD:
                frames.append(data)
                silent_chunks = 0
            else:
                if frames:  # only count silence after speech started
                    silent_chunks += 1
                    frames.append(data)  # include trailing silence for natural cutoff
                if silent_chunks >= chunks_to_stop:
                    break

            if len(frames) >= max_chunks:
                break
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()

    print()  # newline after meter

    if not frames or len(frames) < int(RATE / CHUNK * 0.3):
        return None

    # Normalize audio to prevent clipping distortion
    raw_audio = b''.join(frames)
    normalized_audio = normalize_audio(raw_audio)

    # Write WAV
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(normalized_audio)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def transcribe(audio_bytes):
    """Transcribe audio via Groq Whisper."""
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "audio.wav"
    try:
        resp = groq.audio.transcriptions.create(
            file=audio_file, model=STT_MODEL,
            response_format="text", temperature=0.0
        )
        text = resp.strip() if isinstance(resp, str) else resp.text.strip()
        return text
    except Exception as e:
        print(f"  [!] Transcription error: {e}", flush=True)
        return ""


def ask_llm(text, context=None):
    """Get AI response from Groq."""
    messages = [
        {"role": "system", "content": "You are a brief, helpful voice assistant. Answer in 1-2 sentences."},
    ]
    if context:
        messages.extend(context)
    messages.append({"role": "user", "content": text})

    try:
        resp = groq.chat.completions.create(
            model=LLM_MODEL, messages=messages,
            temperature=0.7, max_tokens=200,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [!] LLM error: {e}", flush=True)
        return ""


def speak(text):
    """Convert text to speech via Cartesia and play."""
    if not text:
        return
    try:
        response = cartesia.tts.generate(
            model_id="sonic-2",
            transcript=text,
            voice={"mode": "id", "id": VOICE_ID},
            output_format=TTS_FORMAT,
        )
        audio_bytes = response.read()
        stream = io.BytesIO(audio_bytes)
        pygame.mixer.music.load(stream)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
    except Exception as e:
        print(f"  [!] TTS/playback error: {e}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    context = deque(maxlen=CONTEXT_SIZE * 2)

    print()
    print("=" * 50)
    print("  Voice Assistant")
    print("  Say something, then pause to get a reply.")
    print("  Ctrl+C to exit")
    print("=" * 50)

    pygame.mixer.init()

    try:
        while True:
            audio = record()
            if not audio:
                print("  No speech detected. Try again.\n")
                continue

            print("  Transcribing...", end=" ", flush=True)
            t0 = time.perf_counter()
            text = transcribe(audio)
            print(f"[{time.perf_counter() - t0:.1f}s]")

            if not text:
                print("  Could not understand. Try again.\n")
                continue

            print(f"  You: {text}")

            print("  Thinking...", end=" ", flush=True)
            t0 = time.perf_counter()
            reply = ask_llm(text, context=list(context))
            print(f"[{time.perf_counter() - t0:.1f}s]")

            if not reply:
                print("  No response.\n")
                continue

            print(f"  AI:  {reply}")

            print("  Speaking...", end=" ", flush=True)
            t0 = time.perf_counter()
            speak(reply)
            print(f"[{time.perf_counter() - t0:.1f}s]")

            context.append({"role": "user", "content": text})
            context.append({"role": "assistant", "content": reply})
            print("-" * 50)

    except KeyboardInterrupt:
        print("\n  Bye!")
    finally:
        if pygame.mixer.get_init():
            pygame.mixer.quit()


if __name__ == "__main__":
    main()
