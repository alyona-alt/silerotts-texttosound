# tts_from_file.py
import torch
import numpy as np
import re
import os
import wave

# === НАСТРОЙКИ ===
TEXT_FILE = "your_text_file.txt"
OUTPUT_FILE = "output.wav"

LANGUAGE = "en"
MODEL_ID = "v3_en"   # model id
SPEAKER = "en_0"     # en_0...en_117 or "random"

SAMPLE_RATE = 48000
MAX_CHARS = 350


def load_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} is not found Error")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError("Empty file")
    return text

def split_text(text: str, max_chars: int = 350):
    sentences = re.split(r'(?<=[\.\?\!])\s+', text)
    chunks = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 > max_chars:
            if current:
                chunks.append(current.strip())
            current = sent
        else:
            current += " " + sent if current else sent

    if current:
        chunks.append(current.strip())

    return chunks

def save_wav_mono_float32_to_int16(path: str, audio: np.ndarray, sample_rate: int):
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    int16_audio = (audio * 32767).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)        # моно
        wf.setsampwidth(2)        # 2 байта = 16 бит
        wf.setframerate(sample_rate)
        wf.writeframes(int16_audio.tobytes())

def main():
    print("🔹 Loading text...")
    text = load_text(TEXT_FILE)
    chunks = split_text(text, MAX_CHARS)
    print(f"🔹 Text is divided into {len(chunks)} parts.")

    print("🔹 Loading Model Silero TTS...")
    device = torch.device("cpu")
    model, example_text = torch.hub.load(
        repo_or_dir="snakers4/silero-models",
        model="silero_tts",
        language=LANGUAGE,
        speaker=MODEL_ID,  
    )
    model.to(device)

    audio_all = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"   ▶ Processing audio for fragment {i}/{len(chunks)}...")
        audio = model.apply_tts(
            text=chunk,
            speaker=SPEAKER,      
            sample_rate=SAMPLE_RATE
        )
        # to numpy
        audio_np = audio.detach().cpu().numpy()
        audio_all.append(audio_np)

    full_audio = np.concatenate(audio_all)

    print(f"🔹 Saving in {OUTPUT_FILE}...")
    save_wav_mono_float32_to_int16(OUTPUT_FILE, full_audio, SAMPLE_RATE)
    print("✅ Done!")

if __name__ == "__main__":
    main()
