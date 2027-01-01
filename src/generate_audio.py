import asyncio
import json
import os
import edge_tts
from gtts import gTTS

OUTPUT_AUDIO = "vo.mp3"
VOICE = "en-US-ChristopherNeural"

async def generate_edge_tts(text: str):
    communicate = edge_tts.Communicate(text, VOICE, max_retries=2, retry_delay=2.0)
    await communicate.save(OUTPUT_AUDIO)

def generate_gtts_fallback(text: str):
    print("Falling back to gTTS...")
    tts = gTTS(text=text, lang="en")
    tts.save(OUTPUT_AUDIO)

def main():
    with open("film.json", "r", encoding="utf-8") as f:
        film = json.load(f)

    text = film.get("vo_text", "").strip()
    if not text:
        raise ValueError("film.json 'vo_text' is empty.")

    try:
        print(f"Generating voiceover with edge-tts ({VOICE})...")
        asyncio.run(generate_edge_tts(text))
        if not os.path.exists(OUTPUT_AUDIO) or os.path.getsize(OUTPUT_AUDIO) == 0:
            raise RuntimeError("edge-tts produced an empty audio file.")
        print("Saved vo.mp3 via edge-tts.")
    except Exception as e:
        print(f"edge-tts failed ({e}). Switching to gTTS fallback...")
        if os.path.exists(OUTPUT_AUDIO):
            os.remove(OUTPUT_AUDIO)
        generate_gtts_fallback(text)
        print("Saved vo.mp3 via gTTS.")

if __name__ == "__main__":
    main()
