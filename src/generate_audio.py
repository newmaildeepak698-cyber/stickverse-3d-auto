import asyncio
import json
import edge_tts
from faster_whisper import WhisperModel

VOICE = "en-US-AndrewNeural"  # Calm, warm, conversational narrator
OUTPUT_AUDIO = "vo.mp3"

async def generate_tts(text: str):
    # Slightly measured rate (~160 wpm)
    communicate = edge_tts.Communicate(text, VOICE, rate="-3%")
    await communicate.save(OUTPUT_AUDIO)

def group_phrases(words, max_words=3):
    phrases = []
    chunk = []
    for w in words:
        chunk.append(w)
        ends_punct = w["word"].rstrip().endswith((".", ",", "?", "!", ";", ":"))
        if len(chunk) >= max_words or ends_punct:
            phrases.append({
                "t": [round(chunk[0]["start"], 2), round(chunk[-1]["end"], 2)],
                "text": " ".join(x["word"].strip() for x in chunk)
            })
            chunk = []
    if chunk:
        phrases.append({
            "t": [round(chunk[0]["start"], 2), round(chunk[-1]["end"], 2)],
            "text": " ".join(x["word"].strip() for x in chunk)
        })
    return phrases

def main():
    with open("film.json", "r", encoding="utf-8") as f:
        film = json.load(f)

    asyncio.run(generate_tts(film["vo_text"]))
    print("Generated", OUTPUT_AUDIO)

    # Extract word-level timestamps with Whisper (CPU-friendly tiny model)
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(OUTPUT_AUDIO, word_timestamps=True)

    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"word": w.word.strip(), "start": w.start, "end": w.end})

    film["vo"] = OUTPUT_AUDIO
    film["words"] = words
    film["phrases"] = group_phrases(words, max_words=3)

    with open("film.json", "w", encoding="utf-8") as f:
        json.dump(film, f, indent=2)

    print(f"Updated film.json with {len(words)} words and {len(film['phrases'])} caption phrases.")

if __name__ == "__main__":
    main()
