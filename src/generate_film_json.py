import json
import os
import time
from google import genai
from google.genai import types
from google.genai.errors import ServerError

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]

PROMPT = """You are a viral YouTube Shorts director making a 42-48 second comedic visual-joke Short (~34-38 shots) in a hand-drawn 2D ink-stickman cartoon style.

Return ONLY valid JSON with this exact schema:
{
  "title": "Catchy Short title under 70 chars #shorts",
  "description": "Short description with 3 hashtags",
  "vo_text": "Continuous narration text (110-125 words total, ~2.6 words/s). Conversational, witty, visual joke. No intro, no CTA.",
  "beats": [
    {
      "beat": 1,
      "narration": "Exact 1-4 word caption phrase.",
      "image_prompt": "Short plain-English visual tags (max 35 words) describing ONLY the character, action, expression, prop, and background. Always use plain color names (no hex codes). Include: warm cream face, teal storefront, warm tan paving.",
      "motion": "zoom_in" or "zoom_out" or "pan_left" or "pan_right",
      "transition": "dissolve" or "cut"
    }
  ]
}

Rules:
- Recurring characters (use exact plain color names, NEVER hex codes):
  * Boy: yellow shirt, blue overalls, expressive ink stickman cartoon face.
  * Baker: red shirt, cream apron, slightly larger build, tall white hat.
- Keep every "image_prompt" under 35 words so it fits inside CLIP's 77-token limit.
- NEVER use the words: comic, manga, panel, split screen, anime, border, 3d, photorealistic, or hex codes like #FFB017.
- Every shot must show a clear physical action, expression change (eyes first, then head/shoulders), or contact prop.
- Use short, punchy 1-4 word phrases for "narration" (these become the burned-in captions).
- Do not include text or speech bubbles inside "image_prompt".
"""

def main():
    last_err = None
    for model_name in MODELS:
        for attempt in range(1, 4):
            try:
                print(f"Trying {model_name} (attempt {attempt}/3)...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=PROMPT,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.85,
                    ),
                )
                data = json.loads(resp.text)
                with open("film.json", "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                print(f"Generated film.json ({len(data['beats'])} shots): {data['title']}")
                return
            except ServerError as e:
                last_err = e
                wait = 5 * attempt
                print(f"{model_name} returned 5xx, waiting {wait}s...")
                time.sleep(wait)
            except Exception as e:
                last_err = e
                print(f"{model_name} failed ({e}), trying next model...")
                break

    raise RuntimeError(f"All models failed. Last error: {last_err}")

if __name__ == "__main__":
    main()
