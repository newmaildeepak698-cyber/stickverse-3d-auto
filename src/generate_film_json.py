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

SFX = ["whoosh", "pop", "ding", "boom", "tick", "glitch", "none"]

PROMPT = f"""You are a viral YouTube Shorts director following a strict Photoreal 3D Explainer style.
Create a punchy, mind-blowing 42-48 second Short (~36-38 shots, ~1.2s per shot) in second-person ("you").

Return ONLY valid JSON with this exact schema:
{{
  "title": "Catchy Short title under 70 chars #shorts",
  "description": "Short description with 3 hashtags",
  "vo_text": "Continuous narration text (115-125 words total, ~2.6-2.75 words/s). Connectors: but/so/and/because/which. One stressed word in CAPS. No intro, no 'did you know', no CTA.",
  "beats": [
    {{
      "beat": 1,
      "narration": "Exact 1-4 word caption phrase spoken here.",
      "image_prompt": "Literal visual action matching the narration. Bright commercial realism, physically based materials, soft high-key light, brand teal walls (#4EA6BC), saturated solid-color casual clothing (lime green tee or light-blue polo with jeans), stylized-realistic adult human, no outlines, no toon shading, vertical 9:16 composition, no watermark.",
      "motion": "zoom_in" or "zoom_out" or "pan_left" or "pan_right",
      "transition": "whip" or "cut",
      "sfx": "one of {SFX}"
    }}
  ]
}}

Structure rules:
- Beat 1-4 (HOOK, 0-10%): Scenario + twist ("but...") inside the first 3 seconds.
- Beat 5-11 (FIRST_PAYOFF, 10-30%): Immediate result.
- Beat 12-17 (TURN, 30-45%): Why / reveal.
- Beat 18-27 (ESCALATE, 45-70%): Scale up the consequence.
- Beat 28-38 (REVERSAL, 70-100%): The "but..." twist ending.
- Use readable props for numbers/claims (price tags, calendars, signs, counters).
- Every shot must have a concrete, literal visual matching its exact caption phrase.
- Never render real identifiable people or third-party creator names/logos.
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
                print(f"{model_name} returned 503/5xx, waiting {wait}s...")
                time.sleep(wait)
            except Exception as e:
                last_err = e
                print(f"{model_name} failed ({e}), trying next model...")
                break

    raise RuntimeError(f"All models failed. Last error: {last_err}")

if __name__ == "__main__":
    main()
