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

PROMPT = """You are a viral YouTube Shorts director making a 42-48 second comedic visual-joke Short (~34-38 shots) in the "ink-stickman" 2D comic style.

Return ONLY valid JSON with this exact schema:
{
  "title": "Catchy Short title under 70 chars #shorts",
  "description": "Short description with 3 hashtags",
  "vo_text": "Continuous narration text (110-125 words total, ~2.6 words/s). Conversational, witty, visual joke. No intro, no CTA.",
  "beats": [
    {
      "beat": 1,
      "narration": "Exact 1-4 word caption phrase.",
      "image_prompt": "Danbooru-style tags describing ONLY this shot's subject, expression, pose, prop, and background. Always include: 2d comic illustration, bold black ink outlines, flat cel shading, expressive eyes, warm cream face (#F7F5F0), solid flat colors, storefront teal (#135155), warm paving (#E4C1A0), no 3d render, no photorealism.",
      "motion": "zoom_in" or "zoom_out" or "pan_left" or "pan_right",
      "transition": "dissolve" or "cut"
    }
  ]
}

Rules:
- Recurring characters:
  * Boy: yellow shirt (#FFB017), blue overalls (#136DAE), expressive ink stickman-cartoon face.
  * Baker/rival: red shirt (#E03825), cream apron (#FFF3CF), slightly larger build.
- Every shot must show a clear action, expression change (eyes first, then head/shoulders), or contact prop.
- Use short, punchy 1-4 word phrases for "narration".
- Do not include text/speech bubbles inside "image_prompt".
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
