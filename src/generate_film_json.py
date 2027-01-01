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

SFX = ["boom", "ding", "glitch", "pop", "tick", "whoosh", "none"]

PROMPT = f"""You are a viral YouTube Shorts director (Zack D. Films style pacing and storytelling).
Create a punchy, mind-blowing 25-32 second Short with EXACTLY 6 beats.
Return ONLY valid JSON with this exact schema:

{{
  "title": "Catchy Short title under 70 chars #shorts",
  "description": "Short description with 3 hashtags",
  "vo_text": "Full continuous narration text across all 6 beats (65-85 words total).",
  "beats": [
    {{
      "beat": 1,
      "narration": "Exact sentence(s) for this beat.",
      "image_prompt": "Detailed 3D stylized cinematic render description that literally shows what happens in this beat. Include subject, action, lighting, angle, and '3D stylized Pixar/Unreal Engine explainer render, dramatic studio lighting, vertical 9:16 composition, no text, no watermark'.",
      "motion": "zoom_in" or "zoom_out" or "pan_left" or "pan_right",
      "sfx": "one of {SFX}"
    }}
  ]
}}

Rules:
- Hook must grab attention in the first 2 seconds.
- Every `image_prompt` must visually match its exact `narration` sentence with zero generic filler.
- Keep the visual style consistent across all 6 beats (crisp 3D stylized explainer aesthetic, vibrant lighting).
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
                        temperature=0.9,
                    ),
                )
                data = json.loads(resp.text)
                with open("film.json", "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                print(f"Generated film.json with {model_name}: {data['title']}")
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
