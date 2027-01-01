import json
import os
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ANIMATIONS = [
    "idle", "fall", "laugh", "look_around", "mind_blown", "point",
    "run", "scared", "shocked", "shrug", "talk", "thumbs_up", "walk", "wave"
]

PROPS = [
    "battery", "brain", "car", "clock", "earth", "fire", "laptop", "lock",
    "microscope", "money", "phone", "rocket", "scale", "skull", "trophy", "warning_sign"
]

CAMERAS = ["wide", "close_up", "whip_pan", "orbit", "low_angle"]
SFX = ["boom", "ding", "glitch", "pop", "tick", "whoosh", "none"]

PROMPT = f"""You are a viral 3D explainer YouTube Shorts director (Zack D. Films style pacing).
Create a punchy, mind-blowing 25-32 second explainer script with EXACTLY 5 beats.
Return ONLY valid JSON with this exact schema:

{{
  "title": "Catchy Short title under 70 chars #shorts",
  "description": "Short description with 3 hashtags",
  "vo_text": "Full continuous narration text across all 5 beats (65-85 words total).",
  "beats": [
    {{
      "beat": 1,
      "narration": "Exact sentence(s) for this beat.",
      "animation": "one of {ANIMATIONS}",
      "prop": "one of {PROPS}",
      "camera": "one of {CAMERAS}",
      "label": "Short 1-3 word 3D callout text (e.g. '300 PSI' or 'BIG LIE')",
      "sfx": "one of {SFX}"
    }}
  ]
}}

Rules:
- Hook must grab attention in the first 2 seconds.
- Pick a DIFFERENT prop and animation when the story shifts.
- Keep `label` uppercase, punchy, max 16 characters.
"""

def main():
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=PROMPT,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.9,
        ),
    )
    data = json.loads(resp.text)
    with open("film.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Generated film.json: {data['title']}")

if __name__ == "__main__":
    main()
