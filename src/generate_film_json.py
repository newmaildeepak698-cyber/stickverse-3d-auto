import json
import os
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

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
