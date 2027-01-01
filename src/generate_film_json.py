import json
import os
from google import genai
from google.genai import types

# Uses your free Gemini API key from GitHub Secrets
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

PROMPT = """
You are writing a 30-to-35-second YouTube Short script and storyboard JSON following the Photoreal 3D Explainer formula.

Rules:
- Word count: 78 to 95 words total (calm, curious, conversational, ~160 wpm).
- Second person ("you", "your") from the very first word.
- No intro, no "did you know", no channel plug, no CTA, no outro.
- 5-beat structure:
  1. HOOK (0-10%): Scenario + small twist ("but...") inside the first sentence.
  2. FIRST_PAYOFF (10-30%)
  3. TURN (30-45%)
  4. ESCALATE (45-70%)
  5. REVERSAL (70-100%): Ends cleanly with no explanation after.
- Output ONLY valid JSON matching this schema:
{
  "title": "Short Catchy Title #Shorts",
  "description": "1-2 sentence description",
  "fps": 29.97,
  "size": [1080, 1920],
  "mode": "story",
  "vo_text": "Full spoken script here...",
  "shots": [
    {
      "t": [0.0, 1.2],
      "code": "HOOK_MEDIUM",
      "set": "studio_void",
      "visual": "What happens physically on screen",
      "camera": {"path": "push_arc", "fov": 40, "dof": {"fstop": 2.8}},
      "out": {"type": "whip", "dir": "right", "frames": 6}
    }
  ],
  "sfx": [
    {"t": 1.15, "file": "whoosh.wav"}
  ]
}
"""

def main():
    topic = os.environ.get("VIDEO_TOPIC", "Why mirrors seem to flip left and right, not up and down")
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"{PROMPT}\n\nTopic: {topic}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        ),
    )

    data = json.loads(response.text)
    with open("film.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print("Saved film.json successfully:", data.get("title"))

if __name__ == "__main__":
    main()

