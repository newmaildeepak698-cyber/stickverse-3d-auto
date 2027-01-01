import asyncio
import json
import os
from pathlib import Path
from google import genai
from google.genai import types
import edge_tts

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

SKILL_PATH = Path("SKILL.md")
skill_rules = SKILL_PATH.read_text(encoding="utf-8") if SKILL_PATH.exists() else (
    "Hand-drawn 2D ink-stickman cartoon style. Thick #1B1517 ink outlines. "
    "Warm cream faces, yellow shirt + blue overalls for boy, red shirt + cream apron for other character. "
    "Captions centered at y=1350 (70.3% height on 1080x1920), bold white text with black outline."
)

PROMPT = f"""You are a viral YouTube Shorts director, comedy writer, and HTML5 Canvas 2D animator for StickVerse.

Follow these exact style and character rules from SKILL.md:
{skill_rules}

Your job is to create ONE fresh, relatable 30-40 second comedic visual-joke Short (e.g., everyday Indian life, college, tech, bakery, auto fare, chai stall).

Return ONLY valid JSON with this exact schema:
{{
  "title": "Catchy title under 65 chars #shorts",
  "vo_text": "Continuous narration text (85-110 words, snappy, funny, no intro/outro).",
  "duration": 32,
  "scene_js": "Valid raw JavaScript code defining: function renderEpisodeFrame(ctx, t, duration) {{ ... }}"
}}

Requirements for `scene_js`:
- Canvas size is always 1080 x 1920 (9:16 vertical).
- `t` is the current time in seconds (0 to `duration`).
- Draw the full scene every frame: background, custom props specific to THIS joke, expressive stickman characters with smooth Forward Kinematics (limbs attached at joints, rotating with sin/cos/easing), eye blinks, mouth/lip movement, and dynamic camera zoom/pan (`ctx.save(); ctx.translate(...); ctx.scale(...); ... ctx.restore();`).
- Include crisp burned-in 1-4 word captions centered at x=540, y=1350 (70.3% height), white bold sans-serif font with thick black stroke, switching smoothly as `t` progresses.
- Do NOT use external images, fetch(), DOM elements, or requestAnimationFrame inside `renderEpisodeFrame`. Pure deterministic Canvas 2D math only.
"""

async def make_vo(text, out_path="vo.mp3"):
    communicate = edge_tts.Communicate(text, voice="en-IN-PrabhatNeural", rate="+8%")
    await communicate.save(out_path)

def main():
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=PROMPT,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.9,
        ),
    )
    data = json.loads(resp.text)

    Path("episode_meta.json").write_text(
        json.dumps({"title": data["title"], "duration": data.get("duration", 32)}, indent=2),
        encoding="utf-8",
    )
    Path("episode_scene.js").write_text(data["scene_js"], encoding="utf-8")
    asyncio.run(make_vo(data["vo_text"], "vo.mp3"))
    print(f"Generated: {data['title']} -> episode_scene.js + vo.mp3")

if __name__ == "__main__":
    main()
