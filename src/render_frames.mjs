import fs from 'fs';
import path from 'path';
import { execSync } from 'child_process';
import puppeteer from 'puppeteer';

const film = JSON.parse(fs.readFileSync('film.json', 'utf8'));
const fps = film.fps || 29.97;

// Calculate total duration from the last spoken word (+0.8s tail per SKILL_3.md)
const lastWordEnd = film.words?.length
  ? film.words[film.words.length - 1].end
  : 30;
const duration = lastWordEnd + 0.8;
const totalFrames = Math.ceil(duration * fps);

const framesDir = path.resolve('frames');
fs.mkdirSync(framesDir, { recursive: true });

async function main() {
  const browser = await puppeteer.launch({
    headless: 'new',
    args: [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
      '--ignore-gpu-blocklist'
    ]
  });

  const page = await browser.newPage();
  await page.setViewport({ width: 1080, height: 1920, deviceScaleFactor: 1 });

  const htmlUrl = 'file://' + path.resolve('src/renderer/index.html');
  await page.goto(htmlUrl, { waitUntil: 'networkidle0' });

  await page.evaluate((data) => {
    window.loadFilm(data);
  }, film);

  console.log(`Rendering ${totalFrames} frames (${duration.toFixed(2)}s at ${fps} fps)...`);

  for (let i = 0; i < totalFrames; i++) {
    await page.evaluate((idx) => {
      window.renderFrame(idx);
    }, i);

    const framePath = path.join(framesDir, `frame_${String(i).padStart(5, '0')}.png`);
    await page.screenshot({ path: framePath });

    if (i % 60 === 0) {
      console.log(`Rendered frame ${i}/${totalFrames}`);
    }
  }

  await browser.close();

  // Mux frames + voiceover into final H.264 MP4
  const cmd = [
    'ffmpeg -y',
    `-framerate ${fps}`,
    `-i "${path.join(framesDir, 'frame_%05d.png')}"`,
    `-i "${film.vo || 'vo.mp3'}"`,
    '-c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p',
    '-c:a aac -b:a 192k',
    '-shortest',
    'output.mp4'
  ].join(' ');

  console.log('Running FFmpeg:', cmd);
  execSync(cmd, { stdio: 'inherit' });
  console.log('Done! Created output.mp4');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
