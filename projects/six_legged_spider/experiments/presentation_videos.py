"""Presentation copies of the best CPG gaits on ARIEL's default floor.

    uv run python experiments/presentation_videos.py

Reads ``runs/<run>/flat.mp4`` (record them first with
``python -m hexapod.replay runs/<run> --terrains flat --video``) and writes to
``presentation_videos/``:

* ``<n>_<name>.mp4``: H.264 (plays in Google Slides / Drive) with a title,
  a running clock and a "3 m reached" note at the moment the robot crosses 3 m
* ``<n>_<name>.gif``: a smaller looping version, which Slides can insert
  straight from the computer (Insert > Image) and plays automatically
* ``plain/<n>_<name>_plain.mp4``: the recording as it is (no title, clock or
  note), re-encoded to H.264 so it plays in Google Slides / Drive
"""

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation_videos"
FONT = "/System/Library/Fonts/Helvetica.ttc"
# (file name, run, title, subtitle, 3 m time on ARIEL's default floor in s)
CLIPS = [
    ("1_16-bricks_fast-k45t1s1", "fast-k45t1s1", "16 bricks  -  fast-k45t1s1",
     "45 deg knee, 1 thigh brick, 1 spine brick", 12.2),
    ("2_16-bricks_fast-steer", "fast-steer", "16 bricks  -  fast-steer",
     "same body, trained with gyro steering", 11.7),
    ("3_24-bricks_fast-l", "fast-l", "24 bricks  -  fast-l",
     "45 deg knee, 2 thigh bricks, 2 spine bricks", 10.5),
    ("4_24-bricks_fast-l-robust", "fast-l-robust", "24 bricks  -  fast-l-robust  (our pick)",
     "hardened: legs never touch in unseen conditions", 11.3),
    ("5_32-bricks_fast-xl", "fast-xl", "32 bricks  -  fast-xl  (too wide for the lane)",
     "3 thigh bricks, 3 spine bricks, 1.45 m wide", 9.2),
]


def _box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(xy, radius=10, fill=(0, 0, 0, 150))


def annotate(source: Path, target: Path, title: str, subtitle: str, finish: float) -> None:
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    big, small = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 22)
    with tempfile.TemporaryDirectory() as tmp:
        frame_no = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            t = frame_no / fps
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            line = subtitle + "  |  ARIEL default floor"
            _box(draw, (16, 16, 16 + 24 + max(draw.textlength(title, font=big),
                                                draw.textlength(line, font=small)), 104))
            draw.text((28, 24), title, font=big, fill="white")
            draw.text((28, 66), line, font=small, fill=(220, 220, 220))
            clock = f"t = {t:4.1f} s"
            width = draw.textlength(clock, font=big)
            _box(draw, (image.width - width - 44, 16, image.width - 16, 64))
            draw.text((image.width - width - 30, 22), clock, font=big, fill="white")
            if t >= finish:
                note = f"3 m reached at {finish:.1f} s"
                width = draw.textlength(note, font=big)
                x = (image.width - width) / 2
                draw.rounded_rectangle((x - 18, image.height - 76, x + width + 18,
                                        image.height - 24), radius=10, fill=(20, 140, 70, 220))
                draw.text((x, image.height - 70), note, font=big, fill="white")
            Image.alpha_composite(image, layer).convert("RGB").save(
                f"{tmp}/{frame_no:05d}.png")
            frame_no += 1
        capture.release()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
             f"{tmp}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
             "-movflags", "+faststart", str(target)],
            check=True,
        )


def to_h264(source: Path, target: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", "-an", str(target)],
        check=True,
    )


def to_gif(video: Path, gif: Path) -> None:
    filters = "fps=12,scale=540:-1:flags=lanczos"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf",
         f"{filters},split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
         "-loop", "0", str(gif)],
        check=True,
    )


def main() -> int:
    (OUT / "plain").mkdir(parents=True, exist_ok=True)
    for name, run, title, subtitle, finish in CLIPS:
        source = ROOT / "runs" / run / "flat.mp4"
        video, gif = OUT / f"{name}.mp4", OUT / f"{name}.gif"
        plain = OUT / "plain" / f"{name}_plain.mp4"
        annotate(source, video, title, subtitle, finish)
        to_gif(video, gif)
        to_h264(source, plain)
        print(f"{video.name}: {video.stat().st_size / 1e6:.1f} MB, "
              f"{gif.name}: {gif.stat().st_size / 1e6:.1f} MB, "
              f"{plain.name}: {plain.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
