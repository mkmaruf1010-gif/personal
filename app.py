import base64
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Pixel ASCII Eyes",
    layout="centered",
)

ASCII_CHARS = " .:-=+*#%@"
IMAGE_CANDIDATES = [
    "3d7b1fa7-ecd8-403c-87d3-8372b900bba0.jpg",
    "eye.jpg",
    "eye.png",
]


def load_source_image() -> np.ndarray:
    for name in IMAGE_CANDIDATES:
        path = Path(name)
        if path.exists():
            img = cv2.imread(str(path))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    canvas = np.zeros((320, 640, 3), dtype=np.uint8)
    for cx in (200, 440):
        cv2.ellipse(canvas, (cx, 160), (110, 60), 0, 0, 360, (235, 235, 235), -1)
        cv2.circle(canvas, (cx, 160), 38, (90, 110, 125), -1)
        cv2.circle(canvas, (cx, 160), 17, (15, 15, 18), -1)
        cv2.circle(canvas, (cx - 10, 148), 6, (255, 255, 255), -1)
    return canvas


def extract_both_upright_eyes(rgb: np.ndarray) -> np.ndarray:
    # Rotate 90 degrees counter-clockwise so both eyes are upright together
    upright = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w, _ = upright.shape

    # Crop the region covering both eyes cleanly
    y1, y2 = int(h * 0.25), int(h * 0.56)
    x1, x2 = int(w * 0.14), int(w * 0.88)

    both_eyes = upright[y1:y2, x1:x2]
    if both_eyes.size == 0:
        return upright
    return cv2.resize(both_eyes, (640, 230), interpolation=cv2.INTER_CUBIC)


def compute_blink_factor(t: float, interval: float = 3.6) -> float:
    phase = t % interval
    blink_duration = 0.28
    if phase > blink_duration:
        return 0.0
    x = phase / blink_duration
    return math.sin(math.pi * x) ** 1.6


def animate_both_eyes_frame(
    eyes_rgb: np.ndarray,
    blink: float,
    gaze_x: float,
    gaze_y: float,
) -> np.ndarray:
    h, w, _ = eyes_rgb.shape
    gray = cv2.cvtColor(eyes_rgb, cv2.COLOR_RGB2GRAY)

    # Split into left and right halves so each eye's iris/pupil tracks independently
    mid = w // 2
    halves = [
        (0, mid, eyes_rgb[:, :mid], gray[:, :mid]),
        (mid, w, eyes_rgb[:, mid:], gray[:, mid:]),
    ]

    shift_x = int(np.clip(gaze_x, -1.0, 1.0) * 12)
    shift_y = int(np.clip(gaze_y, -1.0, 1.0) * 7)

    out = eyes_rgb.copy()
    for x_start, x_end, half_rgb, half_gray in halves:
        hh, hw, _ = half_rgb.shape
        blurred = cv2.GaussianBlur(half_gray, (15, 15), 0)
        _, thresh = cv2.threshold(blurred, 58, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = hw // 2, hh // 2
        else:
            cx, cy = hw // 2, hh // 2

        yy, xx = np.mgrid[0:hh, 0:hw]
        radius = min(hh, hw) * 0.25
        iris_mask = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius**2)))
        iris_mask = np.clip(iris_mask, 0.0, 1.0)[..., None]

        shifted_half = np.roll(half_rgb, shift=(shift_y, shift_x), axis=(0, 1))
        blended_half = (
            half_rgb * (1.0 - 0.65 * iris_mask) + shifted_half * (0.65 * iris_mask)
        ).astype(np.uint8)
        out[:, x_start:x_end] = blended_half

    # Synchronized blink across both eyes
    if blink > 0.01:
        lid_h = int((h * 0.52) * blink)
        edge = max(4, int(h * 0.04))
        top_end = min(h, lid_h)
        bot_start = max(0, h - lid_h)

        out[: max(0, top_end - edge), :] = (8, 6, 8)
        out[min(h, bot_start + edge) :, :] = (8, 6, 8)

        for i in range(edge):
            alpha = i / edge
            y_top = top_end - edge + i
            if 0 <= y_top < h:
                out[y_top, :] = (
                    out[y_top, :] * alpha + np.array([12, 9, 12]) * (1 - alpha)
                ).astype(np.uint8)
            y_bot = bot_start + i
            if 0 <= y_bot < h:
                out[y_bot, :] = (
                    out[y_bot, :] * (1 - alpha) + np.array([12, 9, 12]) * alpha
                ).astype(np.uint8)

    # Soft vignette so both eyes blend into pure black without hard box edges
    vignette_x = np.cos(np.linspace(-1.32, 1.32, w)) ** 1.3
    vignette_y = np.cos(np.linspace(-1.38, 1.38, h)) ** 1.6
    mask = np.outer(vignette_y, vignette_x)[..., None]
    return np.clip(out * mask, 0, 255).astype(np.uint8)


def render_color_ascii_image(
    rgb_frame: np.ndarray,
    cols: int = 112,
    cell_w: int = 7,
    cell_h: int = 12,
) -> Image.Image:
    h, w, _ = rgb_frame.shape
    rows = max(14, int(cols * (h / max(1, w)) * (cell_w / cell_h)))

    small = cv2.resize(rgb_frame, (cols, rows), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    out_img = Image.new("RGB", (cols * cell_w, rows * cell_h), (0, 0, 0))
    draw = ImageDraw.Draw(out_img)
    try:
        font = ImageFont.truetype("DejaVuSansMono-Bold.ttf", cell_h - 1)
    except OSError:
        font = ImageFont.load_default()

    max_idx = len(ASCII_CHARS) - 1
    for y in range(rows):
        py = y * cell_h
        for x in range(cols):
            val = int(gray[y, x])
            ch = ASCII_CHARS[int(val / 255 * max_idx)]
            if ch != " ":
                r, g, b = int(small[y, x, 0]), int(small[y, x, 1]), int(small[y, x, 2])
                draw.text((x * cell_w, py), ch, fill=(r, g, b), font=font)

    return out_img


@st.cache_data(show_spinner=False)
def build_ascii_frames_b64(
    cols: int,
    blink_interval: float,
    num_frames: int = 42,
) -> list[str]:
    source_rgb = load_source_image()
    both_eyes = extract_both_upright_eyes(source_rgb)

    frames_b64 = []
    duration = max(3.0, blink_interval * 1.35)
    for i in range(num_frames):
        t = (i / num_frames) * duration
        blink = compute_blink_factor(t, interval=blink_interval)
        gx = 0.14 * math.sin(2 * math.pi * i / num_frames)
        gy = 0.08 * math.cos(2 * math.pi * i / num_frames)

        animated = animate_both_eyes_frame(both_eyes, blink, gx, gy)
        ascii_img = render_color_ascii_image(animated, cols=cols)

        buf = io.BytesIO()
        ascii_img.save(buf, format="PNG", optimize=True)
        frames_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return frames_b64


def main() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #000000; color: #f5f5f5; }
        .block-container { padding-top: 1rem; max-width: 820px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Settings")
        cols = st.slider("ASCII Resolution", 76, 132, 112, step=4)
        blink_interval = st.slider("Blink Interval (s)", 2.2, 5.5, 3.6, step=0.2)
        story_lines_raw = st.text_area(
            "Story Lines (one per line)",
            value="\n".join(
                [
                    "This is the most beautiful eye I have ever seen.",
                    "Every time I look into them, the whole world goes quiet.",
                    "I didn't plan to fall this hard, yet here I am.",
                ]
            ),
            height=120,
        )
        proposal_question = st.text_input(
            "Proposal Question",
            value="Will you be my girlfriend?",
        )
        yes_message = st.text_input(
            "On YES Message",
            value="Best answer ever. Now come here and let me look at you properly.",
        )

    story_lines = [line.strip() for line in story_lines_raw.splitlines() if line.strip()]
    if not story_lines:
        story_lines = ["This is the most beautiful eye I have ever seen."]

    frames_b64 = build_ascii_frames_b64(cols, blink_interval)

    payload = json.dumps(
        {
            "frames": frames_b64,
            "fps": 11,
            "storyLines": story_lines,
            "proposalQuestion": proposal_question,
            "yesMessage": yes_message,
            "optionDelayMs": 2200,
        }
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        * {{ box-sizing: border-box; }}
        body {{
          margin: 0;
          background: #000;
          color: #f4f4f5;
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
          display: flex;
          justify-content: center;
          align-items: center;
          min-height: 620px;
        }}
        .stage {{
          position: relative;
          width: 100%;
          max-width: 760px;
          min-height: 580px;
          background: #000;
          border: 1px solid #1f1f23;
          border-radius: 14px;
          padding: 20px 18px 28px;
          overflow: hidden;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: flex-start;
        }}
        .eye-wrap {{
          width: 100%;
          max-width: 700px;
          display: flex;
          justify-content: center;
        }}
        #eyeImg {{
          width: 100%;
          height: auto;
          border-radius: 8px;
          display: block;
          user-select: none;
          -webkit-user-drag: none;
        }}
        .caption-box {{
          margin-top: 18px;
          min-height: 92px;
          width: 100%;
          max-width: 680px;
          text-align: center;
          display: flex;
          flex-direction: column;
          gap: 8px;
          align-items: center;
        }}
        .line {{
          font-size: 16px;
          line-height: 1.5;
          color: #e4e4e7;
          opacity: 0;
          transform: translateY(8px);
          transition: opacity 0.65s ease, transform 0.65s ease;
        }}
        .line.show {{
          opacity: 1;
          transform: translateY(0);
        }}
        .line.primary {{
          color: #ffffff;
          font-weight: 700;
          letter-spacing: 0.2px;
        }}
        .proposal-zone {{
          margin-top: 14px;
          width: 100%;
          max-width: 680px;
          min-height: 155px;
          position: relative;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: flex-start;
          gap: 14px;
        }}
        .question {{
          font-size: 21px;
          font-weight: 700;
          color: #fff;
          text-align: center;
          opacity: 0;
          transition: opacity 0.6s ease;
        }}
        .question.show {{ opacity: 1; }}
        .btn-arena {{
          position: relative;
          width: 100%;
          height: 108px;
          opacity: 0;
          pointer-events: none;
          transition: opacity 0.45s ease;
        }}
        .btn-arena.ready {{
          opacity: 1;
          pointer-events: auto;
        }}
        .btn {{
          position: absolute;
          top: 28px;
          padding: 11px 28px;
          font-size: 15px;
          font-weight: 700;
          font-family: inherit;
          border-radius: 999px;
          border: none;
          cursor: pointer;
          user-select: none;
          -webkit-user-select: none;
          touch-action: none;
        }}
        #yesBtn {{
          left: calc(50% - 135px);
          background: #ffffff;
