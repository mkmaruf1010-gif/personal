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

st.set_page_config(page_title="Pixel ASCII Face", layout="centered")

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
    canvas = np.zeros((480, 360, 3), dtype=np.uint8)
    cv2.ellipse(canvas, (180, 250), (110, 155), 0, 0, 360, (215, 185, 165), -1)
    return canvas


def prepare_upright_face(rgb: np.ndarray) -> np.ndarray:
    upright = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w, _ = upright.shape
    face = upright[int(h * 0.03) : int(h * 0.97), int(w * 0.04) : int(w * 0.96)]
    if face.size == 0:
        face = upright
    target_w = 420
    target_h = max(240, int(target_w * (face.shape[0] / max(1, face.shape[1]))))
    return cv2.resize(face, (target_w, target_h), interpolation=cv2.INTER_CUBIC)


def compute_blink_factor(t: float, interval: float = 3.4) -> float:
    phase = t % interval
    blink_duration = 0.26
    if phase > blink_duration:
        return 0.0
    return math.sin(math.pi * (phase / blink_duration)) ** 1.6


def apply_face_blink(
    face_rgb: np.ndarray,
    blink: float,
    eye_y_ratio: float = 0.40,
    eye_h_ratio: float = 0.14,
) -> np.ndarray:
    if blink <= 0.01:
        return face_rgb.copy()

    out = face_rgb.copy()
    h, w, _ = out.shape
    center_y = int(h * eye_y_ratio)
    band_h = max(16, int(h * eye_h_ratio))
    top = max(0, center_y - band_h // 2)
    bot = min(h, center_y + band_h // 2)

    skin_samples = []
    if top > 8:
        skin_samples.append(
            out[max(0, top - 10) : max(1, top - 2), int(w * 0.25) : int(w * 0.75)].mean(axis=(0, 1))
        )
    if h - bot > 8:
        skin_samples.append(
            out[min(h - 2, bot + 2) : min(h, bot + 10), int(w * 0.25) : int(w * 0.75)].mean(axis=(0, 1))
        )
    lid_color = np.mean(skin_samples, axis=0) if skin_samples else np.array([195.0, 165.0, 148.0])
    lash_color = np.array([22.0, 16.0, 18.0])

    closed_h = int((band_h * 0.56) * blink)
    mid_y = (top + bot) // 2
    lid_top = max(top, mid_y - closed_h)
    lid_bot = min(bot, mid_y + closed_h)

    if lid_bot > lid_top:
        x_grid = np.linspace(-1.0, 1.0, w)
        eye_mask = np.clip(np.exp(-((x_grid / 0.78) ** 4)), 0.0, 1.0)[None, :, None]
        band_slice = out[lid_top:lid_bot, :, :].astype(np.float32)
        blended = band_slice * (1.0 - eye_mask * 0.92) + lid_color * (eye_mask * 0.92)
        out[lid_top:lid_bot, :, :] = np.clip(blended, 0, 255).astype(np.uint8)

        lash_y = int(np.clip(mid_y, 0, h - 1))
        lash_row = out[lash_y, :, :].astype(np.float32)
        out[lash_y, :, :] = np.clip(
            lash_row * (1.0 - eye_mask[0, :, :] * 0.85) + lash_color * (eye_mask[0, :, :] * 0.85),
            0,
            255,
        ).astype(np.uint8)
    return out


def render_color_ascii_face(
    rgb_frame: np.ndarray,
    cols: int = 128,
    cell_w: int = 6,
    cell_h: int = 10,
    pixel_blocks: bool = False,
) -> Image.Image:
    h, w, _ = rgb_frame.shape
    rows = max(24, int(cols * (h / max(1, w)) * (cell_w / cell_h)))
    small = cv2.resize(rgb_frame, (cols, rows), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    out_img = Image.new("RGB", (cols * cell_w, rows * cell_h), (0, 0, 0))
    draw = ImageDraw.Draw(out_img)

    if pixel_blocks:
        for y in range(rows):
            py = y * cell_h
            for x in range(cols):
                r, g, b = int(small[y, x, 0]), int(small[y, x, 1]), int(small[y, x, 2])
                draw.rectangle([x * cell_w, py, (x + 1) * cell_w - 1, py + cell_h - 1], fill=(r, g, b))
        return out_img

    try:
        font = ImageFont.truetype("DejaVuSansMono-Bold.ttf", cell_h)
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
def build_face_frames_b64(
    cols: int,
    blink_enabled: bool,
    blink_interval: float,
    eye_y_ratio: float,
    pixel_blocks: bool,
    num_frames: int = 36,
) -> list[str]:
    source_rgb = load_source_image()
    face_rgb = prepare_upright_face(source_rgb)
    frames_b64 = []
    duration = max(2.8, blink_interval * 1.2)
    count = num_frames if blink_enabled else 1

    for i in range(count):
        t = (i / max(1, count)) * duration
        blink = compute_blink_factor(t, interval=blink_interval) if blink_enabled else 0.0
        animated = apply_face_blink(face_rgb, blink=blink, eye_y_ratio=eye_y_ratio)
        rendered = render_color_ascii_face(animated, cols=cols, pixel_blocks=pixel_blocks)
        buf = io.BytesIO()
        rendered.save(buf, format="PNG", optimize=True)
        frames_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return frames_b64


def main() -> None:
    st.markdown(
        "<style>.stApp{background:#000;color:#f5f5f5;}.block-container{padding-top:1rem;max-width:780px;}</style>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Face & Render Settings")
        render_style = st.radio("Style", ["Color ASCII", "Pixel Blocks"])
        cols = st.slider("Resolution (Columns)", 84, 160, 128, step=4)
        blink_enabled = st.toggle("Eye Blink", value=True)
        blink_interval = st.slider("Blink Interval (s)", 2.0, 6.0, 3.4, step=0.2)
        eye_y_ratio = st.slider("Blink Vertical Position", 0.25, 0.65, 0.40, step=0.01)
        story_lines_raw = st.text_area(
            "Lines under the face",
            value="\n".join(
                [
                    "This is the most beautiful face I have ever seen.",
                    "Every detail here feels unreal.",
                    "I keep coming back to this frame.",
                ]
            ),
            height=110,
        )
        proposal_question = st.text_input("Proposal Question", value="Will you be my girlfriend?")
        yes_message = st.text_input("On YES Message", value="Best answer ever.")

    story_lines = [line.strip() for line in story_lines_raw.splitlines() if line.strip()] or [
        "This is the most beautiful face I have ever seen."
    ]
    frames_b64 = build_face_frames_b64(
        cols=cols,
        blink_enabled=blink_enabled,
        blink_interval=blink_interval,
        eye_y_ratio=eye_y_ratio,
        pixel_blocks=(render_style == "Pixel Blocks"),
    )

    payload_json = json.dumps(
        {
            "frames": frames_b64,
            "fps": 11,
            "storyLines": story_lines,
            "proposalQuestion": proposal_question,
            "yesMessage": yes_message,
            "optionDelayMs": 2200,
        }
    ).replace("</script>", "<\\/script>")

    html_template = r"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; background: #000; color: #f4f4f5;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      display: flex; justify-content: center; padding: 12px;
    }
    .stage {
      width: 100%; max-width: 680px; background: #000; border: 1px solid #222;
      border-radius: 14px; padding: 18px 16px 28px; display: flex;
      flex-direction: column; align-items: center;
    }
    .face-wrap { width: 100%; max-width: 440px; display: flex; justify-content: center; }
    #faceImg { width: 100%; height: auto; border-radius: 10px; display: block; user-select: none; }
    .caption-box {
      margin-top: 16px; min-height: 86px; width: 100%; max-width: 600px;
      text-align: center; display: flex; flex-direction: column; gap: 7px; align-items: center;
    }
    .line {
      font-size: 16px; line-height: 1.45; color: #e4e4e7; opacity: 0;
      transform: translateY(8px); transition: opacity 0.65s ease, transform 0.65s ease;
    }
    .line.show { opacity: 1; transform: translateY(0); }
    .line.primary { color: #fff; font-weight: 700; }
    .proposal-zone {
      margin-top: 12px; width: 100%; max-width: 620px; min-height: 155px;
      display: flex; flex-direction: column; align-items: center; gap: 12px;
    }
    .question { font-size: 21px; font-weight: 700; color: #fff; text-align: center; opacity: 0; transition: opacity 0.6s ease; }
    .question.show { opacity: 1; }
    .btn-arena { position: relative; width: 100%; height: 108px; opacity: 0; pointer-events: none; transition: opacity 0.45s ease; }
    .btn-arena.ready { opacity: 1; pointer-events: auto; }
    .btn {
      position: absolute; top: 28px; padding: 11px 28px; font-size: 15px; font-weight: 700;
      font-family: inherit; border-radius: 999px; border: none; cursor: pointer; user-select: none; touch-action: none;
    }
    #yesBtn { left: calc(50% - 135px); background: #fff; color: #000; }
    #noBtn { left: calc(50% + 35px); background: #27272a; color: #f4f4f5; border: 1px solid #52525b; transition: left 0.14s ease-out, top 0.14s ease-out; }
    .accepted {
      display: none; margin-top: 8px; text-align: center; padding: 16px 20px;
      border: 1px solid #3f3f46; border-radius: 12px; background: rgba(255,255,255,0.06); max-width: 520px;
    }
    .accepted h3 { margin: 0 0 6px; font-size: 20px; color: #fff; }
    .accepted p { margin: 0; font-size: 14px; color: #d4d4d8; }
    .replay-btn {
      margin-top: 12px; background: transparent; color: #a1a1aa; border: 1px solid #3f3f46;
      border-radius: 999px; padding: 6px 16px; font-size: 12px; cursor: pointer; font-family: inherit;
    }
  </style>
</head>
<body>
  <div class="stage">
    <div class="face-wrap"><img id="faceImg" alt="Pixel ASCII Face" /></div>
    <div class="caption-box" id="captionBox"></div>
    <div class="proposal-zone">
      <div class="question" id="questionEl"></div>
      <div class="btn-arena" id="arena">
        <button class="btn" id="yesBtn" type="button">Yes</button>
        <button class="btn" id="noBtn" type="button">No</button>
      </div>
      <div class="accepted" id="acceptedBox">
        <h3>She said Yes.</h3>
        <p id="yesMsgEl"></p>
        <button class="replay-btn" id="replayBtn" type="button">Replay</button>
      </div>
    </div>
  </div>
  <script id="appConfig" type="application/json">__PAYLOAD_JSON__</script>
  <script>
    const CFG = JSON.parse(document.getElementById("appConfig").textContent);
    const faceImg = document.getElementById("faceImg");
    const captionBox = document.getElementById("captionBox");
    const questionEl = document.getElementById("questionEl");
    const arena = document.getElementById("arena");
    const yesBtn = document.getElementById("yesBtn");
    const noBtn = document.getElementById("noBtn");
    const acceptedBox = document.getElementById("acceptedBox");
    const yesMsgEl = document.getElementById("yesMsgEl");
    const replayBtn = document.getElementById("replayBtn");

    let frameIdx = 0;
    if (CFG.frames.length) {
      faceImg.src = "data:image/png;base64," + CFG.frames[0];
      if (CFG.frames.length > 1) {
        setInterval(() => {
          frameIdx = (frameIdx + 1) % CFG.frames.length;
          faceImg.src = "data:image/png;base64," + CFG.frames[frameIdx];
        }, 1000 / CFG.fps);
      }
    }

    let timers = [];
    function clearTimers() { timers.forEach(id => clearTimeout(id)); timers = []; }

    function resetButtons() {
      const aw = arena.clientWidth || 560;
      yesBtn.style.left = Math.max(16, aw * 0.5 - 135) + "px";
      yesBtn.style.top = "28px";
      noBtn.style.left = Math.min(aw - 110, aw * 0.5 + 35) + "px";
      noBtn.style.top = "28px";
    }

    function dodgeNoButton(pointerX, pointerY) {
      const aw = arena.clientWidth || 560, ah = arena.clientHeight || 108;
      const bw = noBtn.offsetWidth || 76, bh = noBtn.offsetHeight || 42, pad = 8;
      let bestX = pad, bestY = pad, bestDist = -1;
      for (let i = 0; i < 18; i++) {
        const candX = pad + Math.random() * Math.max(1, aw - bw - pad * 2);
        const candY = pad + Math.random() * Math.max(1, ah - bh - pad * 2);
        const dist = Math.hypot((candX + bw / 2) - pointerX, (candY + bh / 2) - pointerY);
        if (dist > bestDist) { bestDist = dist; bestX = candX; bestY = candY; }
