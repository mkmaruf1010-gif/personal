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
PLAYER_HTML_PATH = Path("player.html")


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

    if not PLAYER_HTML_PATH.exists():
        st.error("player.html missing in repository root.")
        return

    html = PLAYER_HTML_PATH.read_text(encoding="utf-8").replace("__PAYLOAD_JSON__", payload_json)
    components.html(html, height=820, scrolling=False)


if __name__ == "__main__":
    main()
