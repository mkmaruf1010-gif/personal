import base64
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Pixel ASCII Eyes", layout="centered")

IMAGE_CANDIDATES = [
    "eye.jpg",
    "eye.jpeg",
    "eye.png",
    "eye.webp",
    "3d7b1fa7-ecd8-403c-87d3-8372b900bba0_2.jpg",
    "3d7b1fa7-ecd8-403c-87d3-8372b900bba0.jpg",
]
PLAYER_HTML_PATH = Path("player.html")


def find_image_bytes() -> tuple[bytes | None, str | None]:
    root = Path(".")
    for name in IMAGE_CANDIDATES:
        for candidate in (root / name, root / "assets" / name, root / "images" / name):
            if candidate.exists() and candidate.is_file():
                return candidate.read_bytes(), str(candidate)

    for folder in (root, root / "assets", root / "images"):
        if not folder.exists():
            continue
        for pat in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            files = sorted(folder.glob(pat))
            if files:
                return files[0].read_bytes(), str(files[0])
    return None, None


def main() -> None:
    st.markdown(
        "<style>.stApp{background:#000;color:#f5f5f5;}.block-container{padding-top:1rem;max-width:820px;}</style>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Display Settings")
        uploaded_img = st.file_uploader("Fallback Image", type=["jpg", "jpeg", "png", "webp"])
        style = st.radio("Style", ["Photo + ASCII", "Pixel Blocks"])
        cols = st.slider("Grid Columns", 60, 160, 128, step=4)
        blink_enabled = st.toggle("Eye Blink", value=True)
        blink_interval = st.slider("Blink Interval (s)", 2.0, 6.0, 3.4, step=0.2)
        eye_y_ratio = st.slider("Blink Vertical Position", 0.35, 0.80, 0.62, step=0.01)
        story_lines_raw = st.text_area(
            "Lines under the eyes",
            value="\n".join([
                "This is the most beautiful eye I have ever seen.",
                "Every time I look at this, it stays on my mind.",
                "I didn't plan to fall this hard, yet here I am.",
            ]),
            height=110,
        )
        proposal_question = st.text_input("Proposal Question", value="Will you be my girlfriend?")
        yes_message = st.text_input("On YES Message", value="Best answer ever.")

    if uploaded_img is not None:
        img_bytes, img_source = uploaded_img.getvalue(), uploaded_img.name
    else:
        img_bytes, img_source = find_image_bytes()

    if not img_bytes:
        st.error("Reference image not found in repository root.")
        return
    if not PLAYER_HTML_PATH.exists():
        st.error("player.html missing in repository root.")
        return

    payload_json = json.dumps({
        "imageB64": base64.b64encode(img_bytes).decode("ascii"),
        "style": style,
        "cols": cols,
        "blinkEnabled": blink_enabled,
        "blinkInterval": blink_interval,
        "eyeYRatio": eye_y_ratio,
        "storyLines": [line.strip() for line in story_lines_raw.splitlines() if line.strip()]
        or ["This is the most beautiful eye I have ever seen."],
        "proposalQuestion": proposal_question,
        "yesMessage": yes_message,
        "optionDelayMs": 2200,
    }).replace("</script>", "<\\/script>")

    html = PLAYER_HTML_PATH.read_text(encoding="utf-8").replace("__PAYLOAD_JSON__", payload_json)
    st.caption(f"Loaded image: {img_source}")
    components.html(html, height=780, scrolling=False)


if __name__ == "__main__":
    main()
