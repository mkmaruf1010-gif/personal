import base64
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Pixel ASCII Eyes", layout="centered")

IMAGE_CANDIDATES = [
    "3d7b1fa7-ecd8-403c-87d3-8372b900bba0_2.jpg",
    "3d7b1fa7-ecd8-403c-87d3-8372b900bba0.jpg",
    "eye.jpg",
    "eye.jpeg",
    "eye.png",
    "eye.webp",
]
PLAYER_HTML_PATH = Path("player.html")


def find_image_bytes() -> tuple[bytes | None, str | None]:
    root = Path(".")

    # 1. Exact candidate names in root or common subfolders
    for name in IMAGE_CANDIDATES:
        for candidate in (root / name, root / "assets" / name, root / "images" / name):
            if candidate.exists() and candidate.is_file():
                return candidate.read_bytes(), str(candidate)

    # 2. Fallback: first image file in root or assets/images
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    search_dirs = [root, root / "assets", root / "images"]
    for folder in search_dirs:
        if not folder.exists():
            continue
        for pat in patterns:
            files = sorted(folder.glob(pat))
            if files:
                return files[0].read_bytes(), str(files[0])

    return None, None


def main() -> None:
    st.markdown(
        "<style>.stApp{background:#000;color:#f5f5f5;}.block-container{padding-top:1rem;max-width:780px;}</style>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Display Settings")
        uploaded_img = st.file_uploader(
            "Fallback Image (if not in repo)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        style = st.radio("Style", ["Photo + ASCII", "Pixel Blocks"])
        cols = st.slider("Grid Columns", 60, 160, 108, step=4)
        blink_enabled = st.toggle("Eye Blink", value=True)
        blink_interval = st.slider("Blink Interval (s)", 2.0, 6.0, 3.4, step=0.2)
        eye_y_ratio = st.slider("Blink Vertical Position", 0.25, 0.70, 0.48, step=0.01)

        story_lines_raw = st.text_area(
            "Lines under the eyes",
            value="\n".join(
                [
                    "This is the most beautiful eye I have ever seen.",
                    "Every time I look at this, it stays on my mind.",
                    "I didn't plan to fall this hard, yet here I am.",
                ]
            ),
            height=110,
        )
        proposal_question = st.text_input("Proposal Question", value="Will you be my girlfriend?")
        yes_message = st.text_input("On YES Message", value="Best answer ever.")

    if uploaded_img is not None:
        img_bytes = uploaded_img.getvalue()
        img_source = uploaded_img.name
    else:
        img_bytes, img_source = find_image_bytes()

    if not img_bytes:
        st.error(
            "Reference image not found in repository root. "
            "Upload your image to the GitHub repo root (next to app.py) or select one from the sidebar."
        )
        return

    if not PLAYER_HTML_PATH.exists():
        st.error("player.html missing in repository root.")
        return

    image_b64 = base64.b64encode(img_bytes).decode("ascii")
    story_lines = [line.strip() for line in story_lines_raw.splitlines() if line.strip()] or [
        "This is the most beautiful eye I have ever seen."
    ]

    payload_json = json.dumps(
        {
            "imageB64": image_b64,
            "style": style,
            "cols": cols,
            "blinkEnabled": blink_enabled,
            "blinkInterval": blink_interval,
            "eyeYRatio": eye_y_ratio,
            "storyLines": story_lines,
            "proposalQuestion": proposal_question,
            "yesMessage": yes_message,
            "optionDelayMs": 2200,
        }
    ).replace("</script>", "<\\/script>")

    html = PLAYER_HTML_PATH.read_text(encoding="utf-8").replace("__PAYLOAD_JSON__", payload_json)
    st.caption(f"Loaded image: {img_source}")
    components.html(html, height=820, scrolling=False)


if __name__ == "__main__":
    main()
