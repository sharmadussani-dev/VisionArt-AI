import streamlit as st
import cv2
import numpy as np
from PIL import Image

from utils.filters import (
    pencil_sketch,
    cartoon,
    anime,
    oil_painting,
    watercolor,
    charcoal,
    comic
)


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="VisionArt AI",
    page_icon="🎨",
    layout="wide"
)


# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

.main{
    background:#f4f8fc;
}

.title{
    text-align:center;
    font-size:50px;
    font-weight:bold;
    color:#0b5394;
}

.subtitle{
    text-align:center;
    color:gray;
    font-size:18px;
}

.block{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 0px 15px rgba(0,0,0,0.15);
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# HEADER
# -----------------------------
st.markdown(
"""
<div class="title">
🎨 VisionArt AI
</div>

<div class="subtitle">
Transform Photos into Beautiful AI Artwork
</div>
""",
unsafe_allow_html=True
)

st.write("")


# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("VisionArt AI")

filter_name = st.sidebar.selectbox(

    "Choose AI Filter",

    [

        "Pencil Sketch",

        "Cartoon",

        "Anime",

        "Oil Painting",

        "Watercolor",

        "Charcoal",

        "Comic"

    ]

)


uploaded_file = st.file_uploader(

    "Upload Image",

    type=["jpg","jpeg","png"]

)
# -----------------------------
# IMAGE PROCESSING
# -----------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_np = np.array(image)

    image_cv = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2BGR
    )

    if filter_name == "Pencil Sketch":
        output = pencil_sketch(image_cv)

    elif filter_name == "Cartoon":
        output = cartoon(image_cv)

    elif filter_name == "Anime":
        output = anime(image_cv)

    elif filter_name == "Oil Painting":
        output = oil_painting(image_cv)

    elif filter_name == "Watercolor":
        output = watercolor(image_cv)

    elif filter_name == "Charcoal":
        output = charcoal(image_cv)

    elif filter_name == "Comic":
        output = comic(image_cv)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🖼 Original Image")
        st.image(
            image,
            use_container_width=True
        )

    with col2:
        st.markdown("### 🎨 AI Output")

        if len(output.shape) == 2:
            st.image(
                output,
                use_container_width=True
            )
        else:
            st.image(
                cv2.cvtColor(
                    output,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

    # -----------------------------
    # DOWNLOAD BUTTON
    # -----------------------------
    if len(output.shape) == 2:

        success, buffer = cv2.imencode(
            ".png",
            output
        )

    else:

        success, buffer = cv2.imencode(
            ".png",
            cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )
        )

    if success:

        st.download_button(

            label="⬇ Download Image",

            data=buffer.tobytes(),

            file_name="VisionArt_Output.png",

            mime="image/png"

        )

else:

    st.info("👆 Upload an image and choose an AI filter.")

st.markdown("---")

st.markdown(
    "<center>© 2026 VisionArt AI | Developed using Python, OpenCV & Streamlit</center>",
    unsafe_allow_html=True
)