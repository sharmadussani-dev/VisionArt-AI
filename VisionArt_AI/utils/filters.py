import cv2
import numpy as np


# ==========================================
# IMAGE ENHANCEMENT
# ==========================================
def enhance_image(image):

    # Increase contrast
    image = cv2.convertScaleAbs(
        image,
        alpha=1.15,
        beta=8
    )

    # Noise Reduction
    image = cv2.bilateralFilter(
        image,
        9,
        75,
        75
    )

    return image


# ==========================================
# HD PENCIL SKETCH
# ==========================================
def pencil_sketch(image):

    image = enhance_image(image)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.bilateralFilter(
        gray,
        9,
        75,
        75
    )

    invert = 255 - gray

    blur = cv2.GaussianBlur(
        invert,
        (25,25),
        0
    )

    sketch = cv2.divide(
        gray,
        255 - blur,
        scale=256
    )

    sketch = cv2.convertScaleAbs(
        sketch,
        alpha=1.8,
        beta=-25
    )

    kernel = np.array(
        [
            [0,-1,0],
            [-1,5,-1],
            [0,-1,0]
        ]
    )

    sketch = cv2.filter2D(
        sketch,
        -1,
        kernel
    )

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    sketch = cv2.addWeighted(
        sketch,
        0.92,
        255 - edges,
        0.08,
        0
    )

    return sketch


# ==========================================
# HD CARTOON
# ==========================================
def cartoon(image):

    image = enhance_image(image)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.medianBlur(
        gray,
        7
    )

    edges = cv2.adaptiveThreshold(

        gray,

        255,

        cv2.ADAPTIVE_THRESH_MEAN_C,

        cv2.THRESH_BINARY,

        9,

        8

    )

    color = cv2.bilateralFilter(

        image,

        15,

        150,

        150

    )

    cartoon = cv2.bitwise_and(

        color,

        color,

        mask=edges

    )

    return cartoon


# ==========================================
# ANIME STYLE
# ==========================================
def anime(image):

    image = enhance_image(image)

    anime = cv2.stylization(

        image,

        sigma_s=120,

        sigma_r=0.25

    )

    return anime
 # ==========================================
# OIL PAINTING
# ==========================================
def oil_painting(image):

    image = enhance_image(image)

    oil = cv2.xphoto.oilPainting(
        image,
        7,
        1
    )

    oil = cv2.detailEnhance(
        oil,
        sigma_s=10,
        sigma_r=0.15
    )

    return oil


# ==========================================
# WATERCOLOR
# ==========================================
def watercolor(image):

    image = enhance_image(image)

    water = cv2.stylization(
        image,
        sigma_s=80,
        sigma_r=0.45
    )

    water = cv2.detailEnhance(
        water,
        sigma_s=12,
        sigma_r=0.15
    )

    return water


# ==========================================
# CHARCOAL
# ==========================================
def charcoal(image):

    image = enhance_image(image)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5,5),
        0
    )

    edges = cv2.Laplacian(
        gray,
        cv2.CV_8U
    )

    charcoal = 255 - edges

    charcoal = cv2.convertScaleAbs(
        charcoal,
        alpha=2.0,
        beta=-35
    )

    kernel = np.array(
        [
            [0,-1,0],
            [-1,5,-1],
            [0,-1,0]
        ]
    )

    charcoal = cv2.filter2D(
        charcoal,
        -1,
        kernel
    )

    return charcoal


# ==========================================
# COMIC STYLE
# ==========================================
def comic(image):

    image = enhance_image(image)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(
        gray,
        70,
        150
    )

    edges = cv2.dilate(
        edges,
        np.ones((2,2),np.uint8),
        iterations=1
    )

    color = cv2.bilateralFilter(
        image,
        12,
        120,
        120
    )

    edges = cv2.cvtColor(
        edges,
        cv2.COLOR_GRAY2BGR
    )

    comic = cv2.bitwise_and(
        color,
        255 - edges
    )

    return comic
