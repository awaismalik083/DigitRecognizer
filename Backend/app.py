import base64, io, os
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, request, jsonify

app = Flask(__name__)

# ---- load model weights (exported by export_weights.py) ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
weights = np.load(os.path.join(BASE_DIR, "Model", "weights.npz"))


def predict_probs(x):
    """x: (n, 28, 28) raw 0-255 values -> (n, 10) probabilities"""
    h = x.reshape(len(x), -1)
    h = np.maximum(h @ weights["W0"] + weights["b0"], 0)   # dense + relu
    h = np.maximum(h @ weights["W1"] + weights["b1"], 0)   # dense + relu
    z = h @ weights["W2"] + weights["b2"]                  # dense
    z -= z.max(axis=1, keepdims=True)                      # softmax
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def center_digit(img):
    """Cropped white-on-black digit -> (28, 28) array centered like MNIST."""
    img = img.copy()
    img.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - img.width) // 2, (28 - img.height) // 2))
    arr = np.array(canvas, dtype="float32")   # 0-255, as the model expects

    total = arr.sum()
    if total > 0:
        ys, xs = np.indices(arr.shape)
        cy = (ys * arr).sum() / total
        cx = (xs * arr).sum() / total
        arr = np.roll(arr, (round(14 - cy), round(14 - cx)), axis=(0, 1))
    return arr


def preprocess(data_url):
    b64 = data_url.split(",")[-1]
    img = Image.open(io.BytesIO(base64.b64decode(b64)))

    # transparent canvas -> white background
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    img = ImageOps.invert(bg.convert("L"))    # black-on-white -> white-on-black

    mask = np.array(img) > 30                 # True where there is ink
    if not mask.any():
        return None

    # split into digits: groups of columns with ink, separated by empty columns
    cols = mask.any(axis=0)
    segments, start = [], None
    for x, has_ink in enumerate(cols):
        if has_ink and start is None:
            start = x
        elif not has_ink and start is not None:
            segments.append((start, x))
            start = None
    if start is not None:
        segments.append((start, len(cols)))

    digits = []
    for x0, x1 in segments:
        part = img.crop((x0, 0, x1, img.height))
        bbox = part.point(lambda p: 255 if p > 30 else 0).getbbox()
        if bbox is None:
            continue
        digits.append(center_digit(part.crop(bbox)))

    if not digits:
        return None
    return np.stack(digits)                   # shape (n, 28, 28)


@app.route("/predict", methods=["POST"])
def predict():
    image = (request.get_json() or {}).get("image")
    if not image:
        return jsonify(error="No image provided"), 400

    x = preprocess(image)
    if x is None:
        return jsonify(error="Canvas is blank"), 400

    probs = predict_probs(x)                  # one row per digit
    digits = [int(np.argmax(p)) for p in probs]
    confidences = [float(np.max(p)) for p in probs]

    return jsonify(
        number="".join(str(d) for d in digits),
        digits=digits,
        confidences=confidences,
        # kept so a single-digit frontend still works
        digit=digits[0],
        confidence=confidences[0],
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(port=8000)