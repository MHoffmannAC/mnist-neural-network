"""Build the small flower dataset used by pages/dl-transfer.py.

Downloads tf_flowers (CC-BY 2.0, https://www.tensorflow.org/datasets/catalog/tf_flowers),
center-crops a balanced random subset to 96x96 and precomputes frozen MobileNetV2
(alpha=0.35) embeddings, so the app never has to download the photos or run the backbone
over the whole set at runtime.

Usage: python scripts/make_flowers_subset.py [download_dir]
"""

import sys
import tarfile
import urllib.request
from pathlib import Path

import tensorflow as tf  # import before numpy/PIL users on macOS
import numpy as np
from PIL import Image

URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
PER_CLASS = 80
SIZE = 96
OUT = Path(__file__).resolve().parent.parent / "data" / "flowers_96.npz"


def center_crop(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return np.asarray(img.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    tgz = root / "flower_photos.tgz"
    if not (root / "flower_photos").exists():
        if not tgz.exists():
            urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as tar:
            tar.extractall(root, filter="data")

    classes = sorted(p.name for p in (root / "flower_photos").iterdir() if p.is_dir())
    rng = np.random.default_rng(0)
    images, labels = [], []
    for label, name in enumerate(classes):
        files = sorted((root / "flower_photos" / name).glob("*.jpg"))
        for f in rng.choice(files, PER_CLASS, replace=False):
            images.append(center_crop(f))
            labels.append(label)
    images = np.stack(images)
    labels = np.array(labels, dtype=np.int8)

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), alpha=0.35, include_top=False,
        weights="imagenet", pooling="avg",
    )
    x = tf.keras.applications.mobilenet_v2.preprocess_input(images.astype("float32"))
    emb = backbone.predict(x, batch_size=50, verbose=0).astype("float16")

    np.savez_compressed(
        OUT, images=images, labels=labels, classes=np.array(classes), embeddings=emb,
    )
    print(f"{OUT}: {OUT.stat().st_size / 1e6:.1f} MB, images {images.shape}, emb {emb.shape}")


if __name__ == "__main__":
    main()
