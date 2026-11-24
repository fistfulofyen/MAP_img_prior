"""Build the image set for the image-type comparison (ECE 771 project).

Writes 256 x 256 grayscale PNGs to datasets/image_types/<category>/. Every source
is already on this computer: test images bundled with scikit-image and matplotlib,
the Set3C images, and two synthetic images generated here. Nothing is downloaded.

Run once from this folder in the DL conda environment:
    python prepare_image_types.py
To test your own images, drop them (any size, color or gray) into a category
folder, or a new folder; compare_image_types.py converts them when it loads them.
"""

import gzip
from pathlib import Path

import matplotlib
import numpy as np
import skimage
from PIL import Image
from skimage.data import binary_blobs
from deepinv.utils.demo import load_dataset

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "datasets" / "image_types"
SET3C_DIR = BASE_DIR / "datasets" / "set3c" / "0"
SKIMAGE_DIR = Path(skimage.__file__).parent / "data"
MPL_DIR = Path(matplotlib.get_data_path()) / "sample_data"
SIZE = 256

# Display names for the category folders, in report order.
CATEGORIES = {
    "piecewise_constant": "Piecewise-constant",
    "text": "Text and documents",
    "natural": "Natural photos",
    "texture": "Textures",
    "smooth": "Smooth shading and portraits",
    "medical": "Microscopy and medical",
    "astronomy": "Astronomy",
}


def load_gray_square(path, size=SIZE):
    """Open an image as grayscale in [0, 1], scale its shorter side to `size`, center-crop to a square.

    Transparent pixels are composited onto white first.
    """
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    img = img.convert("L")
    return square(np.asarray(img, dtype=np.float32) / 255, size)


def square(array, size=SIZE):
    """Scale a 2-D array in [0, 1] so its shorter side is `size`, then center-crop it."""
    img = Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8))
    scale = size / min(img.size)
    new = (max(size, round(img.width * scale)), max(size, round(img.height * scale)))
    img = img.resize(new, Image.LANCZOS)
    left, top = (new[0] - size) // 2, (new[1] - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.asarray(img, dtype=np.float32) / 255


def mri_slice():
    """Brain MRI slice from matplotlib's sample data (256 x 256, 16-bit)."""
    with gzip.open(MPL_DIR / "s1045.ima.gz") as f:
        raw = np.frombuffer(f.read(), np.uint16).reshape(256, 256).astype(np.float32)
    return square(raw / np.percentile(raw, 99.7))


def blobs():
    """Synthetic piecewise-constant image: random blobs at two gray levels."""
    mask = binary_blobs(length=SIZE, blob_size_fraction=0.08, n_dim=2, volume_fraction=0.4, rng=0)
    return np.where(mask, 0.8, 0.2).astype(np.float32)


def starfield():
    """Synthetic star field: point sources of heavy-tailed brightness on a dark sky."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    sky = np.full((SIZE, SIZE), 0.03, dtype=np.float64)
    for _ in range(160):
        cy, cx = rng.uniform(0, SIZE, 2)
        brightness = min(1.0, 0.08 * rng.pareto(1.5) + 0.05)
        width = rng.uniform(0.6, 1.6)
        sky += brightness * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * width**2))
    return np.clip(sky, 0, 1).astype(np.float32)


# category -> list of (name, loader)
SOURCES = {
    "piecewise_constant": [
        ("phantom", lambda: load_gray_square(SKIMAGE_DIR / "phantom.png")),
        ("blobs", blobs),
        ("horse", lambda: load_gray_square(SKIMAGE_DIR / "horse.png")),
        ("logo", lambda: load_gray_square(SKIMAGE_DIR / "logo.png")),
    ],
    "text": [
        ("text", lambda: load_gray_square(SKIMAGE_DIR / "text.png")),
        ("page", lambda: load_gray_square(SKIMAGE_DIR / "page.png")),
    ],
    "natural": [
        ("camera", lambda: load_gray_square(SKIMAGE_DIR / "camera.png")),
        ("coffee", lambda: load_gray_square(SKIMAGE_DIR / "coffee.png")),
        ("chelsea", lambda: load_gray_square(SKIMAGE_DIR / "chelsea.png")),
        ("rocket", lambda: load_gray_square(SKIMAGE_DIR / "rocket.jpg")),
        ("motorcycle", lambda: load_gray_square(SKIMAGE_DIR / "motorcycle_left.png")),
        ("butterfly", lambda: load_gray_square(SET3C_DIR / "butterfly.png")),
        ("starfish", lambda: load_gray_square(SET3C_DIR / "starfish.png")),
    ],
    "texture": [
        ("brick", lambda: load_gray_square(SKIMAGE_DIR / "brick.png")),
        ("grass", lambda: load_gray_square(SKIMAGE_DIR / "grass.png")),
        ("gravel", lambda: load_gray_square(SKIMAGE_DIR / "gravel.png")),
        ("leaves", lambda: load_gray_square(SET3C_DIR / "leaves.png")),
    ],
    "smooth": [
        ("astronaut", lambda: load_gray_square(SKIMAGE_DIR / "astronaut.png")),
        ("grace_hopper", lambda: load_gray_square(MPL_DIR / "grace_hopper.jpg")),
        ("moon", lambda: load_gray_square(SKIMAGE_DIR / "moon.png")),
    ],
    "medical": [
        ("cell", lambda: load_gray_square(SKIMAGE_DIR / "cell.png")),
        ("ihc", lambda: load_gray_square(SKIMAGE_DIR / "ihc.png")),
        ("retina", lambda: load_gray_square(SKIMAGE_DIR / "retina.jpg")),
        ("mri", mri_slice),
    ],
    "astronomy": [
        ("hubble", lambda: load_gray_square(SKIMAGE_DIR / "hubble_deep_field.jpg")),
        ("starfield", starfield),
    ],
}


def main():
    if not SET3C_DIR.exists():  # fresh clone: let DeepInverse download Set3C first
        load_dataset("set3c", transform=None, data_dir=BASE_DIR / "datasets")
    for category, items in SOURCES.items():
        folder = OUT_DIR / category
        folder.mkdir(parents=True, exist_ok=True)
        for name, load in items:
            image = load()
            Image.fromarray((image * 255).round().astype(np.uint8)).save(folder / f"{name}.png")
        print(f"{CATEGORIES[category]:30s} {len(items)} images -> {folder}")


if __name__ == "__main__":
    main()
