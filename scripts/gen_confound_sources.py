# Genere figures/confound_sources.png : les 6 versions de l'image source (zoom sur une
# zone texturee) pour la section ambiguite JPEG/VAE.
import io
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# permet d'importer pipeline/peak_features quand on lance `py scripts/...` depuis la racine
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peak_features import center_crop

MOUTON  = "dataset/mouton_png.png"
BASE    = 192    # taille de l'image source (même que jpeg_vae_confound.py)
ZOOM    = 64     # taille du patch zoomé (pixels)
JPEG_QF = 90


def load_base():
    arr = np.array(Image.open(MOUTON).convert("L"))
    h, w = arr.shape
    t, l = (h - BASE) // 2, (w - BASE) // 2
    return arr[t:t + BASE, l:l + BASE]


def to_jpeg(arr, q=JPEG_QF):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"))


def resize(arr, scale):
    n = int(round(arr.shape[0] * scale))
    return np.array(Image.fromarray(arr.astype(np.uint8)).resize((n, n), Image.BICUBIC))


def best_patch(arr, size):
    """Trouve la région de taille `size` avec la plus forte variance (plus d'artefacts visibles)."""
    h, w = arr.shape
    best_var, best_t, best_l = -1, 0, 0
    step = size // 2
    for t in range(0, h - size + 1, step):
        for l in range(0, w - size + 1, step):
            v = float(np.var(arr[t:t+size, l:l+size]))
            if v > best_var:
                best_var, best_t, best_l = v, t, l
    return arr[best_t:best_t+size, best_l:best_l+size], best_t, best_l


def get_patch(arr, t, l, size):
    """Extrait un patch aux coordonnées données (avec clamp)."""
    h, w = arr.shape
    t = min(t, h - size)
    l = min(l, w - size)
    return arr[t:t+size, l:l+size]


base = load_base()

cases = [
    ("A. PNG propre",         base),
    ("B. JPEG seul",          to_jpeg(base)),
    ("C. ×2 PNG (VAE-like)",  resize(base, 2.0)),
    ("D. ×2 puis JPEG",       to_jpeg(resize(base, 2.0))),
    ("E. ×1.3 puis JPEG",     to_jpeg(resize(base, 1.3))),
    ("F. JPEG puis ×1.3",     resize(to_jpeg(base), 1.3)),
]

# trouver la zone la plus texturée sur l'image de référence (A = base)
ref = cases[0][1]
_, pt, pl = best_patch(ref, ZOOM)

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, (label, img) in zip(axes.ravel(), cases):
    scale = img.shape[0] / ref.shape[0]
    pt_s = int(pt * scale)
    pl_s = int(pl * scale)
    zoom_s = int(ZOOM * scale)
    patch = get_patch(img, pt_s, pl_s, zoom_s)
    ax.imshow(patch, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.axis("off")
    ax.text(0.5, -0.03,
            f"patch {ZOOM}×{ZOOM} px — image {img.shape[1]}×{img.shape[0]}",
            ha="center", va="top", transform=ax.transAxes,
            fontsize=8, color="#555")

fig.suptitle("Versions de l'image source — zoom sur zone texturée",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/confound_sources.png", dpi=160, bbox_inches="tight")
print("-> figures/confound_sources.png")
