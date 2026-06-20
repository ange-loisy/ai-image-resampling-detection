# Confond JPEG vs trace VAE : la grille JPEG 8x8 fait un peigne a d = k*N/8, dont N/2
# (k=4) = la distance d'un upsample x2. On teste 6 traitements (A-F, definis plus bas)
# sur la meme image et on lit le NFA aux positions du peigne. -> jpeg_vae_confound.png
import io
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from pipeline import detect

_MOUTON = next((p for p in ("dataset/mouton_png.png", "repo/dataset/mouton_png.png")
                if os.path.exists(p)), "dataset/mouton_png.png")

R = 5
BASE = 192


def natural_crop(size, off=0):
    g = np.array(Image.open(_MOUTON).convert("L"))
    h, w = g.shape
    top, left = (h - size) // 2 + off, (w - size) // 2 + off
    return g[top:top + size, left:left + size]


def to_jpeg(arr, q=90):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"))


def resize(arr, scale):
    n = int(round(arr.shape[0] * scale))
    return np.array(Image.fromarray(arr.astype(np.uint8)).resize((n, n), Image.BICUBIC))


def nfa_at(scores, N, frac, win=3):
    target = round(N * frac)
    cands = [scores[d] for d in scores if abs(d - target) <= win]
    return min(cands) if cands else float("nan")


base = natural_crop(BASE)
base2 = natural_crop(BASE)  # source pour x2 (avant upsample)

cases = [
    ("A. clean PNG",            base),
    ("B. JPEG QF90 (no resize)", to_jpeg(base, 90)),
    ("C. upsample x2 (PNG)",     resize(base2, 2.0)),
    ("D. x2 + JPEG QF90",        to_jpeg(resize(base2, 2.0), 90)),
    ("E. resize x1.3 -> JPEG",   to_jpeg(resize(base, 1.3), 90)),
    ("F. JPEG -> resize x1.3",   resize(to_jpeg(base, 90), 1.3)),
]

fracs = [("N/8", 0.125), ("N/4", 0.25), ("3N/8", 0.375), ("N/2", 0.5)]
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
rows = []
t_all = time.perf_counter()

for ax, (label, img) in zip(axes.ravel(), cases):
    print(f"\n=== {label}  shape={img.shape} ===")
    t0 = time.perf_counter()
    scores, sv, sh, res, S = detect(img, r=R)
    print(f"  detect {time.perf_counter()-t0:.1f}s")
    N = max(img.shape)
    dmin, vmin = min(scores.items(), key=lambda kv: kv[1])
    row = [label] + [nfa_at(scores, N, f) for _, f in fracs] + [f"{dmin/N:.3f}", f"{vmin:.1e}"]
    rows.append(row)

    ds = sorted(scores)
    ax.semilogy([d / N for d in ds], [scores[d] for d in ds], lw=0.7)
    ax.axhline(1.0, color="r", ls="--", lw=0.8)
    for name, f in fracs:
        col = "purple" if name == "N/2" else "g"
        ax.axvline(f, color=col, ls=":", lw=0.8, alpha=0.6)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("d / N"); ax.set_ylabel("NFA")

plt.suptitle("JPEG (peigne k*N/8) vs resampling : le pic N/2 est-il discriminant ?", fontsize=12)
plt.tight_layout()
plt.savefig("figures/jpeg_vae_confound.png", dpi=150)

# table
print("\n" + "=" * 90)
hdr = f"{'cas':<26}" + "".join(f"{n:>10}" for n, _ in fracs) + f"{'argmin d/N':>12}{'NFA min':>10}"
print(hdr); print("-" * len(hdr))
for r_ in rows:
    print(f"{r_[0]:<26}" + "".join(f"{v:>10.1e}" for v in r_[1:5]) + f"{r_[5]:>12}{r_[6]:>10}")
print("=" * 90)
print(f"Total {time.perf_counter()-t_all:.1f}s -> jpeg_vae_confound.png")
