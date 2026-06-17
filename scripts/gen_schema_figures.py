"""
Génère figures/schema_spectre_png.png et figures/schema_spectre_jpeg.png
à partir de cas contrôlés (une image naturelle + resize ×2 exact).

Cas contrôlés :
  PNG  -> (A) image naturelle brute | (B) image resizée ×2 (signature VAE pure)
  JPEG -> (A) image naturelle + JPEG QF90 | (B) image ×2 + JPEG QF90
"""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from peak_features import image_features, center_crop

SIZE    = 256
JPEG_QF = 90
MOUTON  = "dataset/mouton_png.png"


def load_gray(path, crop=SIZE):
    arr = np.array(Image.open(path).convert("L"))
    return center_crop(arr, crop)


def jpeg_compress(gray, qf=JPEG_QF):
    buf = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8)).save(buf, format="JPEG", quality=qf)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"))


def resize_x2(gray):
    im = Image.fromarray(gray.astype(np.uint8))
    n = gray.shape[0] * 2
    return center_crop(np.array(im.resize((n, n), Image.BICUBIC)), SIZE)


def get_amps(gray):
    f = image_features(gray, r=5)
    pc = f["per_comb"]
    return {
        "N8":  pc["N/8"]["amp"],
        "N4":  pc["N/4"]["amp"],
        "3N8": pc["3N/8"]["amp"],
        "N2":  pc["N/2"]["amp"],
    }


# ── cas contrôlés ─────────────────────────────────────────────────────────
print("Chargement image de référence...")
base = load_gray(MOUTON, crop=SIZE * 2)   # plus grand pour le resize ×2

print("Calcul cas naturel PNG...")
nat_png  = get_amps(center_crop(base, SIZE))

print("Calcul cas ×2 PNG...")
vae_png  = get_amps(resize_x2(center_crop(base, SIZE)))

print("Calcul cas naturel JPEG...")
nat_jpeg = get_amps(jpeg_compress(center_crop(base, SIZE)))

print("Calcul cas ×2 + JPEG...")
vae_jpeg = get_amps(jpeg_compress(resize_x2(center_crop(base, SIZE))))

for name, d in [("naturel PNG", nat_png), ("x2 PNG", vae_png),
                ("naturel JPEG", nat_jpeg), ("x2 JPEG", vae_jpeg)]:
    print(f"  {name:15s}  N/8={d['N8']:.4f}  N/4={d['N4']:.4f}  3N/8={d['3N8']:.4f}  N/2={d['N2']:.4f}")


# ── figure PNG ────────────────────────────────────────────────────────────
POSITIONS = ["N/8", "N/4", "3N/8", "N/2"]
KEYS      = ["N8",  "N4",  "3N8",  "N2"]
x = np.arange(len(POSITIONS))

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
fig.suptitle("Amplitudes de corrélation spectrales -- cas PNG (image contrôlée)",
             fontsize=13, fontweight="bold")

for ax, (label, d, color) in zip(axes, [
    ("Image naturelle (PNG)", nat_png, "#5b9bd5"),
    ("Image resizée ×2 (PNG)", vae_png, "#ed7d31"),
]):
    vals = [d[k] for k in KEYS]
    bars = ax.bar(x, vals, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
    bars[3].set_edgecolor("#c00000")
    bars[3].set_linewidth(2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(POSITIONS, fontsize=11)
    ax.set_ylabel("Amplitude de corrélation", fontsize=10)
    ax.set_title(label, fontsize=11)
    top = max(vals) * 1.4
    ax.set_ylim(0, max(top, 0.05))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

n2_val = vae_png["N2"]
axes[1].annotate("Pic isolé N/2\n(signature VAE)", xy=(3, n2_val * 0.95),
                 xytext=(1.8, n2_val * 0.75),
                 arrowprops=dict(arrowstyle="->", color="#c00000"),
                 color="#c00000", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig("figures/schema_spectre_png.png", dpi=150, bbox_inches="tight")
print("-> figures/schema_spectre_png.png")


# ── figure JPEG ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
fig.suptitle("Amplitudes de corrélation spectrales -- cas JPEG QF90 (image contrôlée)",
             fontsize=13, fontweight="bold")

for ax, (label, d, color) in zip(axes, [
    ("Image naturelle + JPEG", nat_jpeg, "#5b9bd5"),
    ("Image ×2 + JPEG", vae_jpeg, "#ed7d31"),
]):
    vals = [d[k] for k in KEYS]
    baseline = 0.5 * (d["N8"] + d["3N8"])
    excess   = d["N2"] - baseline
    bars = ax.bar(x, vals, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
    bars[3].set_edgecolor("#c00000")
    bars[3].set_linewidth(2.5)
    ax.axhline(baseline, color="#555", linestyle="--", linewidth=1.3)
    top = max(vals) * 1.45
    ax.set_ylim(0, max(top, 0.05))
    ax.set_xticks(x)
    ax.set_xticklabels(POSITIONS, fontsize=11)
    ax.set_ylabel("Amplitude de corrélation", fontsize=10)
    ax.set_title(label, fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    # annotation amp_excess sur la barre N/2
    sign = "+" if excess >= 0 else ""
    mid_y = baseline + excess / 2
    ax.annotate(f"amp_excess\n{sign}{excess:.3f}",
                xy=(3, d["N2"]), xytext=(1.9, mid_y + top * 0.05),
                arrowprops=dict(arrowstyle="->", color="#c00000"),
                color="#c00000", fontsize=9, fontweight="bold")
    # label baseline
    ax.text(3.55, baseline + top * 0.015, "baseline", fontsize=8, color="#555")

plt.tight_layout()
plt.savefig("figures/schema_spectre_jpeg.png", dpi=150, bbox_inches="tight")
print("-> figures/schema_spectre_jpeg.png")
