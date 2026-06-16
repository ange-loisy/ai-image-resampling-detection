import numpy as np
import matplotlib.pyplot as plt
from pipeline import detect
from PIL import Image

def load_gray(path):
    return np.array(Image.open(path).convert("L"))

images = {
    # --- paysage ---
    # "paysage original": "dataset/paysage_original.png",
    # "paysage chatgpt":  "dataset/chat_gpt.png",
    # "paysage gemini":   "dataset/Gemini_Generated_Image.png",

    # --- portrait ---
    "portrait original": "dataset/famille_original.png",
    "portrait chatgpt":  "dataset/famille_chatgpt.png",
    "portrait gemini":   "dataset/famille_gemini.png",
}

fig, axes = plt.subplots(1, 3, figsize=(18, 4), sharey=True)

for ax, (label, path) in zip(axes, images.items()):
    img = load_gray(path)
    N = img.shape[0]
    scores, scores_v, scores_h, _, _ = detect(img, r=5)

    ds = sorted(scores)
    nfas = [scores[d] for d in ds]
    ds_norm = [d / N for d in ds]

    ax.semilogy(ds_norm, nfas, lw=0.8)
    ax.axhline(1.0, color='r', ls='--', lw=0.8, label='ε=1')
    for frac, lbl in [(0.5, "N/2"), (0.25, "N/4"), (0.125, "N/8")]:
        ax.axvline(frac, color='g', ls=':', lw=0.6, alpha=0.5, label=lbl)
    ax.set_title(label)
    ax.set_xlabel("d / N")
    if ax == axes[0]:
        ax.set_ylabel("NFA")
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig("figures/nfa_comparison.png", dpi=150)
plt.show()
