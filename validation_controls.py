"""
Validation de la pipeline IRD — contrôle négatif (zéro fausse alarme) + sensibilité.

Objectif report : démontrer le "False Alarm Control" du papier.
  - NEGATIF  : image NON resamplée  -> NFA >= 1 partout (aucune détection)
  - POSITIF  : même image resamplée x1.3 (bicubic) -> drop NFA net à d predit

4 cas : {bruit blanc, image naturelle} x {non-resamplé, resamplé}.
Le bruit blanc est le test H0 rigoureux (résidu = bruit blanc par construction).
L'image naturelle (crop, pas de resampling) teste le cas réaliste : la
cross-validation doit tuer les faux positifs dus au contenu.

Sortie : validation_controls.png + résumé console.
"""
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
SCALE = 1.3
M = 256                      # taille source (carrée -> cross-validation alignée)
N = int(M * SCALE)           # 332
D_EXP = M % N                # 256
D_FOLD = N - D_EXP           # 76  <- distance de repliement visible
rng = np.random.default_rng(0)


def resample(arr, n):
    return np.array(Image.fromarray(arr.astype(np.uint8)).resize((n, n), Image.BICUBIC))


def natural_crop(size):
    g = np.array(Image.open(_MOUTON).convert("L"))
    h, w = g.shape
    top, left = (h - size) // 2, (w - size) // 2
    return g[top:top + size, left:left + size]


def summarize(name, scores, expected=None):
    dets = sorted([(d, v) for d, v in scores.items() if v < 1.0], key=lambda x: x[1])
    dmin, vmin = min(scores.items(), key=lambda kv: kv[1])
    print(f"\n[{name}]")
    print(f"  NFA min = {vmin:.2e} à d={dmin} (d/N={dmin/max(scores)+0:.3f})")
    print(f"  détections (NFA<1) : {len(dets)}")
    for d, v in dets[:6]:
        flag = ""
        if expected and any(abs(d - e) <= R for e in expected):
            flag = "  <-- distance attendue"
        print(f"    d={d:4d}  NFA={v:.2e}{flag}")
    if not dets:
        print("    aucune  -> zéro fausse alarme")
    return dets


cases = [
    ("bruit blanc — NON resamplé",
     rng.integers(0, 256, (M, M), dtype=np.uint8), None),
    ("bruit blanc — resamplé x1.3",
     resample(rng.integers(0, 256, (M, M), dtype=np.uint8), N), [D_EXP, D_FOLD]),
    ("naturelle (crop) — NON resamplée",
     natural_crop(M), None),
    ("naturelle (crop) — resamplée x1.3",
     resample(natural_crop(M), N), [D_EXP, D_FOLD]),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
results = {}
t_all = time.perf_counter()

for ax, (label, img, expected) in zip(axes.ravel(), cases):
    print(f"\n{'='*64}\n>>> {label}  (shape={img.shape})")
    t0 = time.perf_counter()
    scores, scores_v, scores_h, res, S = detect(img, r=R)
    print(f"  temps detect : {time.perf_counter()-t0:.1f}s")
    summarize(label, scores, expected)
    results[label] = scores

    Nimg = max(img.shape)
    ds = sorted(scores)
    ax.semilogy([d / Nimg for d in ds], [scores[d] for d in ds], lw=0.8)
    ax.axhline(1.0, color="r", ls="--", lw=0.8, label="ε=1")
    if expected:
        for e in expected:
            ax.axvline(e / Nimg, color="g", ls=":", lw=0.9, label=f"d attendu={e}")
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("d / N")
    ax.set_ylabel("NFA")
    ax.legend(fontsize=7)

plt.suptitle("Validation IRD — contrôle négatif (zéro fausse alarme) vs sensibilité",
             fontsize=12)
plt.tight_layout()
plt.savefig("figures/validation_controls.png", dpi=150)
print(f"\n{'='*64}\nTotal : {time.perf_counter()-t_all:.1f}s  -> validation_controls.png")
