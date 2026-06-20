# Compare notre pipeline au code officiel li-yanhao/ird sur une image test (mouton x2).
# Parametres alignes : fenetre rank 7x7, window_ratio 0.10, r=5 voisins.
# Annexe du rapport ; necessite un clone local de li-yanhao/ird (cf. IRD_REPO ci-dessous).

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# notre implémentation (lancer depuis la racine du projet)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import detect as our_detect
from peak_features import center_crop

# implémentation originale li-yanhao/ird : adapter ce chemin vers votre clone local,
# ou définir la variable d'environnement IRD_REPO
IRD_REPO = os.environ.get("IRD_REPO", "/Users/agshayn/Desktop/cours/2A/IMA/4IM06/Projet/ird")
sys.path.insert(0, IRD_REPO)
try:
    from src.ird import detect_resampling as ird_detect
except ImportError:
    raise SystemExit(
        f"Code officiel IRD introuvable dans {IRD_REPO!r}. "
        "Clonez https://github.com/li-yanhao/ird et indiquez son chemin via IRD_REPO."
    )

MOUTON = "dataset/mouton_png.png"
SIZE   = 256
R      = 5

def make_test_image(path, size):
    arr = np.array(Image.open(path).convert("L"))
    small = center_crop(arr, size)
    resized = np.array(Image.fromarray(small.astype(np.uint8))
                       .resize((size * 2, size * 2), Image.BICUBIC))
    return center_crop(resized, size)

img = make_test_image(MOUTON, SIZE)
N = img.shape[0]

# notre implémentation
print("Calcul notre implémentation (pipeline.py)...")
scores, _, _, _, _ = our_detect(img, r=R, w=7)

# implémentation originale (axe horizontal, mêmes paramètres)
print("Calcul implémentation originale IRD...")
ird_nfa_arr = ird_detect(
    img.astype(np.float32),
    preproc='rt',
    preproc_param={'rt_size': 3},   # sz=3 → fenêtre 7×7, identique à nous
    window_ratio=0.10,
    nb_neighbor=R,
    direction='horizontal',
    is_jpeg=False,
    is_demosaic=False,
)
ird_scores = {d: float(ird_nfa_arr[d]) for d in range(1, len(ird_nfa_arr))}

# résumé numérique
print("\n=== NFA aux positions clés (mouton PNG ×2, N=256) ===")
print(f"{'Pos':>6}  {'d':>4}  {'Notre impl (cross-val)':>22}  {'IRD original (horiz.)':>22}")
for frac, name in [(0.125,'N/8'), (0.25,'N/4'), (0.375,'3N/8'), (0.5,'N/2')]:
    d = int(round(frac * N))
    our = scores.get(d, float('nan'))
    ird = ird_scores.get(d, float('nan'))
    print(f"{name:>6}  {d:>4}  {our:>22.3e}  {ird:>22.3e}")

# figure
KEY_FRACS = [(0.125,'N/8','#888'), (0.25,'N/4','#888'),
             (0.375,'3N/8','#888'), (0.5,'N/2','#c00000')]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
fig.suptitle(
    "Comparaison implémentation : notre pipeline vs originale (li-yanhao/ird)\n"
    f"Image test : mouton PNG ×2 ({SIZE}×{SIZE} px)  —  r = {R}, fenêtre rank 7×7",
    fontsize=11, fontweight='bold')

for ax, (label, nfa_dict, color) in zip(axes, [
    ("Notre implémentation\n(pipeline.py, cross-validation max(v,h))", scores,    "#2166ac"),
    ("Implémentation originale\n(li-yanhao/ird, axe horizontal)",       ird_scores,"#d6604d"),
]):
    ds   = sorted(nfa_dict.keys())
    vals = [max(nfa_dict[d], 1e-120) for d in ds]
    ds_n = [d / N for d in ds]

    ax.semilogy(ds_n, vals, lw=0.8, color=color, alpha=0.85)
    ax.axhline(1.0, color='k', ls='--', lw=1.1, label='ε = 1')

    for frac, lbl, c in KEY_FRACS:
        ax.axvline(frac, color=c, ls=':', lw=0.9, alpha=0.8)
        ax.text(frac + 0.005, 1e-100, lbl, fontsize=7.5, color=c, va='bottom',
                rotation=90, transform=ax.get_xaxis_transform())

    # annotation pic N/2
    d_n2 = N // 2
    if d_n2 in nfa_dict:
        v = nfa_dict[d_n2]
        ax.annotate(f"NFA(N/2) = {v:.1e}",
                    xy=(0.5, max(v, 1e-120)),
                    xytext=(0.62, max(v, 1e-120) * 1e8),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
                    fontsize=8, color=color, fontweight='bold')

    ax.set_title(label, fontsize=10)
    ax.set_xlabel("d / N", fontsize=10)
    ax.set_ylabel("NFA (échelle log)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, which='both', alpha=0.15)
    ax.set_xlim(0, 0.55)

plt.tight_layout()
out = "figures/compare_implementations.png"
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\n-> {out}")
