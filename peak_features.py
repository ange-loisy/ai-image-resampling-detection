"""
Feature extractor anti-confound pour la these "pic N/2 = VAE".

Probleme : N/2 = 4*(N/8) est une harmonique du peigne JPEG. Le NFA brut a N/2
ne suffit donc pas (une image JPEG non resamplee y fait deja un pic profond),
et le NFA est en plus une significativite qui SATURE et depend de la taille.

On extrait des features qui restent valides malgre le confound JPEG :

  amp_N2        : amplitude de correlation BRUTE a N/2 (moyenne des |rho| sur les
                  patches). Grandeur continue, non saturee -> bonne pour comparer
                  des "intensites".
  nfa_N2        : NFA a N/2 (significativite ; sature, size-dependent).
  excess_lognfa : profondeur(N/2) au-dessus du peigne JPEG, en ordres de grandeur.
                  baseline = moyenne log10(NFA) a N/8 et 3N/8 (pures harmoniques
                  JPEG, hors puissances de 2 -> pas de VAE attendu la).
                  > 0  => N/2 decroche au-dessus de ce que le JPEG seul produit.
  amp_excess    : amp_N2 - moyenne(amp_N8, amp_3N8). Version amplitude de l'exces.
  isolation     : N/2 significatif ALORS QUE N/8 et 3N/8 ne le sont pas
                  => source periode-2 (VAE) sans peigne JPEG = cas le plus propre.

Optimisation batch : on ne balaie PAS tous les d. On evalue uniquement aux
positions du peigne {N/8, N/4, 3N/8, N/2}, donc cout ~ rank_transform seul.
"""
import math
import os
import numpy as np
from PIL import Image

from pipeline import rank_transform, spectrum, pcc, nfa

_MOUTON = next((p for p in ("dataset/mouton_png.png", "repo/dataset/mouton_png.png")
                if os.path.exists(p)), "dataset/mouton_png.png")

COMB = {"N/8": 1 / 8, "N/4": 1 / 4, "3N/8": 3 / 8, "N/2": 1 / 2}
BASELINE_KEYS = ("N/8", "3N/8")   # pures harmoniques JPEG, pas de VAE puissance-2


def _log10(x):
    return math.log10(max(x, 1e-300))


def correlations_at_d(S, N1, N2, ph, pw, d, r, axis):
    """(k, amplitude_moyenne) au decalage d sur un axe. amplitude = mean|rho|."""
    St = np.tile(S, (2, 1)) if axis == "vertical" else np.tile(S, (1, 2))
    k = 0
    amps = []
    for i in range(0, N1 - ph + 1, ph):
        for j in range(0, N2 - pw + 1, pw):
            Pi = S[i:i + ph, j:j + pw]
            if axis == "vertical":
                Qd = St[i + d:i + d + ph, j:j + pw]
                left = [pcc(Pi, St[i + d - dl:i + d - dl + ph, j:j + pw]) for dl in range(1, r + 1)]
                right = [pcc(Pi, St[i + d + dl:i + d + dl + ph, j:j + pw]) for dl in range(1, r + 1)]
            else:
                Qd = St[i:i + ph, j + d:j + d + pw]
                left = [pcc(Pi, St[i:i + ph, j + d - dl:j + d - dl + pw]) for dl in range(1, r + 1)]
                right = [pcc(Pi, St[i:i + ph, j + d + dl:j + d + dl + pw]) for dl in range(1, r + 1)]
            rho = pcc(Pi, Qd)
            amps.append(rho)
            if rho > max(left) and rho > max(right):
                k += 1
    return k, float(np.mean(amps)) if amps else 0.0


def image_features(img, r=5, w=7):
    """Calcule les features anti-confound sur une image (2D grayscale)."""
    N1, N2 = img.shape
    ph, pw = N1 // 10, N2 // 10
    res = rank_transform(img, w)
    S = spectrum(res)
    n_patches = ((N1 - ph) // ph + 1) * ((N2 - pw) // pw + 1)

    per = {}
    for name, frac in COMB.items():
        dv, dh = round(N1 * frac), round(N2 * frac)
        kv, av = correlations_at_d(S, N1, N2, ph, pw, dv, r, "vertical")
        kh, ah = correlations_at_d(S, N1, N2, ph, pw, dh, r, "horizontal")
        nfa_v = nfa(kv, n_patches, r, N1 - 2 * r)
        nfa_h = nfa(kh, n_patches, r, N2 - 2 * r)
        per[name] = {
            "nfa": max(nfa_v, nfa_h),        # cross-validation conservatrice
            "amp": 0.5 * (av + ah),
        }

    base_lognfa = np.mean([_log10(per[k]["nfa"]) for k in BASELINE_KEYS])
    base_amp = np.mean([per[k]["amp"] for k in BASELINE_KEYS])
    n2 = per["N/2"]
    isolation = (n2["nfa"] < 1.0) and all(per[k]["nfa"] > 1.0 for k in BASELINE_KEYS)

    return {
        "N": N1,
        "amp_N2": n2["amp"],
        "nfa_N2": n2["nfa"],
        "lognfa_N2": _log10(n2["nfa"]),
        "excess_lognfa": base_lognfa - _log10(n2["nfa"]),  # >0 : N/2 sous le peigne
        "amp_excess": n2["amp"] - base_amp,
        "isolation": isolation,
        "per_comb": per,
    }


def center_crop(gray, size):
    h, w = gray.shape
    if h < size or w < size:
        return gray
    t, l = (h - size) // 2, (w - size) // 2
    return gray[t:t + size, l:l + size]


def load_gray(path, crop=None):
    g = np.array(Image.open(path).convert("L"))
    return center_crop(g, crop) if crop else g


def print_table(named_feats):
    hdr = (f"{'cas':<26}{'amp_N2':>9}{'nfa_N2':>10}{'excess(o)':>10}"
           f"{'amp_exc':>9}{'isol':>6}")
    print(hdr); print("-" * len(hdr))
    for name, f in named_feats:
        print(f"{name:<26}{f['amp_N2']:>9.3f}{f['nfa_N2']:>10.1e}"
              f"{f['excess_lognfa']:>10.1f}{f['amp_excess']:>9.3f}"
              f"{('OUI' if f['isolation'] else 'non'):>6}")


# ----- validation sur cas controles (memes que jpeg_vae_confound.py) -----
if __name__ == "__main__":
    import io
    import time

    def crop(size):
        return load_gray(_MOUTON, crop=size)

    def jpeg(arr, q=90):
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8)).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.array(Image.open(buf).convert("L"))

    def resize(arr, s):
        n = int(round(arr.shape[0] * s))
        return np.array(Image.fromarray(arr.astype(np.uint8)).resize((n, n), Image.BICUBIC))

    b = crop(192)
    cases = [
        ("A. clean PNG (naturelle)", b),
        ("B. JPEG seul", jpeg(b, 90)),
        ("C. x2 PNG (VAE-like)", resize(crop(192), 2.0)),
        ("D. x2 + JPEG", jpeg(resize(crop(192), 2.0), 90)),
        ("E. resize1.3 -> JPEG", jpeg(resize(b, 1.3), 90)),
        ("F. JPEG -> resize1.3", resize(jpeg(b, 90), 1.3)),
    ]
    t0 = time.perf_counter()
    feats = [(name, image_features(img, r=5)) for name, img in cases]
    print_table(feats)
    print(f"\n{time.perf_counter() - t0:.1f}s")
    print("\nLecture :")
    print("  C (VAE PNG) : isolation=OUI, amp_N2 et excess tres hauts -> signature propre")
    print("  B (JPEG)    : isolation=non (peigne complet), excess plus faible")
    print("  D (VAE+JPEG): isolation=non mais excess/amp_N2 > B -> exces VAE detectable")
