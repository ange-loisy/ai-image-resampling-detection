"""
Batch runner PRIORITE 1 — plan 2x2 : {reel, genere} x {PNG, JPEG}.
Compatible Synthbuster (Zenodo 10066460, genere lossless) + RAISE-1k (reel lossless).

These : "le VAE des latent diffusion models laisse une trace a N/2".
  - 1ere victoire (cas propre)   : genere-PNG vs reel-PNG  -> pic N/2 isole (VAE).
  - vraie question (in the wild) : genere-JPEG vs reel-JPEG -> l'exces VAE survit-il
                                   au peigne JPEG ? (comparaison d'amplitude amp_N2)

Tu fournis SEULEMENT des sources lossless (RAISE en reel, Synthbuster en genere).
Le script derive les variantes JPEG lui-meme (recompression QF) -> 4 categories :
    reel/PNG   reel/JPEG   genere/PNG   genere/JPEG

Structure attendue :
    <genere>/<modele>/img.png   (sous-dossiers = modeles -> boxplot par modele)
    <reel>/img.tif|png          (a plat ou en sous-dossiers)
Format reel auto-detecte (PIL) ; une source deja JPEG ne sera pas re-compressee.
Center-crop a --size (ne resample pas), --limit images par groupe.

Exemples :
    py batch_runner.py --genere synthbuster --reel raise1k --size 256 --limit 10
    py batch_runner.py --jpeg only --jpeg-qf 90        # uniquement la comparaison JPEG
"""
import argparse
import csv
import io
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from peak_features import image_features, center_crop

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
LOSSLESS = {"PNG", "TIFF", "BMP"}


def real_format(path):
    try:
        with Image.open(path) as im:
            fmt = (im.format or "?").upper()
    except Exception:
        return "?"
    if fmt in ("JPEG", "JPG", "MPO"):
        return "JPEG"
    return fmt


def jpeg_recompress(gray, qf):
    buf = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8)).save(buf, format="JPEG", quality=qf)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"))


def collect(root, class_name, limit):
    if not os.path.isdir(root):
        return []
    subdirs = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    jobs = []
    if subdirs:
        for sd in subdirs:
            p = os.path.join(root, sd)
            imgs = [os.path.join(p, n) for n in sorted(os.listdir(p))
                    if os.path.splitext(n)[1].lower() in EXTS]
            jobs += [(class_name, sd, x) for x in (imgs[:limit] if limit else imgs)]
    else:
        imgs = [os.path.join(root, n) for n in sorted(os.listdir(root))
                if os.path.splitext(n)[1].lower() in EXTS]
        jobs += [(class_name, class_name, x) for x in (imgs[:limit] if limit else imgs)]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reel", default="dataset_eval/reel")
    ap.add_argument("--genere", default="dataset_eval/genere")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--r", type=int, default=5)
    ap.add_argument("--limit", type=int, default=10, help="images par groupe/modele")
    ap.add_argument("--jpeg", choices=["none", "add", "only"], default="add",
                    help="add=PNG+JPEG (2x2), only=JPEG seul, none=source telle quelle")
    ap.add_argument("--jpeg-qf", type=int, default=90)
    ap.add_argument("--channel", choices=["L", "R", "G", "B", "RG", "RB", "GB"],
                    default="L", help="canal analysé : L=luminance, RG=R-G (diff Bayer)")
    ap.add_argument("--tag", default="", help="suffixe pour les fichiers de sortie (ex: div2k, raise_rg)")
    args = ap.parse_args()

    jobs = collect(args.reel, "reel", args.limit) + collect(args.genere, "genere", args.limit)
    if not jobs:
        print(f"Aucune image. --reel={args.reel} --genere={args.genere}")
        print("Synthbuster -> --genere <dossier> (sous-dossiers = modeles)")
        print("RAISE-1k    -> --reel <dossier TIFF/PNG non compresses>")
        return

    def variants(gray, src_fmt):
        """Retourne [(bucket, image), ...] selon --jpeg."""
        asis = ("PNG" if src_fmt in LOSSLESS else "JPEG", gray)
        jv = None if src_fmt == "JPEG" else ("JPEG", jpeg_recompress(gray, args.jpeg_qf))
        if args.jpeg == "none":
            return [asis]
        if args.jpeg == "only":
            return [jv] if jv else [asis]
        return [asis] + ([jv] if jv else [])  # add

    rows = []
    t0 = time.perf_counter()
    def load_channel(path, channel, size):
        im = Image.open(path).convert("RGB")
        arr = np.array(im, dtype=np.float32)
        if channel == "L":
            ch = np.array(im.convert("L"), dtype=np.float32)
        elif channel in ("R", "G", "B"):
            ch = arr[:, :, {"R": 0, "G": 1, "B": 2}[channel]]
        else:  # diff: RG, RB, GB
            c1, c2 = {"RG": (0,1), "RB": (0,2), "GB": (1,2)}[channel]
            diff = arr[:, :, c1].astype(np.float32) - arr[:, :, c2].astype(np.float32)
            ch = diff + 128.0  # recentre en uint8
        return center_crop(np.clip(ch, 0, 255).astype(np.uint8), size)

    for cls, grp, path in jobs:
        try:
            g = load_channel(path, args.channel, args.size)
            src_fmt = real_format(path)
        except Exception as e:
            print(f"  [skip] {path} : {e}")
            continue
        for bucket, img in variants(g, src_fmt):
            try:
                f = image_features(img, r=args.r)
            except Exception as e:
                print(f"  [skip-feat] {path} ({bucket}) : {e}")
                continue
            rows.append({
                "classe": cls, "groupe": grp, "bucket": bucket, "format_src": src_fmt,
                "fichier": os.path.basename(path), "N": f["N"],
                "amp_N2": round(f["amp_N2"], 4), "nfa_N2": f["nfa_N2"],
                "excess_lognfa": round(f["excess_lognfa"], 1),
                "amp_excess": round(f["amp_excess"], 4), "isolation": int(f["isolation"]),
            })
        if len(rows) % 10 == 0 and rows:
            print(f"  {len(rows)} lignes ... {cls}/{grp}")

    if not rows:
        print("Aucune image exploitable."); return
    tag = f"_{args.tag}" if args.tag else ""
    csv_path = f"eval_features{tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def med(sel, key="amp_N2"):
        v = [r[key] for r in rows if sel(r)]
        return np.median(v) if v else float("nan")

    # ---- la comparaison qui compte ----
    print(f"\n{'='*64}\nmediane amp_N2 (2x2) :")
    print(f"  {'':<10}{'PNG':>10}{'JPEG':>10}")
    for cls in ("reel", "genere"):
        print(f"  {cls:<10}"
              f"{med(lambda r,c=cls: r['classe']==c and r['bucket']=='PNG'):>10.3f}"
              f"{med(lambda r,c=cls: r['classe']==c and r['bucket']=='JPEG'):>10.3f}")
    gap_png = med(lambda r: r['classe']=='genere' and r['bucket']=='PNG') - \
              med(lambda r: r['classe']=='reel' and r['bucket']=='PNG')
    gap_jpg = med(lambda r: r['classe']=='genere' and r['bucket']=='JPEG') - \
              med(lambda r: r['classe']=='reel' and r['bucket']=='JPEG')
    print(f"\n  ecart genere-reel  PNG : {gap_png:+.3f}   JPEG : {gap_jpg:+.3f}")
    print("  (JPEG > 0 = l'exces VAE survit au confond JPEG)")

    # ---- figure 2x2 : amp_N2 par (classe x bucket) ----
    order = [("reel", "PNG"), ("genere", "PNG"), ("reel", "JPEG"), ("genere", "JPEG")]
    data, labels, colors = [], [], []
    for cls, bk in order:
        v = [r["amp_N2"] for r in rows if r["classe"] == cls and r["bucket"] == bk]
        if v:
            data.append(v); labels.append(f"{cls}\n{bk}\n(n={len(v)})")
            colors.append("#7ec8e3" if cls == "reel" else "#e3a07e")
    plt.figure(figsize=(9, 5))
    bp = plt.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
    plt.ylabel("amp_N2"); plt.title("Amplitude rho a N/2 — 2x2 (bleu=reel, orange=genere)")
    plt.grid(axis="y", alpha=0.3); plt.tight_layout(); plt.savefig(f"figures/eval_2x2{tag}.png", dpi=150)

    # ---- boxplot amp_N2 par modele (genere) + reel, separe PNG/JPEG ----
    groups = {}
    for r in rows:
        groups.setdefault((r["classe"], r["groupe"], r["bucket"]), []).append(r)
    keys = sorted(groups, key=lambda k: (k[2], k[0], k[1]))
    if len(keys) > 1:
        plt.figure(figsize=(max(9, 0.9 * len(keys)), 5))
        bp = plt.boxplot([[x["amp_N2"] for x in groups[k]] for k in keys],
                         tick_labels=[f"{g}\n{b}" for (c, g, b) in keys],
                         showmeans=True, patch_artist=True)
        for patch, (c, _, _) in zip(bp["boxes"], keys):
            patch.set_facecolor("#7ec8e3" if c == "reel" else "#e3a07e")
        plt.ylabel("amp_N2"); plt.title("amp_N2 par modele x format (bleu=reel, orange=genere)")
        plt.xticks(rotation=45, ha="right"); plt.grid(axis="y", alpha=0.3)
        plt.tight_layout(); plt.savefig(f"figures/eval_per_model{tag}.png", dpi=150)
        print(f"-> eval_per_model{tag}.png")

    print(f"\n{len(rows)} lignes en {time.perf_counter()-t0:.1f}s")
    print("-> eval_features.csv + eval_2x2.png")


if __name__ == "__main__":
    main()
