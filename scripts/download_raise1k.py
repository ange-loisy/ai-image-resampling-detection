"""
Téléchargement des images RAISE-1k appariées aux images Synthbuster.

Les noms de fichiers Synthbuster (ex: r000da54ft.png) sont directement
les IDs RAISE-1k. Les TIFFs sont accessibles à :
    http://193.205.194.113/RAISE/TIFF/<id>.TIF

Ce script collecte tous les IDs uniques présents dans --genere,
télécharge les TIFFs correspondants dans --out, en sautant les fichiers
déjà présents (reprise possible).

Usage :
    python download_raise1k.py
    python download_raise1k.py --genere dataset_eval/genere --out dataset_eval/raise1k
    python download_raise1k.py --limit 50   # pour un test rapide
"""
import argparse
import os
import time
import urllib.request

BASE_URL = "http://193.205.194.113/RAISE/TIFF/{id}.TIF"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_ids(genere_root):
    ids = set()
    for dirpath, _, files in os.walk(genere_root):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in EXTS:
                ids.add(stem)
    return sorted(ids)


def download(ids, out_dir, limit=None):
    os.makedirs(out_dir, exist_ok=True)
    targets = ids[:limit] if limit else ids
    total = len(targets)
    ok, skip, fail = 0, 0, 0

    for i, rid in enumerate(targets, 1):
        dest = os.path.join(out_dir, f"{rid}.TIF")
        if os.path.exists(dest):
            print(f"  [{i}/{total}] skip (déjà présent) : {rid}")
            skip += 1
            continue

        url = BASE_URL.format(id=rid)
        try:
            t0 = time.perf_counter()
            urllib.request.urlretrieve(url, dest)
            size_mb = os.path.getsize(dest) / 1e6
            print(f"  [{i}/{total}] ok  {rid}  ({size_mb:.1f} Mo, {time.perf_counter()-t0:.1f}s)")
            ok += 1
        except Exception as e:
            print(f"  [{i}/{total}] ERREUR {rid} : {e}")
            if os.path.exists(dest):
                os.remove(dest)
            fail += 1

    print(f"\n{'='*60}")
    print(f"Téléchargés : {ok}  |  Déjà présents : {skip}  |  Erreurs : {fail}")
    print(f"Dossier : {out_dir}")
    print(f"\nPour lancer l'évaluation 2x2 :")
    print(f"  python batch_runner.py --reel {out_dir} --genere dataset_eval/genere --limit {len(targets)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genere", default="dataset_eval/genere")
    ap.add_argument("--out", default="dataset_eval/raise1k")
    ap.add_argument("--limit", type=int, default=None, help="Limiter à N images (test rapide)")
    args = ap.parse_args()

    ids = collect_ids(args.genere)
    print(f"{len(ids)} IDs Synthbuster uniques trouvés dans {args.genere}")
    if args.limit:
        print(f"Limite : {args.limit} images")
    print(f"Destination : {args.out}\n")

    download(ids, args.out, args.limit)


if __name__ == "__main__":
    main()
