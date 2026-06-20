# Telecharge les TIFF RAISE-1k apparies a Synthbuster : les noms de fichiers Synthbuster
# sont les IDs RAISE, les TIFF sont sur http://193.205.194.113/RAISE/TIFF/<id>.TIF.
# Reprend les telechargements deja faits. Ex: py scripts/download_raise1k.py --limit 50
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
