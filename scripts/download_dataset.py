"""Telechargement parallele et reprenable du dataset CARE to Compare (Zenodo, version 6).

Zenodo limite fortement le debit d'une seule connexion (~50 Ko/s observes), on decoupe donc
le fichier en blocs telecharges en parallele avec des requetes HTTP Range. L'etat est
sauvegarde dans un fichier .state.json : relancer le script reprend la ou il s'est arrete.

Usage :
    python scripts/download_dataset.py            # telecharge dans data/raw/
    python scripts/download_dataset.py --workers 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

RECORD_ID = "15846963"  # version 6 (2025-07-09), labels corriges
URL = f"https://zenodo.org/api/records/{RECORD_ID}/files/CARE_To_Compare.zip/content"
SIZE = 5_503_439_673
MD5 = "2547b58c21ac8c242d13232860cf500c"
CHUNK = 16 * 1024 * 1024

ROOT = Path(__file__).resolve().parents[1]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "CARE_To_Compare.zip")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_suffix(".state.json")

    if out.exists() and not state_path.exists() and out.stat().st_size == SIZE:
        print("Fichier deja present, verification MD5...")
        ok = md5sum(out) == MD5
        print("MD5 OK" if ok else "MD5 INCORRECT")
        return 0 if ok else 1

    n_chunks = (SIZE + CHUNK - 1) // CHUNK
    done: set[int] = set()
    if state_path.exists() and out.exists():
        done = set(json.loads(state_path.read_text())["done"])
    else:
        with open(out, "wb") as f:  # pre-allocation
            f.truncate(SIZE)
        state_path.write_text(json.dumps({"done": []}))

    todo = [i for i in range(n_chunks) if i not in done]
    print(f"{len(done)}/{n_chunks} blocs deja telecharges, {len(todo)} restants, {args.workers} connexions")

    lock = threading.Lock()
    downloaded = [0]
    t0 = time.time()
    session = requests.Session()

    def fetch(idx: int) -> int:
        start = idx * CHUNK
        end = min(SIZE, start + CHUNK) - 1
        for attempt in range(20):
            try:
                r = session.get(URL, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=60)
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code}")
                buf = bytearray()
                for part in r.iter_content(256 * 1024):
                    buf.extend(part)
                    with lock:
                        downloaded[0] += len(part)
                if len(buf) != end - start + 1:
                    raise IOError(f"bloc {idx} incomplet ({len(buf)} octets)")
                with open(out, "r+b") as f:
                    f.seek(start)
                    f.write(buf)
                with lock:
                    done.add(idx)
                    state_path.write_text(json.dumps({"done": sorted(done)}))
                return idx
            except Exception as exc:  # reseau instable : on reessaie
                time.sleep(min(60, 2 ** attempt))
                last = exc
        raise RuntimeError(f"Echec du bloc {idx}: {last}")

    stop = threading.Event()

    def progress() -> None:
        while not stop.wait(15):
            with lock:
                n, d = len(done), downloaded[0]
            speed = d / max(1e-9, time.time() - t0)
            remaining = (n_chunks - n) * CHUNK / max(speed, 1)
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{n_chunks} blocs  {speed/1e6:.2f} Mo/s  "
                  f"reste ~{remaining/60:.0f} min", flush=True)

    threading.Thread(target=progress, daemon=True).start()
    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(fetch, i) for i in todo]
        for fut in as_completed(futures):
            fut.result()
    stop.set()

    print("Telechargement termine, verification MD5...")
    digest = md5sum(out)
    if digest != MD5:
        print(f"MD5 INCORRECT : {digest} (attendu {MD5})")
        return 1
    state_path.unlink(missing_ok=True)
    print(f"MD5 OK -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
