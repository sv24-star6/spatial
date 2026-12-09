"""Fetch the exact public inputs used by the spatial integration analyses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("source_manifest.json")
ATLAS = "Wu_etal_2021_BRCA_scRNASeq"
ATLAS_MEMBERS = ("count_matrix_sparse.mtx", "count_matrix_genes.tsv",
                 "count_matrix_barcodes.tsv", "metadata.csv")


def fetch(asset, cache):
    path = cache / asset["file"]
    if path.exists():
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() == asset["sha256"]:
                return path
        raise ValueError(f"Existing cached file has a different checksum: {path}")
    work = path.with_name(path.name + ".part")
    try:
        with urlopen(asset["url"], timeout=120) as response, work.open("wb") as output:
            shutil.copyfileobj(response, output, 1024 * 1024)
        with work.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
                raise ValueError(f"Downloaded checksum differs for {path}")
        work.replace(path)
    finally:
        work.unlink(missing_ok=True)
    return path


def extract_atlas(archive, cache):
    folder = cache / ATLAS
    folder.mkdir(exist_ok=True)
    with tarfile.open(archive, mode="r|gz") as tar:
        count = 0
        for member in tar:
            basename = member.name.removeprefix(f"{ATLAS}/")
            if basename not in ATLAS_MEMBERS or not member.isfile():
                continue
            destination = folder / basename
            if not destination.exists() or destination.stat().st_size != member.size:
                with tar.extractfile(member) as source, destination.open("wb") as file:
                    shutil.copyfileobj(source, file, 1024 * 1024)
            count += 1
        if count != len(ATLAS_MEMBERS):
            raise ValueError("Unexpected atlas archive contents.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--group", choices=["all", "image", "atlas", "clones"], default="all")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    assets = [asset for asset in json.loads(MANIFEST.read_text())
              if args.group == "all" or args.group in asset["groups"]]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for path in workers.map(lambda asset: fetch(asset, args.cache), assets):
            print(path, flush=True)
    archive = args.cache / "atlas.tar.gz"
    if args.group in {"all", "atlas"}:
        extract_atlas(archive, args.cache)
