"""Run spatial pathology audits from a generic CSV or either published demo."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import sklearn

from .core import COORDS, KEYS, alignment, run_benchmark
from .report import make_report, review_examples

ROOT = Path(__file__).resolve().parents[1]


def her2(source, endpoint):
    from transformer.prepare import section_inputs

    root = source / "data"
    parts, images = [], {}
    for annotation in sorted((root / "ST-pat" / "lbl").glob("*.tsv")):
        section = annotation.name.split("_")[0]
        if endpoint == "invasion" and section not in {"A1", "G2", "H1"}:
            continue
        part = section_inputs(root, annotation)
        if part is None:
            continue
        inv = part["annotation"] == "invasive cancer"
        insitu = part["annotation"] == "cancer in situ"
        keep = (inv | insitu) if endpoint == "invasion" else np.ones(len(inv), dtype=bool)
        label = inv if endpoint == "invasion" else inv | insitu
        audit = part["audit"]
        x, y = (part["xy"] * [audit["image_width"], audit["image_height"]]).T
        core = pd.DataFrame({"patient": part["patient"], "section": section, "spot": part["spot"],
                             "x": x, "y": y, "label": label.astype(int),
                             "geom_x_relative": part["xy"][:, 0], "geom_y_relative": part["xy"][:, 1]})
        img = pd.DataFrame(part["rgb"], columns=[f"img_{i:02}" for i in range(part["rgb"].shape[1])])
        expr = part["x"].reset_index(drop=True).astype("float32").add_prefix("expr_")
        parts.append(pd.concat([core, img, expr], axis=1).loc[keep])
        images[section], = (root / "ST-imgs" / section[0] / section).glob("*.jpg")
    expected = 3 if endpoint == "invasion" else 8
    if len(parts) != expected:
        raise ValueError(f"Expected {expected} matched public sections. Check the HER2ST checkout.")
    return pd.concat(parts, join="inner", ignore_index=True), images


def bassis():
    data = pd.read_csv(ROOT / "data/spatial_regions.csv", dtype={"region": str})
    emb = pd.read_csv(ROOT / "results/phase2/dapi_region_embeddings.csv", dtype={"region": str})
    data = data.merge(emb, on=["section", "region"], validate="one_to_one")
    return data.rename(columns={"region": "spot", "area_relative": "geom_area", "n_nucl": "geom_nuclei",
                                **{c: "expr_" + c[4:] for c in data if c.startswith("iss_")},
                                **{c: "img_" + c[5:] for c in data if c.startswith("dapi_")}}).assign(
        patient="PD9694", label=data.histology.eq("Invasive").astype(int))


def images_from_manifest(path):
    if path is None:
        return {}
    table = pd.read_csv(path, dtype=str)
    if not {"section", "image"}.issubset(table) or table.section.duplicated().any():
        raise ValueError("The image manifest needs one section,image row per image.")
    return {row.section: path.parent / row.image for row in table.itertuples()}


def sha(path):
    if path is None:
        return None
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="CSV of precomputed expression, image and geometry features")
    source.add_argument("--her2", type=Path, help="Checkout of the public almaan/her2st repository")
    source.add_argument("--bassis", action="store_true", help="Use the deposited one-patient DAPI pilot tables")
    p.add_argument("--endpoint", choices=["carcinoma", "invasion"], help="HER2 endpoint, defaults to carcinoma")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["patient", "section"], default="patient")
    p.add_argument("--images", type=Path, help="CSV with section and image columns, paths relative to manifest")
    p.add_argument("--landmarks", type=Path, help="CSV with spot keys and independently checked reference pixels")
    p.add_argument("--landmark-tolerance", type=float, default=12)
    p.add_argument("--sensitivity", nargs="+", default=None, metavar="GEOM_COLUMN")
    p.add_argument("--max-features", type=int, default=64, help="Feature cap per modality before joint modelling")
    p.add_argument("--neighbors", type=int, default=6)
    p.add_argument("--seed", type=int, default=1409)
    p.add_argument("--review-limit", type=int, default=8)
    args = p.parse_args()
    if args.neighbors < 1 or args.max_features < 1 or args.landmark_tolerance <= 0 or args.review_limit < 0:
        p.error("Neighbors, feature cap and landmark tolerance must be positive. Review limit can be zero.")
    if args.endpoint and not args.her2:
        p.error("--endpoint requires --her2.")
    if args.bassis and args.split != "section":
        p.error("BaSISS has one patient. Choose --split section for the pilot.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("--output must be a new or empty directory.")
    images, sizes = {}, {}
    endpoint = args.endpoint or "carcinoma"
    if args.her2:
        Image.MAX_IMAGE_PIXELS = 110_000_000
        data, images = her2(args.her2, endpoint)
        title = "HER2ST · carcinoma versus other tissue" if endpoint == "carcinoma" else "HER2ST · invasive versus in situ"
    elif args.bassis:
        data = bassis()
        sizes = {section: (g.width.iloc[0], g.height.iloc[0]) for section, g in data.groupby("section")}
        title = "BaSISS · invasive versus in situ"
    else:
        data = pd.read_csv(args.input, dtype={k: str for k in KEYS})
        title = "Spatial pathology benchmark"
    images.update(images_from_manifest(args.images))
    for section, image in images.items():
        with Image.open(image) as im:
            sizes[section] = im.size
    missing = {*KEYS, *COORDS, "label"} - set(data)
    if missing:
        p.error(f"Missing required columns: {sorted(missing)}")
    data[COORDS] = data[COORDS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data[COORDS]).all().all():
        p.error("Coordinates must be finite image pixels.")
    data = data.sort_values(KEYS).reset_index(drop=True)
    landmarks = pd.read_csv(args.landmarks, dtype={k: str for k in KEYS}) if args.landmarks else None
    sensitivity = args.sensitivity if args.sensitivity is not None else (["geom_area", "geom_nuclei"] if args.bassis else [])
    audit = alignment(data, sizes, landmarks, args.landmark_tolerance)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "alignment.csv").open("x") as artifact:
        audit.to_csv(artifact, index=False)
    if audit.status.eq("flag").any():
        raise ValueError("Alignment flagged. See alignment.csv. Correct the coordinates before fitting.")
    metrics, pred, folds = run_benchmark(data, args.split, args.seed, args.neighbors, args.max_features, sensitivity)
    metrics.to_csv(args.output / "metrics.csv", index=False, float_format="%.7g")
    pred.to_csv(args.output / "predictions.csv", index=False, float_format="%.7g")
    settings = {"source": "HER2ST" if args.her2 else "BaSISS" if args.bassis else "CSV",
                "endpoint": endpoint if args.her2 else None, "input_sha256": sha(args.input),
                "image_manifest_sha256": sha(args.images), "landmarks_sha256": sha(args.landmarks),
                "split": args.split, "neighbors": args.neighbors, "seed": args.seed,
                "max_features": args.max_features, "landmark_tolerance": args.landmark_tolerance,
                "sensitivity": sensitivity, "review_limit": args.review_limit, "folds": folds,
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "pandas": pd.__version__, "scikit_learn": sklearn.__version__}}
    (args.output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    make_report(args.output, metrics, audit, review_examples(pred, images, args.review_limit),
                args.split, title, sensitivity)
    print(f"{len(data)} spots · {data.patient.nunique()} patients · {len(folds)} held-out folds")
    print(args.output / "report.html")


if __name__ == "__main__":
    main()
