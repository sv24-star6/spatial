"""Build matched expression, H&E texture and pathology-labelled spot graphs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

POSITIVE = {"invasive cancer", "cancer in situ"}
NEGATIVE = {"connective tissue", "breast glands", "adipose tissue", "immune infiltrate"}
Image.MAX_IMAGE_PIXELS = 110_000_000


def embedding(image, xy, radius):
    x, y = np.rint(xy).astype(int)
    patch = image.crop((x-radius, y-radius, x+radius, y+radius)).resize((32, 32))
    rgb = np.asarray(patch, dtype=float) / 255
    grey = rgb.mean(axis=2)
    gy, gx = np.gradient(grey)
    magnitude = np.hypot(gy, gx)
    angle = np.arctan2(gy, gx) % np.pi
    hog = np.histogram(angle, bins=8, range=(0, np.pi), weights=magnitude)[0]
    return np.r_[rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1)),
                 np.quantile(rgb, [.1, .25, .5, .75, .9], axis=(0, 1)).ravel(),
                 np.quantile(magnitude, [.5, .8, .95]), hog / max(hog.sum(), 1e-9)]


def spot_key(x, y):
    return x.round().astype(int).astype(str) + "x" + y.round().astype(int).astype(str)


def section_inputs(data, annotation):
    section = annotation.name.split("_")[0]
    candidates = list((data / "ST-imgs" / section[0] / section).glob("*.jpg"))
    count_file = data / "ST-cnts" / f"{section}.tsv.gz"
    coords_file = data / "ST-spotfiles" / f"{section}_selection.tsv"
    if len(candidates) != 1 or not count_file.exists() or not coords_file.exists():
        return None
    count = pd.read_csv(count_file, sep="\t", index_col=0)
    labels = pd.read_csv(annotation, sep="\t").dropna(subset=["x", "y", "label"]).copy()
    labels.index = spot_key(labels.x, labels.y)
    coords = pd.read_csv(coords_file, sep="\t").dropna(subset=["x", "y", "pixel_x", "pixel_y"]).copy()
    coords.index = spot_key(coords.x, coords.y)
    if not (count.index.is_unique and labels.index.is_unique and coords.index.is_unique):
        raise ValueError(f"Duplicate spot keys in {section}.")
    meta = labels[["label"]].join(coords[["x", "y", "pixel_x", "pixel_y"]], how="inner")
    meta = meta.loc[meta.index.intersection(count.index)]
    meta = meta[meta.label.isin(POSITIVE | NEGATIVE)].sort_index()
    grid = meta[["x", "y"]].to_numpy()
    pixels = meta[["pixel_x", "pixel_y"]].to_numpy()
    # The median measured centre spacing sets a common native-pixel radius.
    spacing = np.median(cKDTree(pixels).query(pixels, k=2)[0][:, 1])
    radius = round(.33 * spacing)
    with Image.open(candidates[0]) as rgb:
        image = rgb.convert("RGB")
        size = np.array(image.size)
        if ((pixels < radius) | (pixels >= size - radius)).any():
            raise ValueError(f"A patch falls outside the raw image for {section}.")
        thumbnail = image.copy()
        thumbnail.thumbnail((420, 420))
        vectors = np.array([embedding(image, location, radius) for location in pixels])
        audit = {"section": section, "labelled_spots": len(meta),
                 "invasive_spots": meta.label.eq("invasive cancer").sum(),
                 "in_situ_spots": meta.label.eq("cancer in situ").sum(),
                 "negatives": meta.label.isin(NEGATIVE).sum(), "patch_radius_pixels": radius,
                 "image_width": image.width, "image_height": image.height,
                 "pale_patch_fraction": float((vectors[:, :3].mean(axis=1) > .90).mean())}
    x = count.loc[meta.index]
    values = np.log1p(x.div(x.sum(axis=1), axis=0) * 10000)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Zero library or non-finite expression in {section}.")
    return {"section": section, "patient": section[0], "x": values, "rgb": vectors,
            "xy": pixels / size, "grid": grid, "spot": meta.index.to_numpy(dtype=str),
            "annotation": meta.label.to_numpy(dtype=str), "audit": audit, "thumbnail": thumbnail}


def run(repo, output, audit_dir):
    data = repo / "data"
    raw = [section_inputs(data, path) for path in sorted((data/"ST-pat/lbl").glob("*.tsv"))]
    parts = [part for part in raw if part is not None]
    if len(parts) != 8:
        raise ValueError(f"Expected eight matched annotated sections, found {len(parts)}.")
    genes = sorted(set.intersection(*(set(p["x"].columns) for p in parts)))
    keys = {"sections": np.array([p["section"] for p in parts]),
            "patients": np.array([p["patient"] for p in parts]), "genes": np.array(genes)}
    for part in parts:
        for k in ("rgb", "xy", "grid", "annotation", "spot"):
            keys[f"{part['section']}_{k}"] = part[k]
        keys[f"{part['section']}_x"] = part["x"][genes].to_numpy(dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **keys)
    audit_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([part["audit"] for part in parts]).to_csv(audit_dir/"cohort_and_image_audit.csv", index=False,
                                                         float_format="%.8g")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5), layout="constrained")
    for ax, part in zip(axes.flat, parts):
        ax.imshow(part["thumbnail"], extent=(0,1,1,0))
        x, y = part["xy"].T
        ax.scatter(x, y, s=.7, c="#27ece6", alpha=.78)
        ax.set_title(part["section"])
        ax.axis("off")
    fig.suptitle("Unannotated H&E and registered expression spot centres")
    fig.savefig(audit_dir/"registered_her2_images.jpg", dpi=110, pil_kwargs={"quality": 82})
    plt.close(fig)
    print(pd.DataFrame([p["audit"] for p in parts]).to_string(index=False))
    print(f"{len(genes)} shared genes across eight sections", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_repository", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("--audit-dir", type=Path, default=Path(__file__).resolve().parents[1]/"results/transformer")
    a = p.parse_args()
    run(a.source_repository, a.features, a.audit_dir)
