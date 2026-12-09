"""Check native DAPI registration and benchmark label-blind nuclear patch embeddings."""
import argparse
import re
from pathlib import Path
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "results/phase2"
MICRONS_PER_PIXEL = 0.325


def read_dapi(file):
    # The two deposited TIFFs are contiguous, uncompressed 8-bit scanlines.
    # Verify that storage layout before mapping pixel bytes.
    expected = {"Exp_PD9694a.tif": (27705, 34269), "Exp_PD9694c.tif": (31253, 21721)}
    if file.name not in expected or file.stat().st_size > 1_000_000_000:
        raise ValueError("Expected one of the two deposited DAPI files.")
    original_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 1_000_000_000
        tif = Image.open(file)
    finally:
        Image.MAX_IMAGE_PIXELS = original_limit
    with tif:
        if tif.size != expected[file.name]:
            raise ValueError("Unexpected DAPI dimensions.")
        width, height = tif.size
        tags = tif.tag_v2
        offsets = np.asarray(tags[273])
        counts = np.asarray(tags[279])
        if tif.mode != "L" or tags.get(274, 1) != 1 or tags[259] != 1:
            raise ValueError(f"Unexpected TIFF orientation or format in {file}")
        if len(offsets) != height or not (counts == width).all() or not (np.diff(offsets) == width).all():
            raise ValueError(f"Noncontiguous TIFF scanlines in {file}")
    return np.memmap(file, dtype=np.uint8, mode="r", offset=int(offsets[0]), shape=(height, width))


def polygons(file, shape):
    svg = ElementTree.parse(file).getroot()
    ox, oy, width, height = map(int, svg.attrib["viewBox"].split())
    if (ox, oy) != (0, 0) or (height, width) != shape:
        raise ValueError("SVG and TIFF coordinate frames differ.")
    result = {}
    for p in svg:
        coords = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", p.attrib["d"])
        result[p.attrib["id"].strip("_")] = np.asarray(coords, dtype=float).reshape(-1, 2)
    return result


def nuclei_for_polygon(xy, vertices):
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    boxes = (xy >= lower).all(axis=1) & (xy <= upper).all(axis=1)
    indices = np.flatnonzero(boxes)
    return indices[PolygonPath(vertices).contains_points(xy[indices])]


def orientation_audit(image, xy, section):
    rng = np.random.default_rng(147)
    xy = xy[rng.choice(len(xy), min(5000, len(xy)), replace=False)]
    height, width = image.shape
    uv = xy / np.array([width - 1, height - 1])
    rows = []
    for swap in (False, True):
        for flip_x in (False, True):
            for flip_y in (False, True):
                points = uv[:, ::-1].copy() if swap else uv.copy()
                points[:, 0] = 1 - points[:, 0] if flip_x else points[:, 0]
                points[:, 1] = 1 - points[:, 1] if flip_y else points[:, 1]
                x, y = (points * [width - 1, height - 1]).round().astype(int).T
                good = (x >= 12) & (x < width - 12) & (y >= 12) & (y < height - 12)
                x, y = x[good], y[good]
                core = np.mean([image[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
                ring = np.mean([image[y + dy, x + dx] for dy, dx in
                                [(0, -10), (0, 10), (-10, 0), (10, 0), (-7, -7),
                                 (-7, 7), (7, -7), (7, 7)]], axis=0)
                rows.append({"section": section, "swap_axes": swap, "flip_x": flip_x,
                             "flip_y": flip_y, "landmarks": len(x),
                             "mean_core_minus_ring": np.mean(core - ring),
                             "median_core_minus_ring": np.median(core - ring)})
    return pd.DataFrame(rows)


def patch_features(patch):
    patch = patch.astype(float) / 255
    gy, gx = np.gradient(gaussian_filter(patch, sigma=1))
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    hog = np.histogram(angle, bins=8, range=(0, np.pi), weights=magnitude)[0]
    hog /= max(hog.sum(), 1e-12)
    return np.r_[np.quantile(patch, [.1, .25, .5, .75, .9]), patch.std(),
                 np.quantile(magnitude, [.25, .5, .75, .9]), hog]


def embed(image, xy, region, region_id):
    ids = nuclei_for_polygon(xy, region)
    x, y = xy[ids].round().astype(int).T
    radius = 16
    height, width = image.shape
    valid = np.flatnonzero((x >= radius) & (x < width - radius) &
                           (y >= radius) & (y < height - radius))
    if not len(valid):
        raise ValueError(f"No usable patch landmarks in ROI {region_id}.")
    rng = np.random.default_rng(147)
    chosen = rng.choice(valid, min(48, len(valid)), replace=False)
    vectors = np.array([patch_features(image[y[i]-radius:y[i]+radius, x[i]-radius:x[i]+radius])
                        for i in chosen])
    return np.r_[np.median(vectors, axis=0), np.subtract(*np.percentile(vectors, [75, 25], axis=0))], len(ids)


def benchmark(regions, embeddings):
    joined = regions.merge(embeddings, on=["section", "region"], validate="one_to_one")
    if len(joined) != len(regions):
        raise ValueError("Missing region embeddings.")
    joined["log_nuclei"] = np.log1p(joined.n_nucl)
    expression = list(joined.filter(like="iss_"))
    dapi = list(joined.filter(like="dapi_"))
    geometry = ["x_relative", "y_relative", "area_relative", "log_nuclei"]
    features = {"Expression": expression, "Geometry": geometry, "DAPI texture": dapi,
                "DAPI + expression": dapi + expression,
                "Expression + geometry": expression + geometry,
                "DAPI + expression + geometry": dapi + expression + geometry}
    result = []
    for section in joined.section.unique():
        train = joined[joined.section.ne(section)]
        test = joined[joined.section.eq(section)]
        truth = test.histology.eq("Invasive")
        for title, cols in features.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            p = model.fit(train[cols], train.histology.eq("Invasive")).predict_proba(test[cols])[:, 1]
            result.append({"held_out_section": section, "model": title,
                           "auroc": roc_auc_score(truth, p),
                           "average_precision": average_precision_score(truth, p),
                           "regions": len(test)})
    return pd.DataFrame(result)


def run(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    regions = pd.read_csv(ROOT / "data/spatial_regions.csv", dtype={"region": str})
    rows, audits = [], []
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5), layout="constrained")
    for (section, local), ax_row in zip(regions.groupby("section"), axes):
        image = read_dapi(cache / f"Exp_{section}.tif")
        shapes = polygons(cache / f"Exp_{section}_path.svg", image.shape)
        xy = pd.read_csv(cache / f"{section}_expression_nuclei_annot.csv", usecols=["x", "y"]).to_numpy()
        xy = xy / MICRONS_PER_PIXEL
        audit = orientation_audit(image, xy, section)
        if audit.mean_core_minus_ring.idxmax() != 0 or audit.loc[0, "mean_core_minus_ring"] <= 0:
            raise ValueError(f"Native image orientation did not pass the landmark audit for {section}.")
        audits.append(audit)
        for region_id in local.region:
            vector, landmarks = embed(image, xy, shapes[region_id], region_id)
            rows.append({"section": section, "region": region_id, "landmarks_in_roi": landmarks,
                         **{f"dapi_{i:02d}": value for i, value in enumerate(vector)}})
        ax_row[0].imshow(image[::32, ::32], cmap="gray", origin="upper",
                         extent=(0, image.shape[1], image.shape[0], 0), vmin=0, vmax=120)
        for region_id in local.region:
            ax_row[0].add_patch(Polygon(shapes[region_id], facecolor="none", edgecolor="#ffb44b", lw=.45))
        ax_row[0].set_title(f"{section} · native view")
        for j, region_id in enumerate(local.region.iloc[[0, len(local)//2]], 1):
            v = shapes[region_id]
            x0, y0 = np.maximum(0, np.floor(v.min(axis=0) - 50)).astype(int)
            x1, y1 = np.minimum(image.shape[::-1], np.ceil(v.max(axis=0) + 50)).astype(int)
            ax_row[j].imshow(image[y0:y1:2, x0:x1:2], cmap="gray", origin="upper",
                             extent=(x0, x1, y1, y0), vmin=0, vmax=120)
            ax_row[j].add_patch(Polygon(v, facecolor="none", edgecolor="#ffb44b", lw=.8))
            in_roi = xy[nuclei_for_polygon(xy, v)]
            ax_row[j].scatter(*in_roi[::max(1, len(in_roi)//400)].T, s=.7, color="#55e7ee")
            ax_row[j].set_title(f"{section} · ROI {region_id}")
        for a in ax_row:
            a.set_axis_off()
    fig.suptitle("DAPI registration · regional outlines and nuclear landmarks")
    fig.savefig(output / "dapi_registration.jpg", dpi=130, pil_kwargs={"quality": 85})
    plt.close(fig)
    audits = pd.concat(audits, ignore_index=True)
    data = pd.DataFrame(rows)
    metrics = benchmark(regions, data)
    audits.to_csv(output / "dapi_orientation_audit.csv", index=False, float_format="%.7g")
    data.to_csv(output / "dapi_region_embeddings.csv", index=False, float_format="%.7g")
    metrics.to_csv(output / "dapi_multimodal_metrics.csv", index=False, float_format="%.7g")
    print(audits.to_string(index=False))
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=PHASE)
    args = cli.parse_args()
    run(args.cache, args.output)
