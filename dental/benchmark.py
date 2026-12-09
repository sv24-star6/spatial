"""Run a DENTEX dental adaptation using the spatial audit graph helper."""
import argparse
import base64
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spatial_audit.core import graph_features

FILES = {
    "validation_data.zip": "6370bb4f1024bd610cde13242a465cb2eff195fc02f56ac22126555e7edc7bc3",
    "validation_triple.json": "d058afd35d2849923c7c045e61fd3e05d231dcf74d55009993fff88bd9b6f5a2",
}
SEED = 413
SOURCE = "https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/"


def verify(path):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"File checksum differs from the benchmark source: {path}")


def bounds(box, size, scale):
    x, y, w, h = box
    xm, ym = x + w / 2, y + h / 2
    return (max(0, int(xm - scale * w / 2)), max(0, int(ym - scale * h / 2)),
            min(size[0], int(np.ceil(xm + scale * w / 2))),
            min(size[1], int(np.ceil(ym + scale * h / 2))))


def texture(image, box):
    patch = np.array(image.crop(bounds(box, image.size, 1.15)).resize((48, 48)), dtype=float) / 255
    gy, gx = np.gradient(patch)
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx) % np.pi
    hog = np.histogram(angle, bins=8, range=(0, np.pi), weights=mag)[0]
    blocks = patch.reshape(3, 16, 3, 16).mean(axis=(1, 3))
    return np.r_[np.quantile(patch, [.1,.25,.5,.75,.9]), patch.std(),
                 np.quantile(mag, [.25,.5,.75,.9]), hog / max(hog.sum(), 1e-10), blocks.ravel()]


def load(cache):
    for name in FILES:
        verify(cache / name)
    doc = json.loads((cache / "validation_triple.json").read_text())
    labels = {i["id"]: i["name"] for i in doc["categories_3"]}
    rows, features, raw, audit = [], [], {}, []
    with ZipFile(cache / "validation_data.zip") as archive:
        members = {Path(n).name: n for n in archive.namelist() if n.endswith(".png") and "/." not in n}
        for im in doc["images"]:
            name = im["file_name"]
            pixels = archive.read(members[name])
            with Image.open(BytesIO(pixels)) as source:
                image = source.convert("L")
            if image.size != (im["width"], im["height"]):
                raise ValueError(f"Image metadata dimensions disagree: {name}")
            group = sha256(np.asarray(image).tobytes()).hexdigest()
            raw[name] = pixels
            width, height = image.size
            count = 0
            for mark in doc["annotations"]:
                if mark["image_id"] != im["id"]:
                    continue
                x, y, w, h = mark["bbox"]
                if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > width or y+h > height:
                    raise ValueError(f"An annotation falls outside the image: {mark['id']}")
                rows.append({"section": name, "image_group": group, "box_id": mark["id"],
                             "x": x+w/2, "y": y+h/2, "box_x": x, "box_y": y,
                             "box_w": w, "box_h": h, "reference": labels[mark["category_id_3"]],
                             "geom_x": (x+w/2)/width, "geom_y": (y+h/2)/height,
                             "geom_w": w/width, "geom_h": h/height})
                features.append(texture(image, [x,y,w,h]))
                count += 1
            audit.append({"file_name": name, "width": width, "height": height,
                          "in_bounds_boxes": count, "pixel_hash": group})
    return pd.DataFrame(rows), np.asarray(features), raw, pd.DataFrame(audit)


def benchmark(data, features):
    eligible = data.reference.isin(["Caries", "Deep Caries"]).to_numpy()
    ids = np.flatnonzero(eligible)
    truth = data.reference.eq("Deep Caries").to_numpy(dtype=int)
    geometry = data[["geom_x", "geom_y", "geom_w", "geom_h"]].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    predictions, foldmap = [], []
    for fold, (tr, te) in enumerate(splitter.split(ids, truth[ids], data.image_group.iloc[ids]), 1):
        train, test = ids[tr], ids[te]
        group_train = set(data.image_group.iloc[train])
        group_test = set(data.image_group.iloc[test])
        if group_train & group_test:
            raise ValueError("Duplicate image group split across folds")
        models = {
            "Geometry": (geometry[train], geometry[test]),
            "Local image texture": (features[train], features[test]),
            "Image + geometry": (np.c_[features[train], geometry[train]], np.c_[features[test], geometry[test]]),
        }
        for shuffled in (False, True):
            arrays = []
            for sample, mask in [(train, group_train), (test, group_test)]:
                i = np.flatnonzero(data.image_group.isin(mask))
                pooled = graph_features(data.iloc[i], features[i], 3, SEED + fold, shuffled)
                arrays.append(pooled[np.searchsorted(i, sample)])
            models["Image + shuffled context" if shuffled else "Image + spatial context"] = arrays
        for name, (x, x_test) in models.items():
            lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
            prob = lr.fit(x, truth[train]).predict_proba(x_test)[:, 1]
            frame = data.iloc[test].drop(columns="image_group").copy()
            frame = frame.assign(fold=fold, label=truth[test], model=name, probability=prob)
            predictions.append(frame)
        foldmap.extend({"fold": fold, "image": i} for i in sorted(set(data.section.iloc[test])))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(foldmap)


def metrics(predictions):
    rows = []
    for model, frame in predictions.groupby("model", sort=False):
        rng = np.random.default_rng(SEED)
        frame = frame.reset_index(drop=True)
        label, probability = frame.label.to_numpy(), frame.probability.to_numpy()
        image_rows = list(frame.groupby("section").indices.values())
        samples = []
        for _ in range(1000):
            selection = np.concatenate([image_rows[i] for i in rng.integers(len(image_rows), size=len(image_rows))])
            if len(set(label[selection])) > 1:
                samples.append(roc_auc_score(label[selection], probability[selection]))
        lower, upper = np.quantile(samples, [.025, .975])
        rows.append({"model": model, "boxes": len(frame), "images": frame.section.nunique(),
                     "auroc": roc_auc_score(label, probability), "auroc_boot_p025": lower,
                     "auroc_boot_p975": upper, "average_precision": average_precision_score(label, probability),
                     "balanced_accuracy_at_half": balanced_accuracy_score(label, probability >= .5)})
    return pd.DataFrame(rows)


def jpg(image, crop, maximum):
    canvas = image.crop(crop) if crop else image.copy()
    canvas.thumbnail(maximum)
    buffer = BytesIO()
    canvas.save(buffer, "JPEG", quality=84)
    return base64.b64encode(buffer.getvalue()).decode()


def review_set(predictions, raw):
    target = predictions[predictions.model.eq("Image + spatial context")].copy()
    target["disagreement"] = target.label.ne(target.probability.ge(.5))
    target["confidence"] = abs(target.probability - .5)
    selected, used = [], set()
    for disagree, label in [(True, 0), (True, 1), (False, 0), (False, 1)]:
        pool = target[target.disagreement.eq(disagree) & target.label.eq(label)].sort_values(
            ["confidence", "section", "box_id"], ascending=[False, True, True])
        ready = pool[~pool.section.isin(used)].drop_duplicates("section").head(2)
        if len(ready) != 2:
            raise ValueError("The intended four balanced review strata cannot be filled.")
        used.update(ready.section)
        selected.extend(ready.itertuples())
    rng = np.random.default_rng(SEED)
    controls, cards = [], []
    for c, i in enumerate(rng.permutation(len(selected)), 1):
        row = selected[i]
        case = f"D{c:02}"
        with Image.open(BytesIO(raw[row.section])) as im:
            image = im.convert("RGB")
        x,y,w,h = row.box_x,row.box_y,row.box_w,row.box_h
        crop = bounds((x,y,w,h), image.size, 2.6)
        context = image.copy()
        ImageDraw.Draw(context).rectangle((x,y,x+w,y+h), outline=(26,227,199), width=13)
        cards.append({"case": case, "detail": jpg(image, crop, (640,520)),
                      "context": jpg(context, None, (1050,500))})
        controls.append({"case": case, "image": row.section, "box": row.box_id,
                         "published_label": row.reference, "model_probability_deep_caries": row.probability,
                         "model_label_at_half": "Deep Caries" if row.probability >= .5 else "Caries",
                         "model_reference_disagreement": row.disagreement, "fold": row.fold})
    return cards, pd.DataFrame(controls)


def run(cache, output, report):
    from review import write_report
    output.mkdir(exist_ok=True, parents=True)
    data, features, raw, audit = load(cache)
    audit["canonical_image"] = audit.groupby("pixel_hash").file_name.transform("min")
    audit["used"] = audit.file_name.eq(audit.canonical_image)
    keep = data.section.isin(audit.loc[audit.used, "file_name"]).to_numpy()
    pred, split = benchmark(data.loc[keep].reset_index(drop=True), features[keep])
    scores = metrics(pred)
    cards, key = review_set(pred, raw)
    write_report(cards, report)
    for filename, frame in [("metrics.csv", scores), ("predictions.csv", pred), ("image_audit.csv", audit),
                            ("folds.csv", split), ("private_review_key.csv", key)]:
        frame.to_csv(output / filename, index=False, float_format="%.8g")
    print(f"Source images {len(audit)}, unique image pixel hashes {audit.pixel_hash.nunique()}, "
          f"images with annotated boxes {data.section.nunique()}, annotated boxes {len(data)}")
    print(pred[pred.model.eq("Geometry")].reference.value_counts().to_string())
    print(scores.round(3).to_string(index=False))
    print(key[["case","published_label","model_reference_disagreement"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    run(args.cache, args.output, args.report)
