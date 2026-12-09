"""Join public BaSISS region-level expression, histology and spatial geometry."""
import argparse
import hashlib
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
import pandas as pd

BASE = "https://ftp.sanger.ac.uk/pub/cancer/LomakinEtAl_BaSISS/submission/"
ROOT = Path(__file__).resolve().parent
SECTIONS = ("PD9694a", "PD9694c")
COMPOSITION = ("PD14780a", "PD14780e")
EXPECTED = {
    "PD9694a_Epithelial broad.csv": "18cae1c02dc1cc4621a42975455f3cdaf9503630834cbed3d441caed8800fadc",
    "PD9694c_Epithelial broad.csv": "b12c367c30570bb1850349b109a80a7f312ac7a80ad9167a58f968d85b5ec718",
    "PD9694a_histopath_annot.csv": "beb1e25bd4811c3639e55c772fa68faf0ceed4a602cb7facb147d1e14da00840",
    "PD9694c_histopath_annot.csv": "74baf650a363675538f41025e08e5f2519bc27b57d68a363c0c2c06d187a6999",
    "Exp_PD9694a_path.svg": "6fc202a8a7607cd7a0b93450cde9beea21b1b9cd6c0047099fe13d9f8e7bcc15",
    "Exp_PD9694c_path.svg": "0989b78f6d27f5e28cf590fdedbcb6386ab432491a7c9d78a47169271fc82d5d",
    "PD14780a.csv": "77ed8c0a17b39445bf8b0f2f740fe8af66eb16c399b9e19c7181f07033bbe423",
    "PD14780e.csv": "622ad8151a61cc2d1d545e454c60b06c64d979ab270ba1a82ddecd1e108dd4b8",
}


def get_data(cache, folder, name):
    path = cache / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(BASE + folder + quote(name), timeout=45) as handle:
            data = handle.read()
    if hashlib.sha256(data).hexdigest() != EXPECTED[name]:
        raise ValueError(f"Unexpected checksum for {name}")
    if not path.exists():
        path.write_bytes(data)
    return path


def region_geometry(svg):
    root = ElementTree.parse(svg).getroot()
    x0, y0, width, height = map(float, root.attrib["viewBox"].split())
    rows = []
    for element in root:
        identifier = element.attrib["id"].strip("_")
        path = element.attrib["d"]
        if re.search(r"[a-df-yA-DF-Y]", path.replace("M", "")):
            raise ValueError(f"Unsupported path geometry in {identifier}")
        points = np.array(
            [float(token) for token in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", path)]
        ).reshape(-1, 2)
        following = np.roll(points, -1, axis=0)
        cross = points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]
        signed_double_area = cross.sum()
        if np.isclose(signed_double_area, 0):
            raise ValueError(f"Degenerate polygon in {identifier}")
        x, y = ((points + following) * cross[:, None]).sum(axis=0) / (3 * signed_double_area)
        rows.append({"region": identifier, "x": x, "y": y, "width": width, "height": height,
                     "x_relative": (x - x0) / width, "y_relative": (y - y0) / height,
                     "area_relative": abs(signed_double_area) / (2 * width * height)})
    return pd.DataFrame(rows).set_index("region", verify_integrity=True)


def build_section(cache, section):
    genes = pd.read_csv(get_data(cache, "generated_data/glmm/multiregion_input/",
                                 f"{section}_Epithelial broad.csv"), dtype={"region": str})
    pathologist = pd.read_csv(get_data(cache, "external_data/PD9694/histopath_annot/",
                                      f"{section}_histopath_annot.csv"), dtype={"verified_id": str})
    paths = region_geometry(get_data(cache, "external_data/PD9694/regions/",
                                     f"Exp_{section}_path.svg"))
    features = genes.pivot(index="region", columns="gene", values="value")
    metadata = genes[["region", "clone", "n_nucl"]].drop_duplicates().set_index(
        "region", verify_integrity=True)
    histology = pathologist.loc[pathologist["verified_id"].isin(metadata.index)].set_index(
        "verified_id", verify_integrity=True)[["Epithelial cells"]].rename(
            columns={"Epithelial cells": "histology"})
    joined = metadata.join(paths).join(histology)
    if joined.isna().any().any() or features.isna().any().any():
        raise ValueError(f"Incomplete region joins for {section}")
    if set(joined["histology"]) != {"DCIS", "Invasive"}:
        raise ValueError(f"Unexpected histology in {section}")
    if (features < 0).any().any() or (joined["n_nucl"] <= 0).any():
        raise ValueError(f"Invalid counts for {section}")
    joined.insert(0, "section", section)
    rates = np.log1p(features.div(joined["n_nucl"], axis=0) * 100).add_prefix("iss_")
    return joined.join(rates).reset_index()


def build_composition(cache, section):
    data = pd.read_csv(get_data(cache, "generated_data/glmm/composition_input/", f"{section}.csv"))
    immune = data[data.panel.eq("inner_immune")]
    immune = immune.pivot(index=["region", "clone"], columns="cell", values="value")
    counts = ["B-cells", "T-cells", "Myeloid", "Immune broad"]
    if not set(counts).issubset(immune) or immune[counts].isna().any().any():
        raise ValueError(f"Incomplete immune fields for {section}")
    immune = immune[counts].assign(total_labelled_immune=immune[counts].sum(axis=1))
    for name in counts:
        immune[f"{name}_fraction"] = immune[name] / immune.total_labelled_immune.replace(0, np.nan)
    return immune.reset_index().assign(section=section)


def prepare(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    spatial = pd.concat([build_section(cache, section) for section in SECTIONS], ignore_index=True)
    immune = pd.concat([build_composition(cache, section) for section in COMPOSITION], ignore_index=True)
    if len(spatial) != 58 or len(immune) != 43 or len(spatial.filter(like="iss_").columns) != 91:
        raise ValueError("Unexpected cohort dimensions")
    spatial.to_csv(output / "spatial_regions.csv", index=False, float_format="%.12g")
    immune.to_csv(output / "clone_immune_regions.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "source_cache")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.cache, args.output)
