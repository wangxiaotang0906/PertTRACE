"""Rebuild or verify the two frozen TxPert cohort masks from de_adata_test.h5ad."""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from data import RELEASES, column, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="K562_cross_cell_lines/de_adata_test.h5ad")
    parser.add_argument("--out", type=Path, help="New output directory. Otherwise verify packaged masks.")
    args = parser.parse_args()
    manifest = json.loads((HERE / "txpert_counts.json").read_text("utf8"))
    vocabulary = ROOT / "biological priors/edge/raw/txpert/upstream/data/gears_gene_set.csv"
    if digest(vocabulary) != manifest["vocabulary_sha256"]:
        raise ValueError("TxPert vocabulary differs from the audited snapshot")
    valid = set(pd.read_csv(vocabulary, keep_default_na=False)["0"]) | {"ctrl"}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    with h5py.File(args.cache, "r") as f:
        obs = f["obs"]
        contexts = column(obs, "cell_line")
        genes = column(obs, "gene_name")
        ids = column(obs, "_index")
        labels = column(obs, "condition")
        allowed = np.array([set(s.split("+")) <= valid for s in labels])
        for key in ("replogle_k562", "rpe1"):
            release = RELEASES[key]
            use = (contexts == release.context) & allowed
            row = ids[use].astype(np.int64)
            order = np.argsort(row)
            row, gene = row[order], genes[use][order].astype(str)
            if (
                len(row) != release.cells
                or not np.all(np.diff(row) > 0)
                or (gene == "non-targeting").sum() != release.controls
                or len(set(gene)) != release.targets + 1
            ):
                raise ValueError(f"Unexpected cohort for {key}")
            name = f"{key}_txpert.npz"
            if args.out:
                np.savez_compressed(args.out / name, row=row, gene=gene)
            else:
                with np.load(HERE / name) as saved:
                    np.testing.assert_array_equal(saved["row"], row)
                    np.testing.assert_array_equal(saved["gene"], gene)
            print(key, len(row), "cells")


if __name__ == "__main__":
    main()
