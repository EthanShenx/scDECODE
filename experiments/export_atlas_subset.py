"""Export a small in-place atlas subset for the predeclared psoriasis pilot.

Run where the atlas is mounted. Standard output is a compressed NumPy archive.
The archive includes public library accessions and QC/annotation categories,
with the cell barcodes used only for the in-process join.
"""

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csc_matrix


LIBRARIES = {
    "human": {
        "GSM4946161": 0, "GSM4946162": 0, "GSM4946163": 0,
        "GSM4946164": 1, "GSM4946165": 1, "GSM4946166": 1,
    },
    "mouse": {
        "GSM5024746": 0, "GSM5024747": 0, "GSM5024748": 1, "GSM5024749": 1,
    },
}


def read_species(root, species, orthologs):
    path = root / "metadata" / "cell_level_20261116" / (species + "_atlas_cell_metadata.csv.gz")
    requested = LIBRARIES[species]
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            library = row["sample_id"]
            if library in requested and row["atlas_qc_keep"].lower() in {"true", "1"}:
                groups[library].append(row)
    if set(groups) != set(requested):
        raise ValueError(f"{species}: expected exactly the predeclared QC-passing libraries")
    matrices, cells, present = [], [], []
    for library in requested:
        unit = groups[library]
        sources = {Path(row["full_corrected_counts_source"]) for row in unit}
        if len(sources) != 1:
            raise ValueError(f"{library} does not have a unique corrected count source")
        with h5py.File(sources.pop(), "r") as handle:
            matrix = handle["matrix"]
            barcodes = matrix["barcodes"].asstr()[:]
            features = matrix["features/id"].asstr()[:]
            barcode_to_column = {name: i for i, name in enumerate(barcodes)}
            feature_to_row = {name: i for i, name in enumerate(features)}
            # These corrected sources store qualified atlas IDs in the barcode
            # field. Matching within the named library preserves exact identity.
            wanted = [row["cell_id"] for row in unit]
            if len(barcode_to_column) != len(barcodes) or len(feature_to_row) != len(features) or len(set(wanted)) != len(wanted):
                raise ValueError(f"{library} has non-unique join keys")
            missing = sorted(set(wanted) - barcode_to_column.keys())
            if missing:
                raise ValueError(f"{library} is missing {len(missing)} annotated cell barcodes")
            columns = [barcode_to_column[barcode] for barcode in wanted]
            rows = np.array([feature_to_row.get(gene[species], -1) for gene in orthologs])
            valid = rows >= 0
            output = np.zeros((len(unit), len(rows)), dtype=np.float32)
            counts = csc_matrix(
                (matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                shape=tuple(matrix["shape"][:]),
            )
            output[:, valid] = counts[:, columns].tocsr()[rows[valid]].T.toarray()
        matrices.append(output)
        present.append(valid)
        cells.extend(
            (library, str(requested[library]), row["Gross_Map"], row["cell_family_v2"]) for row in unit
        )
    return np.concatenate(matrices), np.asarray(cells), np.logical_and.reduce(present)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("orthologs", help="JSON list of one-to-one mapped genes")
    args = parser.parse_args()
    orthologs = json.loads(args.orthologs)
    archive = {"genes": np.array([row["symbol"] for row in orthologs])}
    for species in LIBRARIES:
        data, cells, present = read_species(args.root, species, orthologs)
        archive[species + "_matrix"] = data
        archive[species + "_cells"] = cells
        archive[species + "_present"] = present
        print(species, len(cells), "aligned cells", file=sys.stderr)
    # ZIP supports a streaming writer. Binary output stays separate from audit messages.
    np.savez_compressed(sys.stdout.buffer, **archive)


if __name__ == "__main__":
    main()
