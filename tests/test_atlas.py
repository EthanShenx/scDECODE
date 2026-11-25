import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix, issparse

from scdecode.atlas import align_atlas_counts, audit_cohorts, read_corrected_10x


def _write_counts(path, matrix):
    matrix = csc_matrix(matrix)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("matrix")
        group["shape"] = matrix.shape
        group["data"] = matrix.data
        group["indices"] = matrix.indices
        group["indptr"] = matrix.indptr
        group["barcodes"] = [b"common-1", b"distinct-1"]
        features = group.create_group("features")
        features["id"] = [b"g1", b"g2", b"ab1"]
        features["name"] = [b"GeneA", b"GeneB", b"Antibody"]
        features["feature_type"] = [b"Gene Expression", b"Gene Expression", b"Antibody Capture"]


def _manifest():
    return pd.DataFrame({
        "library_id": ["h-0-a", "h-0-b", "h-1", "m-0", "m-1", "m-unverified"],
        "species": ["human"] * 3 + ["mouse"] * 3,
        "study": ["H"] * 3 + ["M"] * 3,
        "donor_id": ["person-1", "person-1", "person-2", "mouse-0", "mouse-1", "mouse-x"],
        "biological_unit": ["individual"] * 6,
        "condition": [0, 0, 1, 0, 1, 1],
        "treatment_verified": [True] * 5 + [False],
    })


def test_corrected_10x_and_exact_barcode_alignment(tmp_path):
    matrices = {}
    for library, offset in [("h-0-a", 0), ("h-0-b", 10), ("h-1", 20)]:
        path = tmp_path / f"{library}.h5"
        _write_counts(path, np.array([[1, 2], [3, 4], [5, 6]]) + offset)
        matrices[library] = read_corrected_10x(path, library_id=library)
    assert issparse(matrices["h-0-a"].X)
    assert list(matrices["h-0-a"].var_names) == ["g1", "g2"]
    cell_metadata = pd.DataFrame({
        "library_id": ["h-1", "h-0-a", "h-0-b", "h-0-a"],
        "barcode": ["common-1", "distinct-1", "common-1", "common-1"],
        "cell_type": ["T", "B", "T", "B"],
    })
    aligned = align_atlas_counts(matrices, cell_metadata, _manifest().iloc[:3])
    assert list(aligned.obs_names) == [
        "h-0-a/distinct-1", "h-0-a/common-1", "h-0-b/common-1", "h-1/common-1"
    ]
    assert list(aligned.obs.donor_id) == ["person-1", "person-1", "person-1", "person-2"]
    np.testing.assert_array_equal(aligned.X.toarray(), [[2, 4], [1, 3], [11, 13], [21, 23]])
    with pytest.raises(ValueError, match="missing 1 metadata barcodes"):
        align_atlas_counts(matrices, cell_metadata.assign(barcode=["common-1", "missing-1",
                                                                  "common-1", "common-1"]),
                           _manifest().iloc[:3])


def test_audit_counts_true_units_and_excludes_unverified():
    manifest = _manifest()
    metadata = pd.DataFrame({
        "library_id": list(manifest.library_id) + ["unknown"],
        "barcode": "common-1",
        "cell_type": "T",
    })
    audit = audit_cohorts(metadata, manifest, min_donors_per_arm=1)
    assert audit.ready
    assert audit.donor_counts.loc["human"].to_dict() == {"controls": 1, "disease": 1}
    assert audit.donor_counts.loc["mouse"].to_dict() == {"controls": 1, "disease": 1}
    assert audit.excluded_manifest.set_index("library_id").reason.to_dict() == {
        "m-unverified": "unverified_treatment", "unknown": "no_curated_manifest"
    }
    insufficient = audit_cohorts(metadata, manifest)
    assert not insufficient.ready
    assert len(insufficient.issues) == 2


def test_counts_reject_fractional_corrected_values(tmp_path):
    path = tmp_path / "fraction.h5"
    _write_counts(path, np.array([[1.0, 2.3], [3, 4], [5, 6]]))
    with pytest.raises(ValueError, match="nonnegative integers"):
        read_corrected_10x(path, library_id="h-0-a")


def test_duplicate_metadata_keys_rejected():
    metadata = pd.DataFrame({
        "library_id": ["h-0-a", "h-0-a"], "barcode": "common-1", "cell_type": "T"
    })
    with pytest.raises(ValueError, match="one row per"):
        audit_cohorts(metadata, _manifest())
