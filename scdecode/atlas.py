"""Read-only adapters for library-level corrected counts and audited cohort labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import quote

import h5py
import numpy as np
import pandas as pd
from anndata import AnnData, concat
from scipy.sparse import csc_matrix


_MANIFEST_COLUMNS = (
    "library_id", "species", "study", "donor_id", "condition", "treatment_verified"
)
_CELL_COLUMNS = ("library_id", "barcode", "cell_type")


@dataclass(frozen=True)
class AtlasAudit:
    """Per-library decisions and grouped coverage at the donor level."""

    included_manifest: pd.DataFrame
    excluded_manifest: pd.DataFrame
    donor_counts: pd.DataFrame
    cohort_counts: pd.DataFrame
    issues: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.issues


def _text_columns(data: pd.DataFrame, columns: tuple[str, ...], source: str) -> pd.DataFrame:
    missing = sorted(set(columns).difference(data.columns))
    if missing:
        raise ValueError(f"{source} is missing columns {missing}")
    result = data.copy()
    for column in columns:
        labels = result[column].astype("string").str.strip()
        if labels.isna().any() or labels.eq("").any():
            raise ValueError(f"{source}.{column} contains missing or blank values")
        result[column] = labels
    return result


def _validated_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(_MANIFEST_COLUMNS).difference(manifest.columns))
    if missing:
        raise ValueError(f"manifest is missing columns {missing}")
    result = _text_columns(manifest, ("library_id", "species", "treatment_verified"), "manifest")
    if result["library_id"].duplicated().any():
        raise ValueError("manifest library_id must identify exactly one library")
    verified = result["treatment_verified"].str.lower()
    if not verified.isin(["true", "false"]).all():
        raise ValueError("manifest.treatment_verified must contain explicit true or false values")
    result["treatment_verified"] = verified.eq("true")
    for column in ("study", "donor_id"):
        values = result[column].astype("string").str.strip()
        required = values[result["treatment_verified"]]
        if required.isna().any() or required.eq("").any():
            raise ValueError(f"Verified libraries require manifest.{column}")
        result[column] = values
    condition = pd.to_numeric(result["condition"], errors="coerce")
    if not condition[result["treatment_verified"]].isin([0, 1]).all():
        raise ValueError("verified libraries require condition 0 (control) or 1 (disease)")
    result["condition"] = condition.where(condition.isin([0, 1])).astype("Int64")
    return result


def _validated_metadata(metadata: pd.DataFrame) -> pd.DataFrame:
    result = _text_columns(metadata, _CELL_COLUMNS, "metadata")
    if result.duplicated(["library_id", "barcode"]).any():
        raise ValueError("metadata must contain one row per (library_id, barcode)")
    return result


def audit_cohorts(
    metadata: pd.DataFrame, manifest: pd.DataFrame, *, min_donors_per_arm: int = 2
) -> AtlasAudit:
    """Audit explicit verified condition labels and biological-replicate coverage.

    The curator supplies globally consistent donor IDs within each species. An
    optional biological_unit column describes a role and is never a donor ID.
    A verified library must have cell metadata, and each retained study must
    contain both conditions for a within-study disease contrast.
    """
    if min_donors_per_arm < 1:
        raise ValueError("min_donors_per_arm must be positive")
    cells = _validated_metadata(metadata)
    table = _validated_manifest(manifest)
    has_cells = table["library_id"].isin(cells["library_id"])
    active = table["treatment_verified"] & has_cells
    included = table.loc[active].copy()
    excluded = table.loc[~active].copy()
    excluded["reason"] = np.where(
        excluded["treatment_verified"], "no_cell_metadata", "unverified_treatment"
    )
    uncurated = cells.loc[~cells["library_id"].isin(table["library_id"]), ["library_id"]]
    uncurated = uncurated.drop_duplicates().assign(reason="no_curated_manifest")
    if not uncurated.empty:
        excluded = pd.concat([excluded, uncurated], ignore_index=True)

    donor_counts = (
        included.groupby(["species", "condition"], observed=True)["donor_id"]
        .nunique().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
        .rename(columns={0: "controls", 1: "disease"})
    )
    cohort_counts = (
        included.groupby(["species", "study", "condition"], observed=True)["donor_id"]
        .nunique().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
        .rename(columns={0: "controls", 1: "disease"})
    )
    issues = []
    if table["species"].nunique() != 2:
        issues.append("The manifest must identify exactly two species.")
    for species in table["species"].unique():
        if species not in donor_counts.index or (
            donor_counts.loc[species] < min_donors_per_arm
        ).any():
            issues.append(f"{species} has fewer than {min_donors_per_arm} donors in an arm.")
    for species, study in cohort_counts.index[(cohort_counts == 0).any(axis=1)]:
        issues.append(f"{species}/{study} has no within-study condition contrast.")
    for library in table.loc[table["treatment_verified"] & ~has_cells, "library_id"]:
        issues.append(f"Verified library {library} has no cell metadata.")
    return AtlasAudit(included, excluded, donor_counts, cohort_counts, tuple(issues))


def _decode(dataset: h5py.Dataset) -> np.ndarray:
    return np.array(dataset.asstr()[:], dtype=str)


def read_corrected_10x(path: str | Path, *, library_id: str) -> AnnData:
    """Read a v3 10x HDF5 sparse, gene-expression corrected count matrix."""
    if not isinstance(library_id, str) or not library_id.strip():
        raise ValueError("library_id must be a nonblank string")
    with h5py.File(path, "r") as handle:
        if "matrix" not in handle:
            raise ValueError("Expected a v3 10x HDF5 /matrix group")
        group = handle["matrix"]
        missing = sorted(
            {"shape", "data", "indices", "indptr", "barcodes", "features"}.difference(group)
        )
        if missing:
            raise ValueError(f"10x matrix is missing {missing}")
        dimensions = np.asarray(group["shape"])
        data = np.asarray(group["data"])
        indices = np.asarray(group["indices"])
        indptr = np.asarray(group["indptr"])
        barcodes = _decode(group["barcodes"])
        features = group["features"]
        feature_ids = _decode(features["id"])
        gene_names = _decode(features["name"]) if "name" in features else feature_ids.copy()
        feature_types = (
            _decode(features["feature_type"])
            if "feature_type" in features else np.full(len(feature_ids), "Gene Expression")
        )
    if dimensions.shape != (2,) or dimensions.dtype.kind not in "iu":
        raise ValueError("10x matrix shape must contain two integer dimensions")
    n_features, n_barcodes = map(int, dimensions)
    if (n_features, n_barcodes) != (len(feature_ids), len(barcodes)):
        raise ValueError("10x matrix shape does not match features and barcodes")
    if len(gene_names) != n_features or len(feature_types) != n_features:
        raise ValueError("10x feature annotations do not match the matrix dimensions")
    if (
        data.ndim != 1 or indices.shape != data.shape or
        indptr.shape != (n_barcodes + 1,) or
        indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu" or
        int(indptr[0]) != 0 or int(indptr[-1]) != len(data) or
        np.any(indptr[1:] < indptr[:-1]) or
        np.any(indices < 0) or np.any(indices >= n_features)
    ):
        raise ValueError("10x matrix has an invalid CSC structure")
    if (
        data.dtype.kind not in "iuf" or np.any(~np.isfinite(data)) or np.any(data < 0)
        or np.any(data != np.floor(data)) or np.any(data >= 2**63)
    ):
        raise ValueError("Corrected counts must be finite nonnegative integers")
    keep = feature_types == "Gene Expression"
    if not np.any(keep):
        raise ValueError("10x matrix contains no Gene Expression features")
    obs_index = pd.Index(barcodes, name="barcode")
    var_index = pd.Index(feature_ids[keep], name="feature_id")
    if (
        obs_index.has_duplicates or var_index.has_duplicates
        or any(not x.strip() for x in obs_index) or any(not x.strip() for x in var_index)
    ):
        raise ValueError("10x barcodes and gene-expression feature IDs must be unique and nonblank")
    counts = csc_matrix((data.astype(np.int64), indices, indptr), shape=(n_features, n_barcodes))
    counts.sum_duplicates()
    counts.eliminate_zeros()
    obs = pd.DataFrame({"library_id": library_id, "barcode": barcodes}, index=obs_index)
    var = pd.DataFrame({"gene_name": gene_names[keep]}, index=var_index)
    return AnnData(X=counts[keep].T.tocsr(), obs=obs, var=var)


def align_atlas_counts(
    libraries: Mapping[str, AnnData],
    metadata: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    allow_library_feature_intersection: bool = False,
) -> AnnData:
    """Align verified libraries within one species by exact library and barcode.

    Multi-species expression must be aligned explicitly by an ortholog table.
    The supplied corrected-count AnnData objects must use barcode row indices
    and unique per-species feature IDs as column indices.
    """
    table = _validated_manifest(manifest)
    table = table.loc[table["treatment_verified"]]
    if table.empty or table["species"].nunique() != 1:
        raise ValueError("Provide verified libraries for exactly one species per alignment")
    cells = _validated_metadata(metadata)
    pieces = []
    features = None
    for library in table.to_dict(orient="records"):
        library_id = library["library_id"]
        if library_id not in libraries:
            raise ValueError(f"Verified library {library_id} has no corrected count matrix")
        sample = libraries[library_id]
        cell_rows = cells.loc[cells["library_id"].eq(library_id)].set_index("barcode", drop=False)
        if cell_rows.empty:
            raise ValueError(f"Verified library {library_id} has no cell metadata")
        if not sample.obs_names.is_unique or not sample.var_names.is_unique:
            raise ValueError(f"Library {library_id} has duplicate matrix barcodes or feature IDs")
        if "library_id" in sample.obs and not sample.obs["library_id"].eq(library_id).all():
            raise ValueError(f"Corrected count matrix label disagrees with library {library_id}")
        missing = cell_rows.index.difference(sample.obs_names)
        if len(missing):
            raise ValueError(f"Library {library_id} is missing {len(missing)} metadata barcodes")
        sample_features = frozenset(sample.var_names)
        if features is None:
            features = sample_features
        elif sample_features != features and not allow_library_feature_intersection:
            raise ValueError("Library feature sets differ. Explicitly opt in to their intersection.")
        sample = sample[cell_rows.index, :].copy()
        cell_rows["library_id"] = library_id
        for key, value in library.items():
            if key in cell_rows:
                if pd.isna(value):
                    continue
                known = cell_rows[key].dropna()
                if key == "condition":
                    same = pd.to_numeric(known, errors="coerce").eq(value)
                elif key == "treatment_verified":
                    same = known.astype(str).str.lower().eq(str(value).lower())
                else:
                    same = known.astype(str).eq(str(value))
                if not same.all():
                    raise ValueError(f"Library {library_id} has conflicting metadata for {key}")
            cell_rows[key] = value
        cell_rows.index = pd.Index([
            f"{quote(library_id, safe='')}/{quote(str(barcode), safe='')}"
            for barcode in cell_rows.index
        ], name="cell_id")
        sample.obs = cell_rows
        pieces.append(sample)
    aligned = concat(pieces, join="inner", merge="same")
    if aligned.n_vars == 0:
        raise ValueError("Verified libraries have no shared count features")
    aligned.uns["atlas_alignment"] = {
        "key": ["library_id", "barcode"],
        "verified_libraries": table["library_id"].tolist(),
        "feature_intersection": allow_library_feature_intersection,
        "features_by_library": {key: libraries[key].n_vars for key in table["library_id"]},
    }
    return aligned
