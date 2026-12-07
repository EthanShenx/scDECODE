"""Matched donor-pseudobulk baselines and optional native method adapters."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

from ._runtime import find_rscript, rscript_command
from .estimate import adjusted_design


CAMO_REF = "05eccd5a1caf08ca580fdaabe7a897c2e04c9ba4"
SINGIST_REF = "bcd4e345fa7bc274ecf1ae5d2d26eb43dbe3dbe3"
_NATIVE_VERSION = {"CAMO": "1.0", "singIST": "0.99.62"}


@dataclass(frozen=True)
class PseudobulkContrast:
    """Matched within-species and interaction estimates on the log2 CPM scale."""

    species: tuple[str, str]
    log2_cpm: pd.DataFrame
    log2_fold_change: pd.DataFrame
    standard_error: pd.DataFrame
    pvalue: pd.DataFrame
    adjusted_pvalue: pd.DataFrame
    interaction: pd.DataFrame
    distances: pd.DataFrame
    donor_support: dict[str, dict]
    count_provenance: str


@dataclass(frozen=True)
class NativeBenchmark:
    method: str
    status: str
    source_ref: str
    message: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    session_info: str | None = None


def _gene_ids(genes: Sequence[str]) -> pd.Index:
    names = pd.Index(genes, name="gene")
    if not len(names) or names.hasnans or not names.is_unique or any(not isinstance(gene, str) or not gene for gene in names):
        raise ValueError("Supply distinct nonempty ortholog IDs for the expressed genes.")
    return names


def _gene_sets(names: pd.Index, gene_sets: Mapping[str, Sequence[str]] | None) -> dict[str, pd.Index]:
    output = {}
    for label, genes in (gene_sets or {}).items():
        if not isinstance(label, str) or not label or label == "global":
            raise ValueError("Pathway labels must be nonempty strings distinct from 'global'.")
        selected = names.intersection(genes, sort=False)
        if len(selected):
            output[label] = selected
    return output


def _gene_pvalues(effect, variance, dof):
    denominator = np.sqrt(variance)
    estimable = (denominator > 0) & (dof > 0)
    pvalue = np.full(effect.shape, np.nan)
    stable_null = ~estimable & (np.abs(effect) < 1e-12)
    pvalue[stable_null] = 1.0
    statistic = np.divide(np.abs(effect), denominator, out=np.zeros_like(effect), where=estimable)
    pvalue[estimable] = 2.0 * t.sf(statistic, dof)[estimable]
    return pvalue


def _fdr(pvalues: np.ndarray) -> np.ndarray:
    adjusted = np.full(pvalues.shape, np.nan)
    finite = np.isfinite(pvalues)
    adjusted[finite] = false_discovery_control(pvalues[finite])
    return adjusted


def _clustered_effect(values: np.ndarray, obs: pd.DataFrame, covariates, study, min_donors):
    design = adjusted_design(obs, covariates=covariates, study=study, min_donors=min_donors)
    expression = values[design.rows]
    matrix = design.matrix
    weights = design.weights[1] - design.weights[0]
    effect = weights @ expression
    coefficients = np.linalg.lstsq(matrix, expression, rcond=None)[0]
    residual = expression - matrix @ coefficients
    donors = obs.iloc[design.rows]["donor_id"]
    codes, unique = pd.factorize(donors, sort=False)
    n_clusters = len(unique)
    scores = np.zeros((n_clusters, expression.shape[1]))
    np.add.at(scores, codes, weights[:, None] * residual)
    small_sample = n_clusters / (n_clusters - 1) * (len(expression) - 1) / (len(expression) - matrix.shape[1])
    variance = small_sample * np.square(scores).sum(axis=0)
    constant = np.ptp(expression, axis=0) == 0
    effect[constant] = 0.0
    variance[constant] = 0.0
    diagnostics = {"control": design.arms[0], "disease": design.arms[1], "paired": design.paired, "clusters": n_clusters}
    return effect, variance, n_clusters - 1, diagnostics


def _distance_table(effects: pd.DataFrame, gene_sets) -> pd.DataFrame:
    rows = []
    for label, genes in {"global": effects.index, **gene_sets}.items():
        a, b = effects.loc[genes].to_numpy().T
        delta = a - b
        cosine_scale = np.linalg.norm(a) * np.linalg.norm(b)
        cosine = float(1.0 - np.clip(a @ b / cosine_scale, -1, 1)) if cosine_scale > 0 else None
        ac, bc = a - a.mean(), b - b.mean()
        correlation_scale = np.linalg.norm(ac) * np.linalg.norm(bc)
        correlation = float(np.clip(ac @ bc / correlation_scale, -1, 1)) if correlation_scale > 0 else None
        opposed = ((a < 0) & (b > 0)) | ((a > 0) & (b < 0))
        rows.append({"target": label, "genes": len(genes), "rms_interaction": float(np.sqrt(np.mean(delta**2))), "cosine_distance": cosine, "pearson_response": correlation, "opposite_direction_fraction": float(opposed.mean())})
    return pd.DataFrame(rows).set_index("target")


def benchmark_pseudobulk(
    counts,
    profiles: pd.DataFrame,
    *,
    genes: Sequence[str],
    species: Sequence[str] | None = None,
    species_key: str = "species",
    disease_key: str = "condition",
    unit_key: str = "donor_id",
    study: str | None = "study",
    covariates: Sequence[str] = (),
    library_sizes=None,
    count_provenance: str = "raw",
    cpm_prior: float = 1.0,
    min_donors: int = 3,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
) -> PseudobulkContrast:
    """Fit donor-level disease responses and a matched cross-species interaction.

    Rows are biological-unit-by-condition sums of raw counts or supplied corrected
    counts. Technical libraries must already be pooled. Pass full library sizes
    when the supplied matrix has already been restricted to orthologs. Corrected
    sums use the same transparent log2 CPM transformation and are declared with
    ``count_provenance='corrected'``. Covariate support and model weights match
    scDECODE's adjusted design. Standard errors cluster repeated arms by donor.
    """
    names = _gene_ids(genes)
    count_matrix = np.asarray(counts, dtype=float)
    if count_matrix.shape != (len(profiles), len(names)) or not len(profiles):
        raise ValueError("Counts must contain one row per profile and one column per ortholog.")
    if not np.isfinite(count_matrix).all() or np.any(count_matrix < 0):
        raise ValueError("Donor counts must be finite and nonnegative.")
    if count_provenance not in {"raw", "corrected"}:
        raise ValueError("Declare raw or corrected count provenance.")
    if count_provenance == "raw" and np.any(count_matrix != np.floor(count_matrix)):
        raise ValueError("Raw counts must be integer-valued. Declare corrected counts explicitly.")
    if not np.isfinite(cpm_prior) or cpm_prior <= 0 or not isinstance(min_donors, (int, np.integer)) or min_donors < 2:
        raise ValueError("Use a positive CPM prior and at least two biological replicates per arm.")
    totals = count_matrix.sum(axis=1) if library_sizes is None else np.asarray(library_sizes, dtype=float)
    if totals.shape != (len(profiles),) or not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError("Library sizes must be finite and positive, one per donor row.")
    if np.any(totals < count_matrix.sum(axis=1) * (1 - 1e-10)):
        raise ValueError("Full library sizes must include the registered ortholog sums.")
    if len({species_key, disease_key, unit_key}) != 3:
        raise ValueError("Species, disease and donor columns must be distinct.")
    obs = profiles.rename(columns={species_key: "species", disease_key: "condition", unit_key: "donor_id"}).reset_index(drop=True)
    required = ["species", "condition", "donor_id", *covariates, *([study] if study else [])]
    if not obs.columns.is_unique or not set(required) <= set(obs.columns):
        raise ValueError("Profile columns must provide a unique species, condition, donor and all registered covariates.")
    if obs["species"].isna().any():
        raise ValueError("Record species for every donor row.")
    obs["species"] = obs["species"].astype(str)
    labels = tuple(obs["species"].unique()) if species is None else tuple(map(str, species))
    if len(labels) != 2 or len(set(labels)) != 2 or set(labels) != set(obs["species"]):
        raise ValueError("The matched contrast requires exactly two species.")

    log_cpm = np.log2(count_matrix / totals[:, None] * 1e6 + cpm_prior)
    changes, variances, pvalues, support, dfs = {}, {}, {}, {}, {}
    for species_label in labels:
        keep = obs["species"].to_numpy() == species_label
        effect, variance, df, diagnostics = _clustered_effect(log_cpm[keep], obs.loc[keep].reset_index(drop=True), covariates, study, min_donors)
        changes[species_label] = effect
        variances[species_label] = variance
        pvalues[species_label] = _gene_pvalues(effect, variance, df)
        support[species_label] = diagnostics
        dfs[species_label] = df
    a, b = labels
    delta = changes[a] - changes[b]
    variance = variances[a] + variances[b]
    welch = variances[a]**2 / dfs[a] + variances[b]**2 / dfs[b]
    df = np.divide(variance**2, welch, out=np.zeros_like(variance), where=welch > 0)
    interaction_p = _gene_pvalues(delta, variance, df)
    interaction = pd.DataFrame({"log2_interaction": delta, "standard_error": np.sqrt(variance), "pvalue": interaction_p, "adjusted_pvalue": _fdr(interaction_p)}, index=names)
    effects = pd.DataFrame(changes, index=names)
    return PseudobulkContrast(
        species=labels,
        log2_cpm=pd.DataFrame(log_cpm, columns=names, index=profiles.index),
        log2_fold_change=effects,
        standard_error=np.sqrt(pd.DataFrame(variances, index=names)),
        pvalue=pd.DataFrame(pvalues, index=names),
        adjusted_pvalue=pd.DataFrame({name: _fdr(pvalues[name]) for name in labels}, index=names),
        interaction=interaction,
        distances=_distance_table(effects, _gene_sets(names, gene_sets)),
        donor_support=support,
        count_provenance=count_provenance,
    )


def _run_native(
    method: str,
    ref: str,
    inputs: Mapping[str, pd.DataFrame],
    *,
    seed: int,
    permutations: int,
    rscript: str | Path | None,
    library: str | Path | None,
    adapter_script: str | Path | None,
    timeout: float,
) -> NativeBenchmark:
    if not np.isfinite(timeout) or timeout <= 0 or permutations < 1 or not isinstance(permutations, (int, np.integer)):
        raise ValueError("Native benchmarks require a positive timeout and permutation count.")
    executable = find_rscript(rscript)
    if executable is None:
        return NativeBenchmark(method, "not_run", ref, f"Rscript is unavailable at {rscript_command(rscript)}.")
    script = Path(adapter_script) if adapter_script is not None else Path(__file__).resolve().parent / "native" / f"{method.lower()}.R"
    if not script.is_file():
        return NativeBenchmark(method, "not_run", ref, f"Native adapter script unavailable at {script}.")
    environment = os.environ.copy()
    if library is not None:
        resolved_library = Path(library).resolve()
        if not resolved_library.is_dir():
            return NativeBenchmark(method, "not_run", ref, f"R library unavailable at {resolved_library}.")
        environment["R_LIBS_USER"] = str(resolved_library)
    with TemporaryDirectory(prefix=f"scdecode-{method.lower()}-") as workspace:
        directory = Path(workspace)
        for name, table in inputs.items():
            table.to_csv(directory / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
        try:
            process = subprocess.run(
                [str(Path(executable).resolve()), "--vanilla", str(script.resolve()), _NATIVE_VERSION[method], str(seed), str(permutations)],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return NativeBenchmark(method, "not_run", ref, f"Native execution exceeded its {timeout:g}-second budget.")
        except OSError as error:
            return NativeBenchmark(method, "not_run", ref, f"Unable to launch Rscript: {error}")
        if process.returncode:
            log = (process.stdout + "\n" + process.stderr).strip()[-1800:]
            status = "not_run" if process.returncode == 42 else "failed"
            return NativeBenchmark(method, status, ref, log or f"R exited with status {process.returncode}.")
        tables = {
            path.stem.removeprefix("result_"): pd.read_table(path, keep_default_na=False, na_values=[""])
            for path in sorted(directory.glob("result_*.tsv"))
        }
        if not tables:
            return NativeBenchmark(method, "failed", ref, "Native execution returned no result tables.")
        session = directory / "session.txt"
        return NativeBenchmark(method, "completed", ref, f"Native {method} {_NATIVE_VERSION[method]}.", tables, session.read_text() if session.is_file() else None)


def run_camo(
    contrast: PseudobulkContrast,
    *,
    pathways: Mapping[str, Sequence[str]] | None = None,
    rscript: str | Path | None = None,
    library: str | Path | None = None,
    adapter_script: str | Path | None = None,
    seed: int = 42,
    permutations: int = 99,
    timeout: float = 300,
) -> NativeBenchmark:
    """Run native CAMO BayesP and F-measure scores on shared ortholog statistics."""
    a, b = contrast.species
    effects = contrast.log2_fold_change
    pvalues = contrast.pvalue
    keep = np.isfinite(effects).all(axis=1) & np.isfinite(pvalues).all(axis=1)
    names = effects.index[keep]
    if len(names) < 2:
        return NativeBenchmark("CAMO", "not_run", CAMO_REF, "Fewer than two shared orthologs had estimable contrasts.")
    epsilon = np.finfo(float).eps
    coded = {gene: f"g{index:07d}" for index, gene in enumerate(names)}
    inputs = {"effects": pd.DataFrame({"gene": list(coded.values()), "p_a": pvalues.loc[names, a].clip(epsilon, 1 - epsilon), "lfc_a": effects.loc[names, a], "p_b": pvalues.loc[names, b].clip(epsilon, 1 - epsilon), "lfc_b": effects.loc[names, b]}).reset_index(drop=True)}
    selected = _gene_sets(names, pathways)
    if selected:
        inputs["pathways"] = pd.DataFrame(((name, coded[gene]) for name, genes in selected.items() for gene in genes), columns=["pathway", "gene"])
    result = _run_native("CAMO", CAMO_REF, inputs, seed=seed, permutations=permutations, rscript=rscript, library=library, adapter_script=adapter_script, timeout=timeout)
    if "genes" in result.tables:
        result.tables["genes"]["gene"] = result.tables["genes"]["gene"].map({value: key for key, value in coded.items()})
    return result


def run_singist(
    reference_blocks: Mapping[str, np.ndarray],
    reference_profiles: pd.DataFrame,
    model_blocks: Mapping[str, PseudobulkContrast],
    *,
    genes: Sequence[str],
    model_species: str,
    disease_key: str = "condition",
    unit_key: str = "donor_id",
    pathways: Mapping[str, Sequence[str]] | None = None,
    rscript: str | Path | None = None,
    library: str | Path | None = None,
    adapter_script: str | Path | None = None,
    seed: int = 42,
    permutations: int = 99,
    timeout: float = 300,
) -> NativeBenchmark:
    """Run pinned singIST on matched cell-type donor log2 CPM and model effects.

    Each reference block contains the same independently sampled donors with
    aligned rows. Native cross-validation uses individual rows, so a reference
    with repeated donor arms is ineligible. Native fitting uses the disease
    labels and supplied reference profiles. Model fold changes and multiplicity
    adjustments come from the matched donor contrasts. The bridge expects
    pre-mapped one-to-one orthologs and calls the native translation and scoring.
    """
    names = _gene_ids(genes)
    if not {disease_key, unit_key} <= set(reference_profiles):
        raise ValueError("Reference profiles must include disease and donor labels.")
    if not reference_blocks or set(reference_blocks) != set(model_blocks):
        raise ValueError("Register the same reference and model cell-type blocks.")
    labels = reference_profiles[disease_key]
    donors = reference_profiles[unit_key]
    if labels.isna().any() or donors.isna().any() or set(labels) != {0, 1}:
        raise ValueError("Reference must contain donor IDs and condition labels 0 and 1.")
    if donors.duplicated().any() or len(reference_blocks) < 2 or labels.value_counts().min() < 3:
        return NativeBenchmark("singIST", "not_run", SINGIST_REF, "Pinned singIST requires at least two cell types and a reference with at least three independent donors per condition.")

    reference_input, model_input = [], []
    anonymized = {gene: f"g{index:07d}" for index, gene in enumerate(names)}
    samples = [f"s{index:07d}" for index in range(len(labels))]
    for index, (block, values) in enumerate(reference_blocks.items()):
        values = np.asarray(values, dtype=float)
        if values.shape != (len(labels), len(names)) or not np.isfinite(values).all():
            raise ValueError("Every reference cell-type block must have aligned finite log2 CPM values.")
        contrast = model_blocks[block]
        if model_species not in contrast.species or not set(names) <= set(contrast.log2_fold_change.index):
            raise ValueError("Every model block requires the registered species and orthologs.")
        block_id = f"b{index:07d}"
        reference_input.append(pd.DataFrame(values, columns=list(anonymized.values())).assign(sample=samples, condition=labels.to_numpy(), block=block_id))
        model_input.append(pd.DataFrame({"block": block_id, "gene": list(anonymized.values()), "lfc": contrast.log2_fold_change.loc[names, model_species].to_numpy(), "p_adj": contrast.adjusted_pvalue.loc[names, model_species].to_numpy()}))
    selected = {"global": names} if pathways is None else _gene_sets(names, pathways)
    if not selected:
        return NativeBenchmark("singIST", "not_run", SINGIST_REF, "No registered pathway matched the ortholog universe.")
    inputs = {
        "reference": pd.concat(reference_input, ignore_index=True),
        "model": pd.concat(model_input, ignore_index=True),
        "pathways": pd.DataFrame(((name, anonymized[gene]) for name, pathway in selected.items() for gene in pathway), columns=["pathway", "gene"]),
    }
    result = _run_native("singIST", SINGIST_REF, inputs, seed=seed, permutations=permutations, rscript=rscript, library=library, adapter_script=adapter_script, timeout=timeout)
    block_names = {f"b{index:07d}": block for index, block in enumerate(reference_blocks)}
    for name in ("celltype", "genes"):
        if name in result.tables:
            result.tables[name]["celltype"] = result.tables[name]["celltype"].map(block_names)
    if "genes" in result.tables:
        inverse_gene_names = {value: key for key, value in anonymized.items()}
        coded = result.tables["genes"]["gene"].str.rsplit("*", n=1).str[-1]
        result.tables["genes"]["gene"] = coded.map(inverse_gene_names)
    if "scores" in result.tables and not (result.tables["scores"]["status"] == "completed").any():
        return replace(result, status="failed", message="No registered singIST pathway yielded a supported native score.")
    return result
