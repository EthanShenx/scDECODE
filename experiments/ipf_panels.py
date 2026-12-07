"""Train equal-budget gene selectors and evaluate held-out reporter reconstruction.

Freeze with --discovery (one raw-count .h5ad containing both species on a
canonical one-to-one ortholog var_names axis), --roles (JSON), --members
(candidate-only pathway,gene TSV), and --output (lock JSON). Supply the optional
--effects (discovery gene effects, method,cell_type,gene,human,mouse, as for
ipf_rankings) and --native (candidate-only discovery pathway readouts,
method,cell_type,pathway,value: CAMO d_score and singIST recapitulation %).
Recompute these upstream inputs with reporter/normalizer/anchor genes excluded.
All external selector inputs must come exclusively from discovery.

Roles JSON example: {"candidates":["g1","g2"], "normalizers":["n1"],
"anchors":["a1"], "reporter_modules":[["r1","r2"]], "candidate_modules":[],
"states":{"fibroblasts":["fibroblasts"]}, "covariates":[]}. Input obs must
contain species (human/mouse), condition (0/1), donor_id, study, cell_type and
state. Include only cells with a positive total over reserved normalizers.
If the input includes other cell types, only the registered state rows enter.
Use globally harmonized donor identifiers. The external results condition on
registered labels, measured cohort composition, and known disease status.

Evaluate with --lock --discovery --test --output DIR. All selectors share
discovery and test donors, fixed aliqout splits, decoder penalty, measurements,
and target masks. Distinct commands allow freezing genes before test access.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from scdecode.core import Schema
from scdecode.estimate import UnsupportedDesign, _cluster_strata, fit, resample_donors
from experiments.panel_selection import panel_frontier
from scdecode.pipeline import _Rows
from scdecode.reporters import UNIT_KEYS, _align, evaluate_reporter_panel, split_aliquots
from scdecode.summaries import DonorSummaries
from scipy import sparse


CORE = ("scDECODE", "pseudobulk", "CAMO", "singIST")
PRIMARY = 10


def _digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _unique_names(values, role):
    if not isinstance(values, list) or any(not isinstance(s, str) or not s.strip() for s in values):
        raise ValueError(f"{role} must be a list of nonempty ortholog identifiers.")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate names in {role}.")
    return tuple(values)


def roles_schema(roles):
    candidates = tuple(sorted(_unique_names(roles["candidates"], "candidates")))
    normalizers = _unique_names(roles["normalizers"], "normalizers")
    anchors = _unique_names(roles.get("anchors", []), "anchors")
    groups = tuple(_unique_names(m, "reporter module") for m in roles["reporter_modules"])
    reporters = tuple(g for m in groups for g in m)
    all_roles = (*candidates, *reporters, *normalizers, *anchors)
    if not candidates or not reporters or not normalizers or len(set(all_roles)) != len(all_roles):
        raise ValueError("Candidate, reporter, anchor and normalization genes must be disjoint and unique.")
    genes = candidates + reporters
    lookup = {g: i for i, g in enumerate(genes)}
    candidate_mods = tuple(_unique_names(m, "candidate module") for m in roles.get("candidate_modules", []))
    if any(g not in candidates for m in candidate_mods for g in m):
        raise ValueError("Candidate modules must be made exclusively from candidates.")
    modules = tuple(tuple(lookup[g] for g in m) for m in (*candidate_mods, *groups))
    states = roles["states"]
    labels = tuple(_unique_names(v, "states") for v in states.values())
    schema = Schema(tuple(states), labels, genes, modules, (True,) * sum(map(len, labels)))
    return schema, candidates, tuple(modules[len(candidate_mods):])


class _AliquotRows(_Rows):
    """Honor the native splitter's boolean masks without loading an entire aliquot."""
    def __getitem__(self, mask):
        return _CountRows(self.matrix, self.selected[mask])


class _CountRows(_Rows):
    def __getitem__(self, rows):
        block = super().__getitem__(rows)
        data = block.data if sparse.issparse(block) else np.asarray(block)
        if not np.isfinite(data).all() or (data < 0).any() or (
            data.dtype.kind not in "iu" and (np.floor(data) != data).any()
        ):
            raise ValueError("Panel acquisition requires finite, nonnegative integer counts.")
        return block


def load_aliquots(path, roles, schema, *, seed, layer=None, min_cells=12):
    cache = os.environ.get("IPF_ALIQUOT_CACHE")
    if not cache:
        return _compute_aliquots(path,roles,schema,seed=seed,layer=layer,min_cells=min_cells)
    import fcntl
    from scdecode import reporters, summaries
    facts = [roles,seed,layer,min_cells,_digest(path),
             *(_digest(p) for p in [__file__,reporters.__file__,summaries.__file__])]
    key = hashlib.sha256(json.dumps(facts,sort_keys=True).encode()).hexdigest()
    directory=Path(cache)
    directory.mkdir(exist_ok=True,parents=True)
    dest=directory/(key+".npz")
    with (directory/(key+".lock")).open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as f:
                return tuple(DonorSummaries(pd.read_json(StringIO(f[prefix+"obs"].item()),orient="table"),
                                            *(f[prefix+k] for k in ("counts","mean","log_sd","dependence")))
                             for prefix in ("a_","b_"))
        parts=_compute_aliquots(path,roles,schema,seed=seed,layer=layer,min_cells=min_cells)
        save={}
        for prefix,part in zip(("a_","b_"),parts):
            save[prefix+"obs"]=part.obs.to_json(orient="table",index=False)
            for name in ("counts","mean","log_sd","dependence"):
                save[prefix+name]=getattr(part,name)
        with dest.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream,**save)
        dest.with_suffix(".tmp").replace(dest)
        return parts


def _compute_aliquots(path, roles, schema, *, seed, layer=None, min_cells=12):
    import anndata as ad

    data = ad.read_h5ad(path, backed="r")
    try:
        cov = tuple(roles.get("covariates", []))
        cols = [*UNIT_KEYS, "study", "cell_type", "state", *cov]
        if len(cols) != len(set(cols)):
            raise ValueError("Covariates must be distinct from required fields.")
        obs = data.obs[cols].copy()
        if obs[[*UNIT_KEYS, "study", "cell_type", "state"]].isna().any().any():
            raise ValueError("Missing biological unit, assignment, study, or condition.")
        if not data.obs_names.is_unique or not data.var_names.is_unique:
            raise ValueError("The standardized count matrix needs unique cell and feature IDs.")
        selected = np.flatnonzero(pd.MultiIndex.from_frame(obs[["cell_type", "state"]]).isin(schema.flat_states))
        obs = obs.iloc[selected].copy().reset_index(drop=True)
        if set(obs.species) != {"human", "mouse"} or set(obs.condition) != {0, 1}:
            raise ValueError("Each split needs human and mouse, binary disease/control condition.")
        obs["donor_id"] = obs.donor_id.astype(str)
        design = obs[["species", "donor_id", "condition", "study"]].drop_duplicates()
        if design.duplicated(["species", "donor_id"]).any():
            raise ValueError("A donor must belong to one study and arm within the IPF benchmark.")
        used = [*schema.genes, *roles["normalizers"]]
        columns = data.var_names.get_indexer(used)
        if (columns < 0).any():
            raise ValueError(f"Registered orthologs absent in {path}: {[g for g, p in zip(used, columns) if p < 0]}")
        # Source row order and seed jointly define the disjoint acquisition.
        # The discovery file digest locks both the cells and their order.
        matrix = data.X if layer is None else data.layers[layer]
        split = split_aliquots(_AliquotRows(matrix, selected), obs, schema, seed=seed,
                               gene_columns=columns[:len(schema.genes)], normalization_columns=columns[len(schema.genes):],
                               covariates=("study", *cov), min_cells=min_cells)
        return _align(split[0], split[1]), split[1]
    finally:
        data.file.close()


def _support_pair(aliquots, schema, ncandidates, covariates):
    """Apply a panel-independent finite mask to both acquisition aliquots."""
    a, b = aliquots
    for k in range(schema.n_states):
        a_deps = [i for i, edge in enumerate(schema.edges) if all(g < ncandidates for g in edge)]
        b_deps = [i for i, edge in enumerate(schema.edges) if all(g >= ncandidates for g in edge)]
        available = (np.isfinite(a.mean[:, k, :ncandidates]).all(axis=1)
                     & np.isfinite(a.log_sd[:, k, :ncandidates]).all(axis=1)
                     & np.isfinite(a.dependence[:, k, a_deps]).all(axis=1)
                     & np.isfinite(b.mean[:, k, ncandidates:]).all(axis=1)
                     & np.isfinite(b.log_sd[:, k, ncandidates:]).all(axis=1)
                     & np.isfinite(b.dependence[:, k, b_deps]).all(axis=1)
                     & b.obs.loc[:, list(covariates)].notna().all(axis=1).to_numpy())
        for part in (a, b):
            for values in (part.mean, part.log_sd, part.dependence):
                values[~available, k, :] = np.nan
    return aliquots


def _candidate_fit(a, schema, candidates, covariates):
    p = len(candidates)
    modules = tuple(m for m in schema.modules if all(i < p for i in m))
    edges = [i for i, e in enumerate(schema.edges) if all(g < p for g in e)]
    select = Schema(schema.types, schema.states, candidates, modules, schema.supported)
    subset = DonorSummaries(a.obs, a.counts, a.mean[:, :, :p], a.log_sd[:, :, :p], a.dependence[:, :, edges])
    return fit(subset, select, covariates=tuple(covariates), references=(.5,), min_donors=3)


def _read(path, columns):
    if path is None:
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(path, sep="\t", dtype={"gene": str})
    return table.loc[:, columns]


def _priority_sets(candidates, types, members, effects, native):
    members = members[["pathway", "gene"]]
    if members.isna().any().any() or members.duplicated().any() or set(members.gene) != set(candidates):
        raise ValueError("Candidate-only pathway registry must cover exactly all eligible candidate genes.")
    effects = effects.loc[effects.method.eq("pseudobulk") & effects.cell_type.isin(types)].copy()
    if not set(effects.gene) <= set(candidates) or effects.duplicated(["gene", "cell_type"]).any():
        raise ValueError("Discovery pseudobulk effects must be unique and restricted to candidates.")
    if not set(native.method) <= {"CAMO", "singIST"} or native.duplicated(["method", "cell_type", "pathway"]).any():
        raise ValueError("Expected unique CAMO or singIST discovery cell-type/pathway results.")
    if not set(native.pathway) <= set(members.pathway):
        raise ValueError("Native results include pathways outside candidate-only registry.")
    effects["priority"] = (effects.human-effects.mouse).abs()
    present = effects.groupby("gene").priority.agg(["mean", "count"])
    ranks = {"pseudobulk": present.loc[present["count"].eq(len(types)), "mean"]}
    for method in ("CAMO", "singIST"):
        table = native.loc[native.method.eq(method) & native.cell_type.isin(types)].copy()
        table["priority"] = table.value if method == "CAMO" else (table.value-100).abs()
        table["percentile"] = table.groupby("cell_type").priority.rank(method="average", pct=True)
        paths = table.groupby("pathway").percentile.agg(["mean", "count"])
        paths = paths.loc[paths["count"].eq(len(types)), "mean"].rename("priority")
        joined = members.merge(paths, on="pathway", how="left")
        scores = joined.groupby("gene").priority.agg(["mean", "count", "size"])
        ranks[method] = scores.loc[scores["count"].eq(scores["size"]), "mean"]
    return {name: sorted(values.index[np.isfinite(values.to_numpy(dtype=float))], key=lambda g: (-values[g], g))
            for name, values in ranks.items()}


def _random_panels(a, candidates, genes, size, repeats, seed):
    # Equally weighted mean of observed donor-state means within discovery.
    expression = np.nanmean(a.mean[:, :, :len(candidates)], axis=(0, 1))
    if not np.isfinite(expression).all():
        raise UnsupportedDesign("Cannot expression-match candidates without discovery expression measurements.")
    bins = pd.qcut(pd.Series(expression).rank(method="average"), 5, labels=False, duplicates="drop")
    bins = bins.fillna(0).to_numpy(dtype=int)
    counts = Counter(bins[candidates.index(g)] for g in genes)
    for i in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([seed, size, i]))
        selected = []
        for level, n in sorted(counts.items()):
            selected.extend(rng.choice(np.flatnonzero(bins == level), n, replace=False))
        yield {"method": f"random_{i:03d}", "genes": sorted(candidates[j] for j in selected),
               "status": "frozen", "seed_index": i}


def freeze(discovery, roles, members, effects, native, *, sizes=(5, 10, 20), repeats=100, seed=42, layer=None):
    schema, candidates, _ = roles_schema(roles)
    if repeats < 0 or seed < 0 or not sizes or any(k < 1 for k in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("Supply distinct positive panel budgets and nonnegative seed and random panel count.")
    cov = tuple(roles.get("covariates", []))
    a, _ = _support_pair(load_aliquots(discovery, roles, schema, seed=seed, layer=layer), schema, len(candidates), cov)
    fit_model = _candidate_fit(a, schema, candidates, cov)
    ranks = _priority_sets(candidates, schema.types, members, effects, native)
    frontier = panel_frontier(fit_model.primary, sizes, candidate_genes=range(len(candidates)), denominator="molecular")
    entries = []
    for size in sizes:
        solution = frontier[size]
        direct = [candidates[i] for i in solution.genes or ()]
        selections = [{"method": "scDECODE", "genes": direct, "solver_status": solution.status,
                       "direct_molecular_coverage": solution.objective,
                       "status": "frozen" if len(direct) == size else "cannot_fill_budget"}]
        for method, ordered in ranks.items():
            chosen = ordered[:size]
            selections.append({"method": method, "genes": chosen, "scorable_candidates": len(ordered),
                               "status": "frozen" if len(chosen) == size else "cannot_fill_budget"})
        if len(direct) == size:
            selections.extend(_random_panels(a, candidates, direct, size, repeats, seed))
        entries.extend(dict(budget=size, **record) for record in selections)
    return {"format_version": 1, "discovery_sha256": _digest(discovery), "roles": roles, "seed": seed, "layer": layer,
            "alpha": .1, "minimum_cells_per_aliquot_state": 12, "primary_budget": PRIMARY,
            "discovery_subjects": a.obs[[*UNIT_KEYS, "study"]].to_dict("records"), "panels": entries,
            "candidate_count": len(candidates), "random_count_requested_per_budget": repeats,
            "species_order": list(fit_model.species)}


def _score(training, validation, schema, panel, modules, covariates, capture):
    result = evaluate_reporter_panel(training, validation, schema, panel, modules,
                                     alpha=.1, n_resamples=0, min_donors=3, capture_coordinates=capture,
                                     covariates=covariates)
    score = result.scores["overall"]
    if not capture:
        return score["prediction_error"], score["baseline_error"]
    coordinates = pd.DataFrame(result.coordinates)
    if coordinates.empty:
        raise UnsupportedDesign("No molecular reporter coordinates were measured.")
    coords = coordinates.loc[coordinates.source.eq("overall")].copy()
    coords["family"] = coords.coordinate.str.rsplit(" / ", n=1).str[-1]
    coords["squared_error"] = (coords.observed-coords.reconstructed)**2
    coords["baseline_squared_error"] = (coords.observed-coords.baseline)**2
    if not np.isclose(coords.squared_error.sum(), score["prediction_error"]) or not np.isclose(
            coords.baseline_squared_error.sum(), score["baseline_error"]):
        raise RuntimeError("Overall and molecular reporter errors failed their closure check.")
    return score, coords, result.states


def _matched_draw(validation, rng):
    a, b = validation
    n = len(b.obs)
    tagged = b.take(np.arange(n), obs=b.obs.assign(_ipf_idx=np.arange(n)))
    draw = resample_donors(tagged, rng)
    rows = draw.obs["_ipf_idx"].to_numpy()
    return tuple(part.take(rows, obs=draw.obs.drop(columns=["_ipf_idx"]).copy()) for part in (a, b))


def _init_errors(training, validation, schema, selectors, modules, cov):
    global _ERROR_INPUTS
    _ERROR_INPUTS=(training, validation, schema, selectors, modules, cov)


def _resampled_errors(plan):
    training,validation,schema,selectors,modules,cov=_ERROR_INPUTS
    indices,copies=plan
    obs=validation[1].obs.iloc[indices].reset_index(drop=True).assign(donor_id=copies)
    draw=tuple(part.take(indices,obs=obs) for part in validation)
    try:
        return {method:_score(training,draw,schema,panel,modules,cov,False)
                for method,panel in selectors.items()},None
    except UnsupportedDesign as error:
        return {},str(error)


def _plans(obs,rng,draws):
    # Same cluster ordering, RNG calls, and relabeling as native resample_donors.
    strata=_cluster_strata(obs,"study")
    for _ in range(draws):
        blocks=[groups[j] for groups in strata for j in rng.integers(0,len(groups),size=len(groups))]
        yield np.concatenate(blocks), np.repeat(np.arange(len(blocks)),[len(b) for b in blocks])


def evaluate(lock, discovery, test, *, draws=499, test_split_seed=None, workers=1):
    from dataclasses import replace

    if lock.get("format_version") != 1 or lock["alpha"] != .1 or lock["minimum_cells_per_aliquot_state"] != 12:
        raise ValueError("Unrecognized frozen panel experiment.")
    if draws < 0 or _digest(discovery) != lock["discovery_sha256"]:
        raise ValueError("Invalid resample count or discovery file differs from the frozen training cohort.")
    roles = lock["roles"]
    schema, candidates, modules = roles_schema(roles)
    seed = lock["seed"]
    test_seed = seed+1 if test_split_seed is None else test_split_seed
    cov = tuple(roles.get("covariates", []))
    training, validation = [_support_pair(load_aliquots(path, roles, schema, seed=split_seed, layer=lock["layer"]),
                                          schema, len(candidates), cov)
                            for path, split_seed in ((discovery, seed), (test, test_seed))]
    donor_key = ["species", "donor_id"]
    if set(training[0].obs[donor_key].itertuples(index=False, name=None)) & set(
            validation[0].obs[donor_key].itertuples(index=False, name=None)):
        raise ValueError("A biological unit occurs in both discovery and external replication.")
    states = []
    supported = []
    for k, (cell, state) in enumerate(schema.flat_states):
        ok = True
        for source, (a, b) in (("discovery", training), ("replication", validation)):
            included = np.isfinite(a.mean[:, k, 0]) & np.isfinite(b.mean[:, k, -1])
            counts = a.obs.loc[included].groupby(["species", "condition"], observed=True).donor_id.nunique()
            for species in ("human", "mouse"):
                for arm in (0, 1):
                    n = int(counts.get((species, arm), 0))
                    states.append(dict(split=source, cell_type=cell, state=state, species=species, condition=arm,
                                       eligible_donors=n))
                    if source == "discovery":
                        ok &= n >= 3
        supported.append(ok)
    # Freeze the donor-supported state universe to discovery. The native fixed
    # metric subsequently rejects a lost state rather than changing the target.
    schema = replace(schema, supported=tuple(supported))
    tested_panels = {}
    rows, families, coordinates, state_gains = [], [], [], []
    reference_coords = None
    seen_keys = set()
    for record in lock["panels"]:
        method, k, genes = record["method"], record["budget"], record["genes"]
        key = (method, k)
        if key in seen_keys or len(set(genes)) != len(genes) or not set(genes) <= set(candidates):
            raise ValueError("Duplicated or ineligible frozen panel.")
        seen_keys.add(key)
        row = dict(method=method, budget=k, genes="|".join(genes), status=record["status"])
        rows.append(row)
        if record["status"] != "frozen":
            continue
        if len(genes) != k:
            raise ValueError("Frozen selector failed its declared budget.")
        indices = tuple(candidates.index(g) for g in genes)
        try:
            if not any(schema.supported):
                raise UnsupportedDesign("No jointly supported reporter state in discovery.")
            score, coords, state_info = _score(training, validation, schema, indices, modules, cov, True)
        except UnsupportedDesign as error:
            row.update(status="unsupported", reason=str(error))
            continue
        identity = coords.set_index("coordinate")[["observed", "baseline"]].sort_index()
        if reference_coords is None:
            reference_coords = identity
        elif not reference_coords.index.equals(identity.index) or not np.allclose(reference_coords, identity):
            raise RuntimeError("Selectors received different reporter targets or design-only predictions.")
        row.update(status="scored", E=score["prediction_error"], E0=score["baseline_error"],
                   gain=score["relative_improvement"])
        tested_panels[key] = indices
        by_family = coords.groupby("family")[["squared_error", "baseline_squared_error"]].sum()
        families.extend(dict(method=method, budget=k, family=family, E=value.squared_error,
                             E0=value.baseline_squared_error) for family, value in by_family.iterrows())
        if method in CORE:
            coordinates.extend(coords.assign(method=method, budget=k).to_dict("records"))
            state_gains.extend(dict(method=method, budget=k, cell_type=cell, state=state, **values)
                               for (cell, state), values in state_info.items())
    losses = {row["method"]: (row["E"], row["E0"]) for row in rows
              if row["budget"] == PRIMARY and row["status"] == "scored"}
    available = [method for method in CORE if method in losses]
    labels = [*CORE[1:], "design_only"]
    def gaps(errors):
        gaps = {}
        if "scDECODE" in errors:
            sc, base = errors["scDECODE"]
            for name in CORE[1:]:
                if name in errors:
                    gaps[name] = errors[name][0]-sc
            gaps["design_only"] = base-sc
        return gaps
    points = gaps(losses)
    rng = np.random.default_rng(np.random.SeedSequence([seed, test_seed, 420]))
    samples = {key: [] for key in labels}
    failures = Counter()
    if points and draws:
        from concurrent.futures import ProcessPoolExecutor
        from contextlib import nullcontext
        from multiprocessing import get_context
        if workers<1:
            raise ValueError("workers must be at least one")
        opts=(training,validation,schema,{name:tested_panels[name,PRIMARY] for name in available},modules,cov)
        _init_errors(*opts)
        plans=_plans(validation[1].obs,rng,draws)
        pool=(ProcessPoolExecutor(workers,mp_context=get_context("fork"),initializer=_init_errors,initargs=opts)
              if workers>1 else nullcontext(None))
        with pool as executor:
            outcomes=executor.map(_resampled_errors,plans,chunksize=5) if executor else map(_resampled_errors,plans)
            for errors,reason in outcomes:
                if reason:
                    failures[reason]+=1
                    continue
                for name,value in gaps(errors).items():
                    samples[name].append(value)
    contrasts = []
    for name in labels:
        values = samples[name]
        interval = [None, None]
        if len(values) >= max(200, .9*draws):
            tail = .05/(2*len(labels))
            interval = np.quantile(values, [tail, 1-tail]).tolist()
        contrasts.append(dict(comparator=name, estimate=points.get(name), lower=interval[0], upper=interval[1],
                              valid_draws=len(values), planned_draws=draws))
    return {
        "decision": "descriptive_uncalibrated" if len(points) == 4 else "inconclusive_incomplete_primary_comparison",
        "primary_budget": PRIMARY, "ridge_alpha": .1, "split_seed_discovery": seed, "split_seed_test": test_seed,
        "test_sha256": _digest(test), "conditional_on_frozen_discovery": True,
        "interval_method": "paired biological-unit percentile bootstrap; simultaneous Bonferroni across four contrasts",
        "invalid_draws": dict(failures), "all_four_numerical_lower_bounds_positive": all(
            row["lower"] is not None and row["lower"] > 0 for row in contrasts),
    }, {
        "panels": rows, "family_losses": families, "coordinates": coordinates, "state_gains": state_gains,
        "state_support": states, "paired_primary": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("freeze")
    testing = commands.add_parser("evaluate")
    for sub in (train, testing):
        sub.add_argument("--discovery", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    for key in ("roles", "members", "effects", "native"):
        train.add_argument(f"--{key}", type=Path, required=key in {"roles", "members"})
    train.add_argument("--sizes", nargs="+", type=int, default=[5, 10, 20])
    train.add_argument("--random-panels", type=int, default=100)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--layer")
    testing.add_argument("--lock", type=Path, required=True)
    testing.add_argument("--test", type=Path, required=True)
    testing.add_argument("--workers", type=int, default=1)
    testing.add_argument("--draws", type=int, default=499)
    testing.add_argument("--test-split-seed", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        if args.output.exists():
            raise FileExistsError(f"Frozen output already exists: {args.output}")
        lock = freeze(args.discovery, json.loads(args.roles.read_text()), _read(args.members, ["pathway", "gene"]),
                      _read(args.effects, ["method", "cell_type", "gene", "human", "mouse"]),
                      _read(args.native, ["method", "cell_type", "pathway", "value"]),
                      sizes=args.sizes, repeats=args.random_panels, seed=args.seed, layer=args.layer)
        lock["priority_input_sha256"] = {k: _digest(getattr(args, k)) for k in ("members", "effects", "native")
                                         if getattr(args, k) is not None}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            handle.write(json.dumps(lock, indent=2, allow_nan=False)+"\n")
    else:
        summary, tables = evaluate(json.loads(args.lock.read_text()), args.discovery, args.test, draws=args.draws,
                                   test_split_seed=args.test_split_seed, workers=args.workers)
        args.output.mkdir(parents=True, exist_ok=True)
        for key, rows in tables.items():
            pd.DataFrame(rows).to_csv(args.output / f"{key}.tsv", sep="\t", index=False)
        (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
