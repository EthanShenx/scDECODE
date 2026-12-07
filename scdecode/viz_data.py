"""Convert fitted and saved Python estimates to the visualization data contract."""

from collections import defaultdict
from hashlib import sha256
from itertools import product
import json

import numpy as np

from .core import SOURCES, _correlation_edges, difference, reference, transport_response
from .viz import SCHEMA_VERSION


SQUARED = "Squared discordance (frozen metric)"
CONDITIONS = ("Control", "Disease")
OVERALL = "overall"


def schema_label_orders(species, schema):
    """Use the same palette registry for every plot derived from a fitted schema."""
    return {"species": list(species), "condition": list(CONDITIONS),
            "cell_type": list(schema.types),
            "state": list(dict.fromkeys(label for _, label in schema.flat_states))}


def _collector(comparison):
    tables = defaultdict(list)

    def put(table, **row):
        tables[table].append({"comparison": comparison, **row})

    return tables, put


def metric_coordinates(schema, owners, families):
    """Decode the named state block of each coordinate of the frozen metric."""
    supported = [i for i, flag in enumerate(schema.supported) if flag]
    positions = {family: 0 for family in dict.fromkeys(families)}
    sizes = {family: families.count(family) // len(supported) for family in positions
             if family != "occupancy" and supported}
    modules = {i: f"Module {k + 1}" for k, group in enumerate(schema.modules) for i in group}
    for owner, family in zip(owners, families, strict=True):
        index = positions[family]
        positions[family] += 1
        state_index = index if family == "occupancy" else supported[index // sizes[family]]
        kind, state = schema.flat_states[state_index]
        genes = tuple(schema.genes[i] for i in owner)
        yield state_index, kind, state, genes, family, modules.get(owner[0]) if owner else None


def _vector_tables(result, put, *, include=None):
    schema = result.metric.schema
    include = {"attribution", "gene_free", "contextual_sources", "network", "interactions"} if include is None else include
    contextual = defaultdict(float)
    attribution = defaultdict(float)
    occupancy = defaultdict(float)
    for i, (_, cell_type, state, genes, family, module) in enumerate(
        metric_coordinates(schema, result.metric.owners, result.metric.families)
    ):
        d = result.delta[i]
        owned_genes = genes if "attribution" in include else ()
        for name, vector in result.source_vectors.items():
            signed = float(d * vector[i])
            for kind, label in ((cell_type, state), (cell_type, OVERALL), (OVERALL, OVERALL)):
                if "contextual_sources" in include:
                    contextual[kind, label, name] += signed
                if not genes and "gene_free" in include:
                    occupancy[kind, label, name] += signed
                for gene in owned_genes:
                    attribution[kind, label, name, gene, module] += signed / len(genes)
        for gene in owned_genes:
            for kind, label in ((cell_type, state), (cell_type, OVERALL), (OVERALL, OVERALL)):
                attribution[kind, label, OVERALL, gene, module] += float(d*d) / len(genes)
        if family == "dependence" and "network" in include:
            for name in (*SOURCES, OVERALL):
                vector = result.delta if name == OVERALL else result.source_vectors[name]
                put("network", cell_type=cell_type, state=state, gene=genes[0], gene_b=genes[1], module=module,
                    estimate=float(d * vector[i]), magnitude=float(abs(d)), source=name)
    state_support = dict(zip(schema.flat_states, schema.supported, strict=True))
    for (cell_type, state, source), estimate in contextual.items():
        supported = state_support.get((cell_type, state))
        status = "supported"
        if supported is False and source in SOURCES[2:]:
            status, estimate = "unsupported", None
        elif state == OVERALL and any(kind == cell_type and not flag for (kind, _), flag in state_support.items()):
            status = "partial"
        put("contextual_sources", cell_type=cell_type, state=state, source=source, estimate=estimate, status=status)
    for (cell_type, state, source, gene, module), estimate in attribution.items():
        put("attribution", cell_type=cell_type, state=state, source=source, gene=gene, module=module,
            estimate=estimate, lower=None, upper=None)
    for (cell_type, state, source), estimate in occupancy.items():
        put("gene_free", cell_type=cell_type, state=state, source=source, estimate=estimate)
    if "interactions" in include:
        _factorial_projections(result, put)


def _factorial_projections(result, put):
    for terms, vector in result.factorial_interactions.items():
        _interaction(put, terms, float(result.delta @ vector), "Factorial projection on total")


def _interaction(put, terms, estimate, statistic):
    put("interactions", source_a=terms[0], source_b=terms[1] if len(terms) > 1 else None,
        terms=" × ".join(terms), order=len(terms), estimate=estimate, statistic=statistic)


def _source_rows(put, contributions, shares, intervals, status):
    for source, value in contributions.items():
        lower, upper = intervals.get(source, (None, None))
        share = shares.get(source)
        put("sources", source=source, estimate=value, lower=lower, upper=upper, share=share, status=status,
            cell_type=OVERALL, state=OVERALL)


def _reference_tables(record, put):
    refs = record["references"]
    balanced = refs.get("0.5", next(iter(refs.values())))
    infer = record.get("inference") or {}
    ci = infer.get("confidence") or {}
    status = infer.get("status") or record.get("status", "descriptive")
    low, high = ci.get("energy", (None, None))
    metric = record.get("metric")
    metric_id = (sha256(json.dumps([record["schema"], metric], sort_keys=True).encode()).hexdigest()[:8]
                 if metric else None)
    put("scores", cell_type=OVERALL, state=OVERALL, estimate=balanced["energy"], lower=low,
        upper=high, status=status, scale=SQUARED, metric_id=metric_id)
    _source_rows(put, balanced["signed_source_energy"], balanced.get("signed_shares") or {},
                 ci.get("signed_contributions", {}), status)
    species = record["species_order"]
    for label, point in refs.items():
        weight = float(label)
        name = {0: species[1], .5: "Balanced", 1: species[0]}.get(weight, f"{100*weight:g}% {species[0]}")
        interval = (infer.get("reference_intervals") or {}).get(label, (None, None))
        put("references", weight=weight, reference=name, source=OVERALL, value=point["energy"],
            lower=interval[0], upper=interval[1], status=status)
        for source, value in point["signed_source_energy"].items():
            low, high = (ci.get("signed_contributions", {}).get(source, (None, None)) if weight == .5 else (None, None))
            put("references", weight=weight, reference=name, source=source, value=value, lower=low, upper=high, status=status)
    for term, estimate in balanced.get("pairwise_energy_interactions", {}).items():
        _interaction(put, term.split(" / "), estimate, "Shapley energy cross term")
    for term, estimate in balanced.get("factorial_interaction_energies", {}).items():
        _interaction(put, term.split(" / "), estimate, "Factorial vector norm squared")


def _gene_fields(schema):
    module_for = {i: f"Module {k + 1}" for k, module in enumerate(schema.modules) for i in module}
    for family, title, array in (
        ("mean", "Mean normalized expression", "mean"),
        ("variability", "Log standard deviation", "log_sd"),
        ("dependence", "Pearson correlation", "dependence"),
    ):
        pairs = [(i, None) for i in range(len(schema.genes))] if family != "dependence" else schema.edges
        for i, (a, b) in enumerate(pairs):
            yield family, title, array, i, a, b, module_for.get(a)


def _donor_labels(obs):
    units = defaultdict(set)
    for species, donor in zip(obs.species, obs.donor_id, strict=True):
        units[species].add(str(donor))
    return {(species, donor): f"D{position:02d}"
            for species, donors in units.items() for position, donor in enumerate(sorted(donors), 1)}


def _response_tables(fitted, summaries, put, *, weight=0.5, include=None):
    sp = fitted.species
    control = fitted.controls
    arms = {species: (control[species], fitted.cases[species]) for species in sp}
    if include is None or "profiles" in include:
        starting = control if fitted.fixed_controls is None else fitted.fixed_controls
        shared = reference(starting[sp[0]], starting[sp[1]], weight=weight)
        for species, (original, disease) in arms.items():
            change = difference(disease, original, transport=fitted.transport)
            target, _ = transport_response(shared, change, fitted.transport)
            arms[species] = (original, disease, shared, target)
    _arm_tables(fitted.schema, sp, arms, summaries, put, include=include)


def _arm_tables(schema, sp, arms, summaries, put, *, include=None):
    """Extract comparable molecular coordinates from original and optional transported arms."""
    include = {"responses", "profiles", "correlations"} if include is None else include
    gene_fields = tuple(field for field in _gene_fields(schema)
                       if "responses" in include or "profiles" in include or field[0] == "dependence")
    unit_labels = _donor_labels(summaries.obs) if summaries is not None else {}
    rows = {s: np.flatnonzero(summaries.obs.species.eq(s)) for s in sp} if summaries is not None else {}
    arm_r = {s: [_correlation_edges(p.dependence, schema.modules) for p in profiles]
             for s, profiles in arms.items()}
    for index, (kind, state) in enumerate(schema.flat_states):
        supported = schema.supported[index]
        for family, scale, arr, i, a, b, module in gene_fields:
            gene = schema.genes[a]
            other = None if b is None else schema.genes[b]
            identifiers = {"cell_type": kind, "state": state, "gene": gene, "gene_b": other,
                           "module": module, "component": family, "scale": scale}
            responses = []
            for species in sp:
                parameters = arms[species]
                values = [float(arm_r[species][arm][index, i] if b is not None else getattr(parameter, arr)[index, i])
                          for arm, parameter in enumerate(parameters)] if supported else [None] * 4
                if supported:
                    if "profiles" in include:
                        for arm, estimate in enumerate(values):
                            put("profiles", **identifiers, species=species, profile="original" if arm < 2 else "transported",
                                condition=CONDITIONS[arm % 2], estimate=estimate, lower=None, upper=None, donor=None, value=None)
                    responses.append(values[1] - values[0])
                    if "profiles" in include and summaries is not None and b is None:
                        for row in rows[species]:
                            value = getattr(summaries, arr)[row, index, i]
                            if np.isfinite(value):
                                obs = summaries.obs.iloc[row]
                                put("profiles", **identifiers, species=species, profile="original",
                                    condition=CONDITIONS[obs.condition], estimate=None, lower=None, upper=None,
                                    donor=unit_labels[species, str(obs.donor_id)], value=float(value))
                else:
                    responses.append(None)
            if supported and "responses" in include:
                put("responses", **identifiers, species_a=sp[0], species_b=sp[1],
                    response_a=responses[0], response_b=responses[1],
                    highlight=bool(responses[0] * responses[1] < 0))
            if b is not None and "correlations" in include:
                values = responses + ([responses[0] - responses[1]] if supported else [None])
                for species, estimate in zip((*sp, "Difference"), values, strict=True):
                    put("correlations", **identifiers, panel=species, species_a=sp[0], species_b=sp[1], estimate=estimate,
                        status="supported" if supported else "unsupported", order_a=a, order_b=b)


def _composition_support(fitted, summaries, put):
    schema = fitted.schema
    for i, (kind, state) in enumerate(schema.flat_states):
        for species in fitted.species:
            counts = fitted.support[species]["molecular_state_arms"][i]
            for arm, condition in enumerate(CONDITIONS):
                eligible = summaries.obs.species.eq(species) & summaries.obs.condition.eq(arm)
                cells = summaries.counts[eligible, i]
                observed = int(np.count_nonzero(cells))
                status = "supported" if schema.supported[i] else "unsupported"
                if "unresolved" in state.casefold():
                    status = "unresolved"
                if observed == 0 and status == "unsupported":
                    status = "undetected"
                put("support", cell_type=kind, state=state, species=species, condition=condition,
                    donors=observed, molecular_donors=None if counts is None else counts[arm],
                    cells=int(cells.sum()), minimum_donors=fitted.min_donors, status=status,
                    details="Within-subtype molecular support recorded separately from observed subtype occupancy.")
    _composition_rows(summaries, schema, put)


def _composition_rows(summaries, schema, put, *, include_states=True):
    """Write donor fractions and donor-weighted means on the registered state axes."""
    types = dict(zip(schema.types, schema.states, strict=True))
    points = defaultdict(list)
    unit_labels = _donor_labels(summaries.obs)
    for row, info in enumerate(summaries.obs.itertuples()):
        cursor = 0
        total = int(summaries.counts[row].sum())
        for kind, states in types.items():
            masses = summaries.counts[row, cursor:cursor+len(states)]
            cursor += len(states)
            parent = int(sum(masses))
            group = [("type", kind, OVERALL, parent / total)]
            if parent and include_states:
                group.extend(("state", kind, state, int(n) / parent) for state, n in zip(states, masses))
            for level, c_type, label, fraction in group:
                common = (info.species, CONDITIONS[info.condition], c_type, label, level)
                points[common].append(fraction)
                put("composition", species=info.species, condition=CONDITIONS[info.condition],
                    donor=unit_labels[info.species, str(info.donor_id)],
                    cell_type=c_type, state=label, level=level, fraction=fraction, view="donor")
    for (species, condition, cell_type, state, level), values in points.items():
        put("composition", species=species, condition=condition, donor="Group average", cell_type=cell_type,
            state=state, level=level, fraction=float(np.mean(values)), view="group", donors=len(values))


def fitted_plot_tables(fitted, summaries, record, comparison):
    """Extract named scientific coordinates from an existing in-memory fit."""
    tables, put = _collector(comparison)
    _reference_tables(record, put)
    tables["scores"][0]["metric_id"] = sha256(
        repr((fitted.schema, fitted.metric.owners, fitted.metric.families)).encode()
        + np.asarray(fitted.metric.weights, dtype="<f8").tobytes()
    ).hexdigest()[:8]
    _vector_tables(fitted.primary, put)
    _response_tables(fitted, summaries, put)
    if summaries is not None:
        _composition_support(fitted, summaries, put)
    return dict(tables)


def embedding_table(obs, features, comparison, *, statuses=None, seed=42, cap=35,
                    discovery=None, shown=None, include_row_index=False):
    """Fit one donor-balanced control PCA and project all four groups onto it."""
    rng = np.random.default_rng(seed)
    features = np.asarray(features, dtype=float)
    if features.shape[0] != len(obs) or features.shape[1] < 2 or not np.isfinite(features).all():
        raise ValueError("Embedding requires aligned finite matrices with at least two features.")
    obs = obs.reset_index(drop=True)
    discover = np.ones(len(obs), dtype=bool) if discovery is None else np.asarray(discovery, dtype=bool)
    display = np.ones(len(obs), dtype=bool) if shown is None else np.asarray(shown, dtype=bool)
    control = obs.loc[obs.condition.eq(0) & discover]
    blocks = control.groupby(["species", "donor_id"], observed=True).groups
    if set(control.species) != set(obs.species):
        raise ValueError("Frozen embedding requires controls from both species.")
    selected = []
    weights = []
    for (species, donor), rows in blocks.items():
        chosen = rng.choice(rows, size=min(len(rows), 200), replace=False)
        selected.extend(chosen)
        n_species = sum(label == species for label, _ in blocks)
        weights.extend([1 / (n_species * len(chosen))] * len(chosen))
    train = features[selected]
    center = np.average(train, axis=0, weights=weights)
    sd = np.sqrt(np.average((train - center)**2, axis=0, weights=weights))
    sd[sd == 0] = 1
    _, _, axes = np.linalg.svd((train - center) / sd * np.sqrt(weights)[:, None], full_matrices=False)
    axes = axes[:2]
    axes *= np.sign(axes[np.arange(2), np.abs(axes).argmax(axis=1)])[:, None]
    coordinates = ((features - center) / sd) @ axes.T
    result = []
    unit_labels = _donor_labels(obs)
    for _, rows in obs.loc[display].groupby(["species", "condition", "donor_id", "cell_type", "state"],
                                          observed=True).groups.items():
        for row in rng.choice(rows, size=min(cap, len(rows)), replace=False):
            info = obs.iloc[row]
            status = (statuses or {}).get(info.state, "unresolved" if "unresolved" in info.state else "annotated")
            result.append({"comparison": comparison, "species": info.species, "condition": CONDITIONS[info.condition],
                           "donor": unit_labels[info.species, str(info.donor_id)], "cell_type": info.cell_type, "state": info.state,
                           "x": float(coordinates[row, 0]), "y": float(coordinates[row, 1]), "status": status})
            if include_row_index:
                result[-1]["retained_cell_row"] = int(row)
    return result


def state_plot_tables(model, occupancy, observed, features, comparison, *, discovery=None):
    """Serialize held-out occupancy, anchor coordinates, and vetted matches."""
    tables, put = _collector(comparison)
    a, b = model.species_names
    for kind, lineage in model.lineages.items():
        for left, right in (lineage.healthy, lineage.novel):
            l = {template.label: template for template in left}
            r = {template.label: template for template in right}
            for label in sorted(l.keys() | r.keys()):
                status = "reciprocal match" if label in l and label in r else "unmatched"
                put("matching", cell_type=kind, state_a=label if label in l else "Unmatched • none",
                    state_b=label if label in r else "Unmatched • none", species_a=a, species_b=b, weight=1.,
                    status=status, weight_scale="One unit per discovered subtype correspondence")
    _occupancy_tables(occupancy, put, status_by_label=model.status_by_label)
    tables["embedding"] = embedding_table(observed, features, comparison, statuses=model.status_by_label,
                                          discovery=discovery, shown=None if discovery is None else ~discovery)
    return dict(tables)


def _legacy_atlas(record, put, include_profiles=True):
    for datum in record.get("direct_attribution", ()):
        gene = datum["gene"]
        for source, estimate in {**datum["source_energy"], OVERALL: datum["energy"]}.items():
            put("attribution", cell_type=OVERALL, state=OVERALL, source=source, gene=gene, estimate=estimate,
                lower=None, upper=None, module=None)
    if include_profiles and record.get("occupancy"):
        _occupancy_tables(record["occupancy"], put)


def _occupancy_tables(records, put, *, status_by_label=None):
    by_type = {(r["species"], r["cell_type"], r["state"]): r for r in records if int(r["condition"]) == 0}
    for row in records:
        species, kind, state, arm = row["species"], row["cell_type"], row["state"], int(row["condition"])
        n = row.get("donors") or 0
        estimate = row.get("occupancy")
        label = (status_by_label or {}).get(state, state)
        if n == 0:
            status = "insufficient sampling"
        elif row.get("low_occupancy"):
            status = "practical absence"
        elif not row.get("detecting_donors"):
            status = "undetected"
        elif "unresolved" in label:
            status = "unresolved"
        elif "unmatched" in label:
            status = "unmatched"
        else:
            status = "detected"
        if estimate is not None:
            put("composition", species=species, condition=CONDITIONS[arm], donor="Group average",
                cell_type=kind, state=state, fraction=estimate, level="state", view="group", donors=n)
        if arm and ("novel" in label or "unmatched" in label or "unresolved" in label):
            baseline = by_type.get((species, kind, state), {}).get("occupancy")
            change = estimate - baseline if estimate is not None and baseline is not None else None
            put("emergent", species=species, cell_type=kind, state=state, estimate=change,
                lower=row.get("response_lower"), upper=row.get("response_upper"), status=status, donors=n)
        put("support", species=species, cell_type=kind, state=state, condition=CONDITIONS[arm],
            donors=row.get("detecting_donors"), status=status, cells=row.get("cells"),
            cell_count_scope="parent_type", sampling_donors=n, details="Occupancy detection audit")


def _legacy_panels(record, put):
    eligible = []
    for key, row in record.get("fixed_panel_validation", {}).items():
        measure = row.get("independent_reporter_evaluation") or {}
        gain = (measure.get("sources", {}).get(OVERALL) or {}).get("relative_improvement")
        direct = row.get("molecular_coverage")
        if gain is not None and direct is not None:
            lo, hi = measure.get("intervals", {}).get(OVERALL) or (None, None)
            eligible.append({"panel": key, "kind": key, "size": len(row["selected"]), "coverage": direct,
                             "improvement": gain, "lower": lo, "upper": hi, "phase": "Held-out"})
        for coordinate in measure.get("coordinates", ()):
            put("reconstruction", panel=key, **coordinate)
    for row in _panel_pareto_rows(eligible):
        put("panel_pareto", **row)


def _panel_pareto_rows(eligible):
    """Compare coverage and held-out improvement at equal or smaller panel size."""
    for row in eligible:
        dominated = any(other["coverage"] >= row["coverage"] and other["improvement"] >= row["improvement"]
                        and other["size"] <= row["size"] and
                        (other["coverage"], other["improvement"], other["size"]) != (row["coverage"], row["improvement"], row["size"])
                        for other in eligible)
        yield {**row, "pareto": not dominated}


def _limits(row, key):
    pair = row.get(key)
    return (None, None) if pair is None else pair


def _population_component_rows(put, table, rows, confidence, **context):
    rows = [r for r in rows if r.get("component_status") != "outside_measured_depth"]
    parents = {r.get("parent") for r in rows}
    leaves = {r["key"] for r in rows if r["key"] != "total" and r["key"] not in parents}
    finite = any(r.get("finite_sample_interval") is not None for r in rows)
    for row in rows:
        lo, hi = _limits(row, "fitted_bounds")
        share_lo, share_hi = _limits(row, "percent_of_total_bounds")
        finite_lo, finite_hi = _limits(row, "finite_sample_interval")
        direct_lo, direct_hi = _limits(row, "direct_interval")
        finite_share_lo, finite_share_hi = _limits(row, "finite_sample_percent_bounds")
        direct_share_lo, direct_share_hi = _limits(row, "direct_percent_bounds")
        interval_lo, interval_hi = (finite_lo, finite_hi) if finite else (direct_lo, direct_hi)
        method = "Finite-sample" if finite else "Direct"
        key = row["key"]
        put(table, key=key, source=key, label=row["label"], parent=row.get("parent"),
            is_leaf=key in leaves, leaf_count=len(leaves),
            estimate=row.get("estimate"), fitted_low=lo, fitted_high=hi,
            share=row.get("percent_of_total"), share_low=share_lo, share_high=share_hi,
            confidence=confidence, interval_low=interval_lo, interval_high=interval_hi,
            interval_method=method if interval_lo is not None and interval_hi is not None else None,
            finite_sample_low=finite_lo, finite_sample_high=finite_hi, direct_low=direct_lo, direct_high=direct_hi,
            finite_sample_share_low=finite_share_lo, finite_sample_share_high=finite_share_hi,
            direct_share_low=direct_share_lo, direct_share_high=direct_share_hi, **context)


def _population_location_rows(put, mapping, level, locations, rows):
    """Use the additive terms recorded at this annotation level in this mapping."""
    if not locations:
        return
    terms = {r["key"]: r for r in rows if r.get("component_status") != "outside_measured_depth"}
    children = [k for k, r in terms.items() if r.get("parent") == "molecular"]
    recorded = {k for loc in locations for k in loc["energies"]}
    molecular = children if children and set(children) <= recorded else ["molecular"]
    abundance = ["type", "within_type"] if level == "type" and {"type", "within_type"} <= recorded else ["occupancy"]
    for loc in locations:
        kind = loc["type"]
        label = loc["label"] if level == "state" else kind
        for key in (*abundance, *molecular):
            term = terms.get(key)
            if term is None:
                continue
            energy = loc["energies"].get(key) or {}
            lo, hi = _limits(energy, "fitted_bounds")
            put("population_locations", mapping=mapping, level=level, cell_type=kind,
                state=label.removeprefix(f"{kind} / ") if level == "state" else None,
                state_label=label, state_index=loc.get("state_index"), key=key, source=key,
                label=term["label"], parent=term.get("parent"), estimate=energy.get("estimate"),
                fitted_low=lo, fitted_high=hi)


def _population_bundle(record):
    from .population_decomposition import build_population_decomposition

    summary = record.get("decomposition") or build_population_decomposition(record)
    species = list(dict.fromkeys(a[0] for a in record.get("arm_order", ())))
    comparison = record.get("comparison") or " vs ".join(species) or "Population fit"
    confidence = summary.get("confidence")
    tables, put = _collector(comparison)
    _population_component_rows(put, "population_components", summary["rows"], confidence)
    for mapping, detail in summary.get("by_mapping", {}).items():
        for resolution, field in (("common", "rows"), ("fine", "fine_rows")):
            _population_component_rows(put, "population_mapping_components", detail.get(field, []), confidence,
                                       mapping=mapping, resolution=resolution)
        for level in ("type", "state"):
            _population_location_rows(put, mapping, level, detail.get(f"by_{level}", []),
                                      detail.get("rows", summary["rows"]))
    return {"schema_version": SCHEMA_VERSION, "metadata": {"comparisons": {comparison: {"species": species}}},
            "tables": dict(tables)}


def adapt_saved_result(record, path):
    """Read older JSON without guessing measurements that were never saved."""
    if not isinstance(record, dict):
        return None
    if record.get("method") == "labelled_population_hellinger":
        return _population_bundle(record)
    if {"species_order", "schema", "references"} <= record.keys():
        default_comparison = ("Psoriasis atlas feasibility" if path.name == "atlas_feasibility.json"
                              else " vs ".join(record["species_order"]))
        comparison = record.get("comparison", default_comparison)
        tables, put = _collector(comparison)
        _reference_tables(record, put)
        _legacy_atlas(record, put)
        states = {(kind, state): i for i, (kind, state) in enumerate(
            (kind, state) for kind, labels in zip(record["schema"]["types"], record["schema"]["states"])
            for state in labels
        )}
        for row in tables["support"]:
            index = states.get((row["cell_type"], row["state"]))
            entry = record.get("support", {}).get(row["species"], {}).get("molecular_state_arms", [])
            counts = entry[index] if index is not None and index < len(entry) else None
            if counts is not None:
                row["molecular_donors"] = counts[CONDITIONS.index(row["condition"])]
        if not tables["support"]:
            for ((kind, state), i), species in product(states.items(), record["species_order"]):
                by_state = record.get("support", {}).get(species, {}).get("molecular_state_arms", [])
                for arm, condition in enumerate(CONDITIONS):
                    counts = by_state[i] if i < len(by_state) else None
                    put("support", species=species, condition=condition, cell_type=kind, state=state,
                        donors=None, molecular_donors=counts[arm] if counts else None,
                        status="supported" if counts else "unsupported", cells=None)
        info = {"species": record["species_order"], "limitations": record.get("limitations", [])}
    elif {"genes", "frontier_screen", "fixed_panel_validation"} <= record.keys():
        comparison = "Reporter panel simulation"
        tables, put = _collector(comparison)
        _legacy_panels(record, put)
        info = {"limitations": ["Simulated discovery, tuning and held-out units."]}
    else:
        return None
    return {"schema_version": SCHEMA_VERSION, "metadata": {"comparisons": {comparison: info},
            "label_orders": {"source": list(SOURCES), "condition": list(CONDITIONS)}},
            "tables": dict(tables)}


def calibration_rows(record):
    """Adapt the stored Monte Carlo point estimates and intervals."""
    metrics = {
        "type_i_error": ("False-positive rate", 0.05),
        "coverage": ("Interval coverage", 0.95),
    }
    names = {"baseline_only": "No disease response", "equal_response": "Equal disease responses"}
    rows = []
    for size, by_scenario in record["results"].items():
        for scenario, measurements in by_scenario.items():
            for field, (metric, nominal) in metrics.items():
                measurement = measurements[field]
                lower, upper = measurement["mc95"]
                rows.append({
                    "comparison": "Interior Monte Carlo calibration",
                    "scenario": names.get(scenario, scenario),
                    "donors": int(size), "metric": metric, "nominal": nominal,
                    "estimate": measurement["estimate"], "lower": lower, "upper": upper,
                })
    return rows
