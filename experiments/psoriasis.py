"""Exploratory atlas psoriasis comparison on audited study-level units."""

import argparse
from pathlib import Path
import logging

from anndata import AnnData
import numpy as np
import pandas as pd

from scdecode.cli import file_digest, fit_record, write_json
from scdecode.estimate import bootstrap, fit
from scdecode.panels import direct_attribution
from scdecode.pipeline import run_moment_anndata
from scdecode.states import StateAssignment, state_occupancy


STUDIES = {"human": "GSE162183", "mouse": "GSE165021"}
COMPARISON = "scSAID psoriasis"
LOGGER = logging.getLogger(__name__)
NORMALIZERS = (
    "ACTB", "EEF1A1", "PGK1", "PPIA", "RPL11", "RPL13A", "RPL32", "RPL37A",
    "RPLP0", "RPS18", "RPS27A", "RPS6", "UBC", "YWHAZ",
)
ANCHORS = ("KRT14", "ITGA6", "COL17A1", "KRT1", "KRT10", "KRTDAP")
MODULES = (
    ("KRT16", "KRT17", "KRT15", "KRT19", "FLG", "CASP14", "TGM1", "DSP"),
    ("TNF", "IL1B", "NFKBIA", "RELA", "CCL2", "CCL20", "IL36G", "LGALS3", "LCN2", "S100A8"),
    ("STAT1", "ISG15", "CXCL10", "PSMB8", "PSMB9", "IFNG", "JAK1", "STAT3", "IL17RA", "IL22RA1"),
    ("PECAM1", "CDH5", "CLDN5", "ICAM1", "VCAM1"),
    ("COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA"),
)
TYPE_MAP = {
    "Keratinocyte": "keratinocyte",
    "Bulge Hair-Follicle Stem Cell": "hair_follicle",
    "Hair Follicle Progenitor": "hair_follicle",
    "Inner Root Sheath Cell": "hair_follicle",
    "Fibroblast": "fibroblast",
    "Immune": "immune",
    "Lymphatic Endothelial Cell": "endothelial",
    "Vascular Endothelial Cell": "endothelial",
    "Smooth Muscle Cell": "mural",
    "Vascular Smooth Muscle Cell": "mural",
}
LEVELS = {
    "endothelial": ("endothelial",),
    "fibroblast": ("fibroblast",),
    "hair_follicle": ("hair_follicle",),
    "immune": ("lymphoid", "myeloid", "immune_other"),
    "keratinocyte": ("basal_like", "differentiated_like"),
    "mural": ("mural",),
}
LYMPHOID = {"T_cell", "T_gamma_delta", "NK", "NK_ILC_unresolved", "B_cell", "ILC2_like"}
MYELOID = {"Monocyte_macrophage", "cDC1", "cDC2_like", "Langerhans", "Migratory_DC", "Neutrophil"}


def prepare(archive, species, genes, selected):
    examples = archive[species + "_cells"]
    matrix = archive[species + "_matrix"][:, selected]
    obs = pd.DataFrame(examples, columns=["donor_id", "condition", "gross", "family"])
    obs["condition"] = obs["condition"].astype(int)
    obs["study"] = STUDIES[species]
    obs["species"] = species
    obs["cell_type"] = obs["gross"].map(TYPE_MAP).fillna("__unresolved_type__")
    obs["state"] = obs["cell_type"]
    obs.loc[obs.cell_type.eq("__unresolved_type__"), "state"] = "__unresolved__"
    immune = obs.cell_type.eq("immune")
    obs.loc[immune, "state"] = "immune_other"
    obs.loc[immune & obs.family.isin(LYMPHOID), "state"] = "lymphoid"
    obs.loc[immune & obs.family.isin(MYELOID), "state"] = "myeloid"
    position = {name: index for index, name in enumerate(genes)}
    basal = [position[gene] for gene in ANCHORS[:3] if gene in position]
    differentiated = [position[gene] for gene in ANCHORS[3:] if gene in position]
    if min(len(basal), len(differentiated)) < 2:
        raise ValueError("the pilot needs at least two basal and differentiated anchor orthologs")
    baseline = matrix[:, basal].mean(axis=1)
    differ = matrix[:, differentiated].mean(axis=1)
    keratinocyte = obs.cell_type.eq("keratinocyte")
    obs.loc[keratinocyte, "state"] = "__unresolved__"
    obs.loc[keratinocyte & (baseline > differ), "state"] = "basal_like"
    obs.loc[keratinocyte & (differ > baseline), "state"] = "differentiated_like"
    obs.index = [f"{species}_{i}" for i in range(len(obs))]
    return AnnData(matrix, obs=obs, var=pd.DataFrame(index=genes))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/psoriasis_subset.npz"))
    parser.add_argument("--orthologs", type=Path, default=Path("experiments/ensembl113_psoriasis.tsv"))
    parser.add_argument("--output", type=Path, default=Path("results/psoriasis/atlas_feasibility.json"))
    parser.add_argument("--plot-data", type=Path, help="save versioned scientific plotting coordinates from this run")
    args = parser.parse_args()
    LOGGER.info("Loading the audited scSAID psoriasis count subset")
    registry = pd.read_csv(args.orthologs, sep="\t")
    with np.load(args.input, allow_pickle=False) as archive:
        selected = archive["human_present"] & archive["mouse_present"]
        genes = list(archive["genes"][selected])
        normalized = [gene for gene in NORMALIZERS if gene in genes]
        anchors = [gene for gene in ANCHORS if gene in genes]
        modules = [tuple(gene for gene in module if gene in genes) for module in MODULES]
        molecular = tuple(gene for module in modules for gene in module)
        if set(genes) - set(registry.symbol) or len(normalized) < 5:
            raise ValueError("the pilot does not have the required orthology and normalization panel")
        datasets = [prepare(archive, species, genes, selected) for species in STUDIES]
    # Count features in both arrays have already been ordered by exact Ensembl IDs.
    symbol_registry = pd.DataFrame({"ortholog_id": genes, "human": genes, "mouse": genes})
    LOGGER.info("Fitting fixed cell subtypes using %d molecular orthologs", len(molecular))
    analysis = run_moment_anndata(
        *datasets, symbol_registry, molecular_genes=molecular,
        normalization_genes=normalized, anchor_genes=anchors,
        modules=tuple(module for module in modules if module), state_levels=LEVELS,
        min_donors=2, summary_options={"min_cells": 30}, fit_options={"metric_options": {"scale_floor": .20}},
    )
    estimate = analysis.fit
    uncertainty = bootstrap(analysis.summaries, estimate, iterations=199, min_donors=2)
    record = fit_record(estimate, uncertainty)
    LOGGER.info("Inference status: %s. Evaluating gene attribution and metric sensitivities", uncertainty.status)
    attribution = direct_attribution(estimate.primary)
    rank = sorted(attribution.gene_energy, key=attribution.gene_energy.get, reverse=True)
    records = pd.concat(analysis.cell_obs)
    status = np.array(["unresolved" if "__unresolved" in label else "fixed" for label in records.state])
    assignment = StateAssignment(records.state.to_numpy(), status,
                                 dict(zip(estimate.schema.types, estimate.schema.states)), tuple(STUDIES))
    occupancy = state_occupancy(
        assignment, species=records.species.to_numpy(), condition=records.condition.to_numpy(),
        donor=records.donor_id.to_numpy(), cell_type=records.cell_type.to_numpy(), min_parent_cells=30,
    )
    relatives = [
        ("mean_weighted", {"occupancy": .25, "mean": .55, "variability": .10, "dependence": .10}, None),
        ("occupancy_weighted", {"occupancy": .60, "mean": .20, "variability": .10, "dependence": .10}, None),
        ("half_edges", None, np.arange(len(estimate.schema.edges)) % 2 == 0),
        ("alternate_half_edges", None, np.arange(len(estimate.schema.edges)) % 2 != 0),
    ]
    sensitivity = {}
    for name, weights, edges in relatives:
        variant = fit(
            analysis.summaries, estimate.schema, species=tuple(STUDIES), min_donors=2, references=(.5,),
            metric_options={"scale_floor": .20, "family_weights": weights, "edge_mask": edges},
        )
        sensitivity[name] = {
            "energy": variant.primary.energy,
            "source_energy": variant.primary.signed_contributions,
        }
    record.update({
        "comparison": COMPARISON,
        "status": "descriptive_feasibility",
        "study": STUDIES,
        "biological_units": {"human": "3 distinct donors per arm", "mouse": "2 disjoint pools per arm"},
        "mouse_animals_per_pool": {"sham_untreated": 2, "IMQ": 3},
        "limitations": [
            "Pooling size differs by mouse arm. The pool is the observable independent unit.",
            "Cross-species tissue preparation, mouse pooling and marker detection can affect estimates.",
            "The analysis uses a prespecified gene universe and fixed coarse subtypes.",
            "Both arms lack adequate independent support for confirmatory inference and external replication.",
        ],
        "counts": {"input_sha256": file_digest(args.input), "ortholog_sha256": file_digest(args.orthologs),
                   "ortholog_release": 113, "selected_molecular_genes": molecular, "reserved_normalizers": normalized,
                   "reserved_state_markers": anchors, "missing_mapped_features": sorted(set(registry.symbol) - set(genes))},
        "qc": analysis.qc.to_dict(orient="records"),
        "occupancy": occupancy.astype(object).where(pd.notna(occupancy), None).to_dict(orient="records"),
        "direct_attribution": [{"gene": estimate.schema.genes[i], "energy": attribution.gene_energy[i],
                                "source_energy": {label: value.get(i, 0.0) for label, value in attribution.gene_source_energy.items()}}
                               for i in rank],
        "metric_sensitivity": sensitivity,
    })
    write_json(args.output, record)
    LOGGER.info("Wrote %s", args.output)
    if args.plot_data:
        from scdecode.cli import json_compatible
        from scdecode.viz import write_plot_bundle
        from scdecode.viz_data import adapt_saved_result, embedding_table, fitted_plot_tables, schema_label_orders

        name = COMPARISON
        saved = json_compatible(record)
        baseline = adapt_saved_result(saved, args.output)
        tables = fitted_plot_tables(estimate, analysis.summaries, saved, name)
        for key, value in baseline["tables"].items():
            tables.setdefault(key, value)
        observed = records.groupby(["species", "cell_type", "state"], observed=True).size()
        tables["matching"] = [
            {"comparison": name, "cell_type": kind, "state_a": state, "state_b": state,
             "species_a": "human", "species_b": "mouse", "weight": 1.0,
             "status": "prespecified label", "weight_scale": "one unit per shared observed label"}
            for kind, levels in LEVELS.items()
            for state in levels
            if all(observed.get((species, kind, state), 0) for species in STUDIES)
        ]

        anchor_coordinates = []
        for dataset, obs in zip(datasets, analysis.cell_obs):
            selected_rows = dataset.obs_names.get_indexer(obs.index)
            if min(selected_rows) < 0:
                raise ValueError("The plotting labels no longer align with QC-retained barcodes.")
            counts = dataset.X[selected_rows]
            depth = np.asarray(counts[:, dataset.var_names.isin(normalized)].sum(axis=1))
            transformed = np.log1p(1000 * counts[:, dataset.var_names.isin(anchors)] / depth[:, None])
            anchor_coordinates.append(transformed)
        tables["embedding"] = embedding_table(records, np.concatenate(anchor_coordinates), name)
        metadata = baseline["metadata"]
        metadata["label_orders"].update(schema_label_orders(STUDIES, estimate.schema))
        metadata["comparisons"][name]["embedding"] = (
            "One donor-balanced PCA fitted to control reserved markers for descriptive display."
        )
        metadata["comparisons"][name]["source"] = args.output.name
        write_plot_bundle(args.plot_data, tables, metadata=metadata)
        LOGGER.info("Wrote %s", args.plot_data)


if __name__ == "__main__":
    main()
