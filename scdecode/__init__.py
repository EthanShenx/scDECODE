"""Donor-level calibration of cross-species disease responses."""

__version__ = "0.3.0"

from . import pl
from .analysis import (
    bootstrap_donor_uncertainty,
    build_shared_control_reference,
    compute_species_disease_responses,
    decompose_response_discordance,
    estimate_adjusted_condition_profiles,
    evaluate_reference_sensitivity,
    fit_control_metric,
    transport_disease_responses,
)
from .checkpoints import load_checkpoint, save_checkpoint
from .correspondence import StateMapping, anchor_state_mappings, identity_state_mapping
from .population import DonorPopulation, compare_donor_populations
from .population_inputs import run_population_anndata
from .downstream import (
    attribute_discordance_to_genes,
    compute_cell_state_embedding,
    compute_cell_subtype_embedding,
    evaluate_gene_panel_coverage,
    evaluate_heldout_reporter_reconstruction,
    summarize_cell_type_composition,
)
from .pipeline import (
    assign_cell_states,
    fit_cell_state_dictionary,
    prepare_cross_species_inputs,
    run_anndata,
    run_moment_anndata,
    split_discovery_and_estimation_donors,
    summarize_donor_state_profiles,
    use_annotated_cell_states,
)
