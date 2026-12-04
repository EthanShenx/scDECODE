"""Donor-level calibration of cross-species disease responses."""

__version__ = "0.2.1"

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
from .downstream import (
    assess_gene_panel_stability,
    attribute_discordance_to_genes,
    compute_cell_state_embedding,
    compute_gene_panel_frontier,
    evaluate_gene_panel_coverage,
    evaluate_heldout_reporter_reconstruction,
    select_minimum_gene_panel,
    summarize_cell_type_composition,
)
from .pipeline import (
    assign_cell_states,
    fit_cell_state_dictionary,
    prepare_cross_species_inputs,
    run_anndata,
    split_discovery_and_estimation_donors,
    summarize_donor_state_profiles,
    use_annotated_cell_states,
)
