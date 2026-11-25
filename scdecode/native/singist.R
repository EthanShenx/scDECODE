# Bridge to singIST 0.99.62 with externally supplied one-to-one orthologs and DE.
args <- commandArgs(trailingOnly = TRUE)
if (!requireNamespace("singIST", quietly = TRUE)) {
    message("singIST or its R dependencies are unavailable.")
    quit(status = 42L)
}
if (as.character(utils::packageVersion("singIST")) != args[1]) {
    message("The installed singIST version does not match the registered benchmark.")
    quit(status = 42L)
}
set.seed(as.integer(args[2]))
permutations <- as.integer(args[3])
reference <- utils::read.delim("reference.tsv", check.names = FALSE)
model <- utils::read.delim("model.tsv", check.names = FALSE)
registered <- utils::read.delim("pathways.tsv", colClasses = "character")
paths <- split(registered$gene, registered$pathway)
blocks <- unique(reference$block)
samples <- unique(reference$sample)
condition <- reference$condition[match(samples, reference$sample)]
classes <- ifelse(condition == 0L, "control", "disease")
gene_columns <- setdiff(colnames(reference), c("sample", "condition", "block"))
reference_matrix <- as.matrix(reference[, gene_columns, drop = FALSE])
rownames(reference_matrix) <- paste(reference$block, reference$sample, sep = "_")
hyperparameters <- methods::new(
    "hyperparameters", quantile_comb_table = matrix(rep(c(0.2, 0.5, 0.75), length(blocks)), ncol = length(blocks)),
    outcome_type = "binary", number_PLS = 2L, folds_CV = 3L, repetition_CV = 3L
)

fit_pathway <- function(name, genes) {
    feature_sets <- lapply(blocks, function(block) {
        available <- intersect(genes, gene_columns)
        rows <- reference$block == block
        variable <- vapply(available, function(gene) stats::sd(reference_matrix[rows, gene]) > 0, logical(1))
        available[variable]
    })
    if (any(lengths(feature_sets) < 2L)) {
        stop("Fewer than two variable reference genes in a required block.")
    }
    pathway <- methods::new(
        "pathway", standard_name = "REACTOME_REGISTERED_SET", dbsource = "REACTOME",
        collection = "c2", subcollection = "CP"
    )
    superpathway <- methods::new(
        "superpathway.gene.sets", pathway_info = pathway, celltypes = blocks, gene_sets_celltype = feature_sets
    )
    reference_input <- methods::new(
        "superpathway.input", superpathway_info = superpathway, hyperparameters_info = hyperparameters,
        pseudobulk_lognorm = reference_matrix, sample_id = samples, sample_class = classes,
        base_class = "control", target_class = "disease"
    )
    fitted <- singIST::fitOptimal(reference_input, parallel = FALSE, npermut = permutations)
    original <- fitted@model_fit$predictor_block
    modified <- original
    for (b in seq_along(blocks)) {
        selection <- model$block == blocks[b] & model$gene %in% fitted@model_fit$observed_gene_sets[[b]]
        fold_change <- model[selection, , drop = FALSE]
        if (nrow(fold_change)) {
            shift <- ifelse(is.finite(fold_change$p_adj) & fold_change$p_adj <= 0.05, fold_change$lfc, 0)
            linear_effect <- data.frame(avg_log2FC = shift, row.names = paste0(blocks[b], "*", fold_change$gene))
            modified <- singIST::FCtoExpression(fitted, b, which(classes == "control"), modified, linear_effect)
        }
    }
    reference_scores <- singIST::derive_contributions(fitted, original)
    translated_scores <- singIST::derive_contributions(fitted, modified)
    reference_shift <- stats::median(reference_scores$superpathway_score[condition == 1L]) -
        stats::median(reference_scores$superpathway_score[condition == 0L])
    native_pvalue <- fitted@model_validation$pvalue_global_significance
    if (is.null(native_pvalue)) native_pvalue <- NA_real_
    if (!is.finite(reference_shift) || abs(reference_shift) <= 1e-8) {
        return(list(scores = data.frame(
            pathway = name, recapitulation = NA_real_, status = "weak_reference",
            message = "Reference score shift is too small to use as a denominator.",
            reference_shift = reference_shift, pvalue_native_reference = native_pvalue
        )))
    }
    score <- singIST::superpathway_recap(fitted, reference_scores$superpathway_score, translated_scores$superpathway_score)
    reference_celltype <- reference_scores$celltype_contribution
    translated_celltype <- translated_scores$celltype_contribution
    block_shift <- apply(reference_celltype[, condition == 1L, drop = FALSE], 1, stats::median) -
        apply(reference_celltype[, condition == 0L, drop = FALSE], 1, stats::median)
    supported <- is.finite(block_shift) & abs(block_shift) > 1e-8
    cell_types <- data.frame(pathway = name, celltype = rownames(reference_celltype), recapitulation = NA_real_, reference = block_shift)
    if (any(supported)) {
        per_type <- singIST::celltype_recap(fitted, reference_celltype[supported, , drop = FALSE], translated_celltype[supported, , drop = FALSE])
        cell_types$recapitulation[supported] <- per_type$recapitulation
    }
    genes <- NULL
    if (all(supported)) {
        genes <- singIST::gene_contrib(fitted, reference_scores$gene_contribution, translated_scores$gene_contribution, cell_types)
        genes$pathway <- name
    }
    score$pathway <- name
    score$status <- "completed"
    score$message <- NA_character_
    score$reference_shift <- reference_shift
    score$pvalue_native_reference <- native_pvalue
    list(scores = score, celltype = cell_types, genes = genes)
}

results <- lapply(names(paths), function(name) {
    tryCatch(fit_pathway(name, paths[[name]]), error = function(error) {
        list(scores = data.frame(
            pathway = name, recapitulation = NA_real_, status = "failed", message = conditionMessage(error),
            reference_shift = NA_real_, pvalue_native_reference = NA_real_
        ))
    })
})
for (kind in c("scores", "celltype", "genes")) {
    table <- do.call(rbind, lapply(results, `[[`, kind))
    if (!is.null(table)) {
        utils::write.table(table, paste0("result_", kind, ".tsv"), sep = "\t", row.names = FALSE, na = "")
    }
}
writeLines(capture.output(utils::sessionInfo()), "session.txt")
