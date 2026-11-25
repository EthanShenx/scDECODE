# Matched-input adapter to CAMO 1.0. No upstream code is copied here.
args <- commandArgs(trailingOnly = TRUE)
if (!requireNamespace("CAMO", quietly = TRUE)) {
    message("CAMO or its R dependencies are unavailable.")
    quit(status = 42L)
}
if (as.character(utils::packageVersion("CAMO")) != args[1]) {
    message("The installed CAMO version does not match the registered benchmark.")
    quit(status = 42L)
}
seed <- as.integer(args[2])
permutations <- as.integer(args[3])
effects <- utils::read.delim("effects.tsv", check.names = FALSE, colClasses = c("character", rep("numeric", 4)))
prepare <- function(pvalue, fold_change) {
    matrix(c(pvalue, fold_change), ncol = 2L, dimnames = list(effects$gene, c("pvalue", "logFC")))
}
a <- CAMO::bayes(prepare(effects$p_a, effects$lfc_a), seed = seed)
b <- CAMO::bayes(prepare(effects$p_b, effects$lfc_b), seed = seed + 1L)
merged <- CAMO::merge(list(a, b), species = c("A", "B"))
set.seed(seed + 2L)
global <- CAMO::multi_ACS_ADS_global(merged, c("A", "B"), measure = "Fmeasure", B = permutations)
scores <- data.frame(
    target = "global", n_genes = nrow(a), c_score = global$ACS[1, 2], d_score = global$ADS[1, 2],
    c_pvalue_native = global$ACSpvalue[1, 2], d_pvalue_native = global$ADSpvalue[1, 2]
)
if (file.exists("pathways.tsv")) {
    table <- utils::read.delim("pathways.tsv", colClasses = "character")
    paths <- split(table$gene, table$pathway)
    paths <- paths[lengths(paths) >= 2L]
    if (length(paths)) {
        pathway <- CAMO::multi_ACS_ADS_pathway(merged, c("A", "B"), paths, measure = "Fmeasure", B = permutations, parallel = FALSE)
        scores <- rbind(scores, data.frame(
            target = names(paths), n_genes = lengths(paths), c_score = pathway$ACS.mat[[1]],
            d_score = pathway$ADS.mat[[1]], c_pvalue_native = pathway$ACSpvalue.mat[[1]],
            d_pvalue_native = pathway$ADSpvalue.mat[[1]]
        ))
    }
}
positive_a <- rowMeans(a > 0)
negative_a <- rowMeans(a < 0)
positive_b <- rowMeans(b > 0)
negative_b <- rowMeans(b < 0)
genes <- data.frame(
    gene = rownames(a), concordant_posterior_probability = positive_a * positive_b + negative_a * negative_b,
    opposite_posterior_probability = positive_a * negative_b + negative_a * positive_b
)
utils::write.table(scores, "result_scores.tsv", sep = "\t", row.names = FALSE, na = "")
utils::write.table(genes, "result_genes.tsv", sep = "\t", row.names = FALSE, na = "")
writeLines(capture.output(utils::sessionInfo()), "session.txt")
