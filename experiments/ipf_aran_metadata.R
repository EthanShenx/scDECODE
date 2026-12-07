# Figure 2b and 2c labels from Aran et al.'s original serialized SingleR object.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
store <- new.env(parent = emptyenv())
load(args[1], envir = store)
x <- store$singler
stopifnot(!is.null(x))
xy <- x$meta.data$xy
ids <- rownames(xy)
if (is.null(ids)) ids <- colnames(x$raw.data)
main <- x$singler[[1]]$SingleR.single.main$labels
fine <- x$singler[[1]]$SingleR.single$labels
myeloid <- x$singler[[2]]$SingleR.single$labels
clusters <- attr(x$seurat, "ident", exact=TRUE)
orig <- x$meta.data$orig.ident
cat("meta fields: ", names(x$meta.data), "\nraw axis samples: ", head(ids), "\n",
    "orig: ", unique(orig),"\n","main: ", unique(as.character(unlist(main))), "\n",
    "cluster names: ", head(names(clusters)), "\n")
# If score labels have row names, align by actual cell ID.
labels <- function(y) {
    stopifnot(length(y) == length(ids) || NROW(y) == length(ids))
    keyed <- if (is.matrix(y) || is.data.frame(y)) rownames(y) else names(y)
    if (!is.null(keyed) && !identical(keyed, as.character(seq_along(ids)))) {
        stopifnot(!anyDuplicated(keyed), setequal(keyed, ids))
        y <- if (is.matrix(y) || is.data.frame(y)) y[ids, 1L] else y[ids]
    }
    if (is.data.frame(y)) y <- y[[1L]]
    as.character(y)
}
stopifnot(!is.null(ids), !anyNA(ids), !anyDuplicated(ids))
out <- data.frame(cell_id=ids, orig_ident=labels(orig), main_label=labels(main), fine_label=labels(fine),
                  myeloid_label=labels(myeloid), cluster=labels(clusters))
con <- gzfile(paste0(args[2], ".part"), "wt")
write.table(out, con, row.names=FALSE, sep="\t", quote=FALSE)
close(con)
stopifnot(file.rename(paste0(args[2], ".part"), args[2]))
