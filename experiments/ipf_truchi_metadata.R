# Export only the published Seurat cell metadata. No expression measurements
# are used for assignments. Running with standalone R avoids Seurat upgrades.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
input <- args[[1]]
output <- args[[2]]
probe <- gzfile(input, "rb")
magic <- readBin(probe, "raw", n = 3L)
close(probe)
con <- gzfile(input, "rb")
if (identical(magic, as.raw(c(0x1f, 0x8b, 0x08)))) con <- gzcon(con)
object <- readRDS(con)
close(con)
metadata <- attr(object, "meta.data", exact = TRUE)
stopifnot(is.data.frame(metadata), !anyDuplicated(rownames(metadata)),
          !("seurat_cell_id" %in% colnames(metadata)))
identity <- attr(object, "active.ident", exact = TRUE)
if (!is.null(identity)) {
    stopifnot(length(identity) == nrow(metadata))
    if (!is.null(names(identity))) identity <- identity[rownames(metadata)]
    metadata$seurat_active_ident <- as.character(identity)
}
metadata$seurat_cell_id <- rownames(metadata)
for (col in names(metadata)) {
    if (!is.atomic(metadata[[col]]) || is.matrix(metadata[[col]])) {
        stop("Unexpected metadata field type: ", col)
    }
}
out <- gzfile(paste0(output, ".partial"), "wt")
write.table(metadata, file = out, sep = "\t", quote = FALSE, row.names = FALSE, na = "")
close(out)
stopifnot(file.rename(paste0(output, ".partial"), output))
cat(nrow(metadata), "published cells. Metadata fields:", names(metadata), "\n")
