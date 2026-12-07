args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript render.R REQUEST.json RESPONSE.json", call. = FALSE)
location <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])))
required <- c("ggplot2", "jsonlite", "RColorBrewer")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Missing R packages: ", paste(missing, collapse = ", "),
       ". See docs/visualization.md for dependency installation.", call. = FALSE)
}
suppressPackageStartupMessages(library(ggplot2))
for (file in c("theme", "hierarchy", "overall", "population", "cells", "genes", "panels", "robustness")) {
  sys.source(file.path(location, paste0(file, ".R")), envir = globalenv())
}

convert <- function(rows) {
  if (!length(rows)) return(data.frame())
  data <- jsonlite::fromJSON(jsonlite::toJSON(rows, auto_unbox = TRUE, null = "null", digits = NA))
  text <- vapply(data, is.character, logical(1))
  data[text] <- lapply(data[text], sc_clean_text)
  data
}

render_job <- function(job, meta) {
  opts <- job$opts
  opts$name <- job$name
  destination <- unlist(job$outputs, use.names = TRUE)
  dir.create(dirname(destination[1]), recursive = TRUE, showWarnings = FALSE)
  temporary <- file.path(dirname(destination), paste0(".", basename(destination), ".", Sys.getpid()))
  on.exit(unlink(temporary), add = TRUE)
  renderer <- if (is.null(job$renderer)) job$name else job$renderer
  fn <- paste0("sc_plot_", gsub("-", "_", renderer, fixed = TRUE))
  if (!exists(fn, mode = "function")) stop("The R renderer has no function for ", job$name)
  graphic <- get(fn, mode = "function")(lapply(job$data, convert), meta, opts)
  for (i in seq_along(destination)) {
    fmt <- names(destination)[i]
    device <- switch(fmt,
      pdf = if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf,
      svg = {
        if (!requireNamespace("svglite", quietly = TRUE)) stop("SVG export requires R package svglite.")
        svglite::svglite
      },
      png = if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else grDevices::png,
      stop("Unrecognized output format ", fmt))
    ggplot2::ggsave(filename = temporary[i], plot = graphic, device = device,
                    width = opts$width, height = opts$height, units = "in",
                    dpi = opts$dpi, bg = "white", limitsize = FALSE)
  }
  for (i in seq_along(destination)) {
    if (!file.rename(temporary[i], destination[i])) stop("Could not publish ", destination[i])
  }
}

request <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
# Validate every requested palette before writing figures from this batch.
palette_names <- lapply(request$jobs, function(job) sc_palette_names(job$opts))
meta <- request$metadata
failed <- list()
warnings_by_plot <- list()
plot_palettes <- list()
for (i in seq_along(request$jobs)) {
  job <- request$jobs[[i]]
  messages <- character()
  meta <- sc_palette_meta(request$metadata, request$levels, palette_names[[i]])
  reason <- tryCatch(withCallingHandlers({
    render_job(job, meta)
    NULL
  }, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = conditionMessage)
  if (!is.null(reason)) failed[[job$name]] <- reason
  if (length(messages)) warnings_by_plot[[job$name]] <- unique(messages)
  plot_palettes[[job$name]] <- lapply(as.list(meta$used_colors), as.list)
}
package_names <- c(required, "svglite", "ragg")
versions <- lapply(package_names, function(name) {
  if (requireNamespace(name, quietly = TRUE)) as.character(utils::packageVersion(name)) else NULL
})
names(versions) <- package_names

make_gallery <- function(path, jobs, failed, skipped, meta) {
  esc <- function(value) {
    value <- sc_clean_text(value)
    for (pair in list(c("&", "&amp;"), c("<", "&lt;"), c(">", "&gt;"), c('"', "&quot;"))) {
      value <- gsub(pair[1], pair[2], value, fixed = TRUE)
    }
    value
  }
  link <- function(path, label) sprintf('<a href="%s">%s</a>', esc(path), esc(label))
  sections <- c(overall = "Disease response", decomposition = "Source decomposition",
                landscape = "Cellular landscape", attribution = "Gene attribution",
                panels = "Gene-set evaluation", robustness = "Statistical robustness")
  states <- lapply(unique(vapply(jobs, function(job) job$category, "")), function(category) {
    selected <- Filter(function(job) job$category == category && is.null(failed[[job$name]]), jobs)
    if (!length(selected)) return(NULL)
    cards <- lapply(selected, function(job) {
      label <- if (job$name == "cell-state-embedding") "Cell subtype embedding" else tools::toTitleCase(gsub("-", " ", job$name, fixed = TRUE))
      files <- unlist(job$outputs, use.names = TRUE)
      local <- paste0(category, "/", basename(files))
      format <- intersect(c("svg", "png"), names(files))
      preview <- if (length(format)) sprintf('<a href="%s"><img loading="lazy" src="%s" alt="%s"></a>',
                   esc(local[match(format[1], names(files))]), esc(local[match(format[1], names(files))]), esc(label)) else
                 sprintf('<object data="%s" type="application/pdf" aria-label="%s"></object>', esc(local[1]), esc(label))
      contexts <- unique(vapply(job$data[[1]], function(row) row$comparison, ""))
      auxiliary <- paste0(category, "/", job$name, c(".data.json", ".plot.json"))
      c(sprintf('<article aria-label="%s">', esc(label)), preview,
        sprintf('<p class="context">%s</p>', esc(paste(contexts, collapse = ", "))),
        sprintf('<p class="links">%s</p>', paste(
          c(mapply(link, local, toupper(names(files))), link(auxiliary[1], "Data"), link(auxiliary[2], "Configuration")),
          collapse = " ")), "</article>")
    })
    c(sprintf('<section id="%s"><h2>%s</h2><div class="grid">', category, esc(sections[category])),
      unlist(cards, use.names = FALSE), "</div></section>")
  })
  details <- c(skipped, failed)
  unavailable <- if (length(details)) c("<h2>Unavailable plots</h2><ul>", vapply(names(details), function(name) {
    sprintf("<li><strong>%s</strong> %s</li>", esc(name), esc(details[[name]]))
  }, ""), "</ul>") else character()
  notes <- unlist(lapply(names(meta$comparisons), function(name) {
    warning <- meta$comparisons[[name]]$limitations
    if (!length(warning)) return(NULL)
    c(sprintf("<h3>%s</h3>", esc(name)), sprintf("<p>%s</p>", esc(paste(unlist(warning), collapse = " "))))
  }), use.names = FALSE)
  head <- c(
    '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
    '<title>scDECODE figures</title><style>',
    'body{margin:auto;padding:1.5rem;max-width:78rem;background:#f7f8f9;color:#222b31;font:14px/1.45 system-ui,sans-serif}',
    'h1,h2,h3{line-height:1.2}h1{margin:0;font-size:1.5rem}h2{font-size:1.15rem;margin:1.4rem 0 .6rem}',
    '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(25rem,100%),1fr));gap:.8rem}',
    'article{min-width:0;background:white;border:1px solid #dfe4e7;padding:.55rem}article p{margin:.3rem .25rem;color:#4a535b}',
    'img,object{display:block;width:100%;border:0}object{height:26rem}a{color:#215289}.links{display:flex;gap:.8rem;flex-wrap:wrap}',
    '.context,.links{font-size:.85rem}details{margin-top:1.25rem}',
    '</style><body><header><h1>scDECODE figures</h1></header>',
    '<main>', unlist(states, use.names = FALSE), unavailable)
  writeLines(c(head, if (length(notes)) c("<details><summary>Analysis notes</summary>", notes, "</details>"),
               "</main></body></html>"),
             path, useBytes = TRUE)
}
if (!is.null(request$gallery)) make_gallery(request$gallery, request$jobs, failed, request$skipped, meta)
jsonlite::write_json(list(failed = failed, warnings = warnings_by_plot, palettes = meta$palettes,
                          plot_palettes = plot_palettes,
                          palette_names = if (length(palette_names)) palette_names[[1]] else sc_palette_names(),
                          r = list(version = R.version.string, packages = versions)),
                     args[2], auto_unbox = TRUE, null = "null", digits = NA, pretty = TRUE)
