# Saved scSAID figure inputs and the project's editable ggplot2 renderers.
studio_catalog <- function(root) {
  figures <- data.frame(
    id = c("disease-response-concordance", "baseline-calibration", "source-waterfall",
           "source-forest", "cell-type-source-heatmap", "source-interaction-heatmap", "source-higher-order-interactions",
           "cell-state-embedding", "cell-composition-group", "cell-composition-donor", "cell-composition-subtype",
           "source-gene-heatmap", "top-discordance-genes", "top-discordance-genes-variability", "correlation-response-heatmap",
           "dependency-network"),
    label = c("疾病反应一致性", "基线校准", "来源贡献瀑布图", "来源贡献森林图",
              "细胞类型与来源热图", "两两来源交互热图", "高阶来源交互图", "细胞类型与亚型嵌入图",
              "细胞组成 · 组均值", "细胞组成 · 生物学重复", "各细胞类型内的亚型比例", "组织差异的基因归因",
              "同一亚型内的平均表达变化", "同一亚型内的表达变异性变化", "相关性反应热图", "基因依赖网络"),
    category = rep(c("overall", "decomposition", "landscape", "attribution"), c(2, 5, 4, 5)),
    module = rep(c("overall", "cells", "genes"), c(7, 4, 5))
  )
  case <- "results/psoriasis/scsaid-analysis"
  entries <- lapply(seq_len(nrow(figures)), function(i) {
    row <- figures[i, ]
    name <- sub("^cell-composition-(group|donor|subtype)$", "cell-composition", row$id)
    directory <- switch(row$id, "cell-composition-donor" = "replicate-composition",
                        "cell-composition-subtype" = "within-type-composition",
                        "top-discordance-genes-variability" = "within-state-variability", "figures")
    if (row$id == "top-discordance-genes-variability") name <- "top-discordance-genes"
    base <- file.path(case, directory, row$category, name)
    list(id = row$id, label = row$label, name = name,
         source = file.path("scdecode/visualization", paste0(row$module, ".R")),
         function_name = if (name == "cell-state-embedding") "sc_plot_cell_subtype_embedding" else paste0("sc_plot_", chartr("-", "_", name)),
         data_path = paste0(base, ".data.json"), settings_path = paste0(base, ".plot.json"))
  })
  setNames(entries, figures$id)
}

studio_helpers <- function(root) {
  # Each draft gets its own copy of the renderer's environment, including helpers
  # referenced indirectly by another helper or plot function.
  suppressPackageStartupMessages(library(ggplot2))
  env <- new.env(parent = globalenv())
  for (module in c("theme", "hierarchy", "overall", "cells", "genes", "panels", "robustness")) {
    sys.source(file.path(root, "scdecode/visualization", paste0(module, ".R")), envir = env)
  }
  env
}

studio_load <- function(root, entry) {
  read_json <- function(relative) {
    path <- file.path(root, relative)
    if (!file.exists(path)) stop("缺少案例绘图数据：", relative, call. = FALSE)
    jsonlite::fromJSON(path, simplifyVector = FALSE)
  }
  saved <- read_json(entry$data_path)
  settings <- read_json(entry$settings_path)$settings
  if (entry$id == "cell-composition-group") settings$view <- "group"
  if (entry$id == "cell-composition-donor") settings$view <- "donor"
  if (entry$id == "cell-composition-subtype") settings$view <- "subtype"
  path <- file.path(root, entry$source)
  definitions <- parse(path, keep.source = TRUE, encoding = "UTF-8")
  match <- which(vapply(as.list(definitions), function(x) {
    is.call(x) && identical(x[[1]], as.name("<-")) && identical(x[[2]], as.name(entry$function_name))
  }, logical(1)))
  if (length(match) != 1L) stop("无法定位绘图函数：", entry$function_name, call. = FALSE)
  ref <- attr(definitions, "srcref")[[match]]
  code <- paste(readLines(path, encoding = "UTF-8")[seq.int(ref[1], ref[3])], collapse = "\n")

  helpers <- studio_helpers(root)
  # Match render.R's conversion of saved records, including numeric precision
  # and normalization of category labels.
  tables <- lapply(saved$tables, function(rows) {
    if (!length(rows)) return(data.frame())
    data <- jsonlite::fromJSON(jsonlite::toJSON(rows, auto_unbox = TRUE, null = "null", digits = NA))
    text_columns <- vapply(data, is.character, logical(1))
    data[text_columns] <- lapply(data[text_columns], helpers$sc_clean_text)
    data
  })
  list(code = code, opts = settings, tables = tables, meta = saved$metadata)
}

studio_render <- function(root, entry, bundle, code, opts, file) {
  # Some grid composition helpers measure grobs before ggsave opens its device.
  grDevices::pdf(file = NULL)
  measurement_device <- grDevices::dev.cur()
  on.exit(if (measurement_device %in% grDevices::dev.list()) grDevices::dev.off(measurement_device),
          add = TRUE)
  env <- studio_helpers(root)
  rm(list = entry$function_name, envir = env)
  expr <- if (is.character(code)) parse(text = code, keep.source = TRUE) else code
  eval(expr, envir = env)
  if (!exists(entry$function_name, envir = env, mode = "function", inherits = FALSE)) {
    stop("请在编辑区定义函数 ", entry$function_name, "(tables, meta, opts)", call. = FALSE)
  }
  meta <- env$sc_palette_meta(bundle$meta, bundle$meta$label_orders, opts)
  opts$name <- entry$name
  graphic <- env[[entry$function_name]](bundle$tables, meta, opts)
  if (is.null(graphic)) stop("绘图函数需要返回图形对象。", call. = FALSE)

  dir.create(dirname(file), recursive = TRUE, showWarnings = FALSE)
  device <- if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else grDevices::png
  temporary <- tempfile(tmpdir = dirname(file), fileext = ".png")
  on.exit(unlink(temporary), add = TRUE)
  ggplot2::ggsave(temporary, plot = graphic, device = device, units = "in",
                  width = opts$width, height = opts$height, dpi = opts$dpi, bg = "white")
  if (!file.rename(temporary, file)) stop("无法写入 PNG：", file, call. = FALSE)
  invisible(file)
}

studio_export <- function(root, entry, bundle, code, opts, file) {
  # Keep the function as editable R source. quote() defers evaluation until
  # the replay loads the project's rendering helpers.
  parse(text = code)
  settings <- capture.output(dput(opts))
  header <- c("# scDECODE Plot Studio · scSAID psoriasis",
              paste("# Source:", entry$source), paste("# Function:", entry$function_name),
              paste("# Saved plot data:", entry$data_path),
              "# Run this file with system R from the scDECODE project root.",
              "", "source(\"tools/plot-studio/engine.R\", encoding = \"UTF-8\")",
              sprintf('entry <- studio_catalog(".")[["%s"]]', entry$id),
              'bundle <- studio_load(".", entry)', "")
  settings[1] <- paste0("settings <- ", settings[1])
  output <- file.path("results/plot-studio", paste0(entry$id, ".png"))
  replay <- c("", "edits <- quote({", code, "})", "",
              sprintf('output <- "%s"', output),
              'studio_render(".", entry, bundle, edits, settings, output)',
              'message("Saved ", output)')
  writeLines(enc2utf8(c(header, settings, replay)), con = file, useBytes = TRUE)
  invisible(file)
}
