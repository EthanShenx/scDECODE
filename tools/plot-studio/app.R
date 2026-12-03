# Run from RStudio with Run App, or use the macOS launcher alongside this file.
library(shiny)
source("engine.R", local = TRUE, encoding = "UTF-8")
source("ui.R", local = TRUE, encoding = "UTF-8")

root <- normalizePath("../..", mustWork = TRUE)
catalog <- studio_catalog(root)
palette_fields <- c("palette", "categorical_palette", "diverging_palette", "sequential_palette")

server <- function(input, output, session) {
  # The editor evaluates the user's R code. The browser's socket must belong
  # to the page served by this local app.
  host <- session$request$HTTP_HOST
  origin <- session$request$HTTP_ORIGIN
  if (is.null(host) || !grepl("^(localhost|127[.]0[.]0[.]1|\\[::1\\])(:[0-9]+)?$", host) ||
      (!is.null(origin) && !origin %in% paste0(c("http://", "https://"), host))) {
    session$close()
    return(invisible(NULL))
  }
  bundles <- new.env(parent = emptyenv())
  previews <- new.env(parent = emptyenv())
  session_dir <- tempfile("scdecode-studio-")
  dir.create(session_dir)
  session$onSessionEnded(function() unlink(session_dir, recursive = TRUE))

  revision <- 0L
  selection <- NULL
  latest <- reactiveVal(NULL)
  validated <- reactiveVal(NULL)
  image <- reactiveVal(NULL)
  status <- reactiveVal("正在载入绘图函数…")

  observeEvent(input$figure, {
    id <- input$figure
    req(id %in% names(catalog))
    revision <<- revision + 1L
    selection <<- id
    validated(NULL)
    latest(NULL)
    image(previews[[id]])
    status("正在载入绘图函数…")
    tryCatch({
      if (is.null(bundles[[id]])) bundles[[id]] <- studio_load(root, catalog[[id]])
      bundle <- bundles[[id]]
      session$sendCustomMessage("studio-load", c(list(
        figure = id, revision = revision, code = bundle$code,
        title = if (is.null(bundle$opts$title)) "" else bundle$opts$title,
        base_size = bundle$opts$base_size, width = bundle$opts$width, height = bundle$opts$height
      ), bundle$opts[intersect(palette_fields, names(bundle$opts))]))
    }, error = function(e) {
      status(paste0("载入失败：", conditionMessage(e)))
      session$sendCustomMessage("studio-load-error", list(figure = id, message = status()))
    })
  }, priority = 20)

  observeEvent(input$draft, {
    draft <- input$draft
    req(identical(draft$figure, selection), isTRUE(draft$revision == revision))
    validated(NULL)
    status("正在更新预览…")
    latest(draft)
  }, priority = 10)

  settled <- debounce(reactive(latest()), 450)
  observeEvent(settled(), {
    draft <- settled()
    req(identical(draft, latest()), identical(draft$figure, selection),
        isTRUE(draft$revision == revision))
    id <- selection
    bundle <- bundles[[id]]
    file <- tempfile("preview-", tmpdir = session_dir, fileext = ".png")
    tryCatch({
      opts <- bundle$opts
      opts$title <- if (nzchar(draft$title)) draft$title else bundle$opts$title
      for (field in palette_fields) {
        choice <- draft[[field]]
        opts[[field]] <- if (!is.null(choice) && nzchar(choice)) choice else NULL
      }
      for (key in c("base_size", "width", "height")) {
        value <- suppressWarnings(as.numeric(draft[[key]]))
        bounds <- if (key == "base_size") c(5, 40) else c(1, 24)
        if (length(value) != 1L || !is.finite(value) || value < bounds[1] || value > bounds[2]) {
          stop(sprintf("%s 的取值范围为 %g 至 %g。", key, bounds[1], bounds[2]), call. = FALSE)
        }
        opts[[key]] <- value
      }
      studio_render(root, catalog[[id]], bundle, draft$code, opts, file)
      old <- previews[[id]]
      previews[[id]] <- list(src = file, contentType = "image/png", alt = catalog[[id]]$label)
      image(previews[[id]])
      validated(list(draft = draft, opts = opts))
      if (!is.null(old)) unlink(old$src)
      status("预览已更新")
    }, error = function(e) {
      unlink(file)
      note <- if (!is.null(previews[[id]])) "（显示上次成功的预览）" else ""
      status(paste0("绘图失败", note, "：", conditionMessage(e)))
    })
    msg <- list(figure = id, revision = revision, generation = draft$generation,
                ok = !is.null(validated()), message = status())
    session$onFlushed(function() session$sendCustomMessage("studio-state", msg), once = TRUE)
  })

  output$preview <- renderImage({ req(image()) }, deleteFile = FALSE)
  output$status <- renderText(status())

  observeEvent(input$plot_help, {
    entry <- catalog[[input$figure]]
    req(entry)
    topic <- file.path(root, "scdecode/visualization/scdecodePlots/man",
                       paste0(entry$function_name, ".Rd"))
    help_html <- capture.output(tools::Rd2HTML(topic, standalone = FALSE, no_links = TRUE,
                                               outputEncoding = "UTF-8"))
    showModal(modalDialog(title = entry$function_name, HTML(paste(help_html, collapse = "\n")),
                          easyClose = TRUE, footer = modalButton("关闭")))
  })

  output$export <- downloadHandler(
    filename = function() paste0("scdecode-", selection, ".R"),
    contentType = "text/plain; charset=UTF-8",
    content = function(file) {
      current <- validated()
      req(!is.null(current), identical(current$draft, input$draft),
          identical(current$draft$figure, input$figure), current$draft$revision == revision)
      studio_export(root, catalog[[selection]], bundles[[selection]],
                    current$draft$code, current$opts, file)
    }
  )
}

shinyApp(studio_ui(catalog), server)
