studio_ui <- function(catalog) {
  tags <- htmltools::tags
  keys <- names(catalog)
  choices <- stats::setNames(keys, vapply(catalog, function(entry) entry$label, ""))
  figure_input <- shiny::selectInput(
    "figure", "当前图形", choices, selected = "source-waterfall", selectize = FALSE,
    width = "100%"
  )
  info <- RColorBrewer::brewer.pal.info
  family <- factor(info$category, levels = c("qual", "div", "seq"),
                   labels = c("定性", "发散", "顺序"))
  palettes <- split(rownames(info), family)
  palette_input <- function(id, label, automatic) {
    shiny::selectInput(id, label, choices = c(stats::setNames(list(""), automatic), palettes),
                       selected = "", selectize = FALSE, width = "100%")
  }

  shiny::bootstrapPage(
    title = "scDECODE · ggplot2 调图台", lang = "zh-CN",
    tags$head(
      tags$meta(name = "viewport", content = "width=device-width, initial-scale=1"),
      tags$link(rel = "stylesheet", href = "studio.css"),
      tags$script(src = "studio.js", defer = NA)
    ),
    tags$main(id = "studio", class = "studio", `data-phase` = "loading",
      tags$header(class = "masthead",
        tags$div(class = "identity",
          tags$span(class = "wordmark", "scDECODE"),
          tags$h1("ggplot2 调图台")
        ),
        tags$div(class = "export-wrap",
          shiny::downloadButton("export", "导出 R 脚本", icon = NULL,
            title = "下载当前预览的绘图函数和参数")
        )
      ),
      tags$section(class = "figure-picker", `aria-label` = "选择案例图形",
        tags$div(class = "case-name",
          tags$span(class = "context-label", "案例"),
          tags$strong("scSAID 银屑病")
        ),
        figure_input
      ),
      tags$div(class = "workbench",
        tags$section(class = "code-pane", `aria-labelledby` = "code-heading",
          tags$header(class = "pane-heading",
            tags$h2(id = "code-heading", "绘图函数"),
            tags$div(class = "editor-actions",
              tags$button(id = "restore", type = "button", disabled = NA, "还原默认"),
              shiny::actionButton("run", "运行", icon = NULL,
                title = "立即运行 (⌘ 或 Ctrl + Enter)")
            )
          ),
          tags$div(class = "source-editor",
            tags$pre(id = "line-numbers", `aria-hidden` = "true"),
            tags$div(class = "source-body",
              tags$pre(id = "source-highlight", `aria-hidden` = "true"),
              tags$textarea(id = "code", class = "shiny-input-textarea form-control",
                `aria-label` = "R 绘图函数源码", spellcheck = "false",
                autocorrect = "off", autocapitalize = "off", wrap = "off")
            )
          ),
          tags$footer(class = "editor-foot",
            tags$span("停止输入后自动预览"),
            tags$span(tags$kbd(id = "modifier-key", "Ctrl"), " + ", tags$kbd("Enter"), " 立即运行")
          )
        ),
        tags$section(class = "preview-pane", `aria-labelledby` = "preview-heading",
          tags$header(class = "pane-heading",
            tags$h2(id = "preview-heading", "图形预览"),
            shiny::actionLink("plot_help", "R 帮助", title = "查看当前图形的符号和结果解读")
          ),
          tags$div(class = "canvas",
            shiny::imageOutput("preview", width = "100%", height = "auto"),
            tags$span(class = "canvas-placeholder", "正在载入图形…")
          ),
          tags$div(class = "feedback", role = "status", `aria-live` = "polite",
            tags$span(class = "status-dot", `aria-hidden` = "true"),
            tags$span(id = "draft-status", "正在载入…")
          ),
          tags$div(class = "server-status", `aria-hidden` = "true",
            shiny::textOutput("status")
          ),
          tags$fieldset(class = "parameters",
            tags$legend("绘图参数"),
            shiny::textInput("title", "图标题", "", placeholder = "使用图的默认标题", width = "100%"),
            tags$div(class = "numeric-controls",
              shiny::numericInput("base_size", "基础字号 (pt)", 11, min = 5, max = 40, step = 0.5),
              shiny::numericInput("width", "图宽 (in)", 7, min = 1, max = 24, step = 0.1),
              shiny::numericInput("height", "图高 (in)", 5, min = 1, max = 24, step = 0.1)
            ),
            tags$div(class = "palette-controls",
              palette_input("palette", "整图配色 · RColorBrewer", "按色标使用默认方案"),
              tags$details(
                tags$summary("分别设置色标"),
                palette_input("categorical_palette", "类别", "跟随整图方案（默认 Dark2）"),
                palette_input("diverging_palette", "带正负号的数值", "跟随整图方案（默认 RdBu）"),
                palette_input("sequential_palette", "非负数值", "跟随整图方案（默认 Blues）")
              )
            )
          )
        )
      )
    )
  )
}
