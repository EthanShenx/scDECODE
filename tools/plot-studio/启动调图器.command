#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
exec /usr/local/bin/Rscript --vanilla -e 'shiny::runApp(".", host = "127.0.0.1", launch.browser = TRUE)'
