# Install the locked CRAN source packages into an R user library.
if (getRversion() < "4.4.0") stop("Use system R 4.4.0 or newer to install the plotting libraries.")
options(timeout = max(300, getOption("timeout")))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1L) stop("Usage: Rscript scripts/install-r-dependencies.R [R-library-directory]")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[[1L]])
root <- dirname(dirname(normalizePath(script, mustWork = TRUE)))
lockfile <- file.path(root, "dependencies", "r", "packages.lock")
if (!file.exists(lockfile)) stop("Cannot find the R lockfile at ", lockfile)
records <- utils::read.delim(lockfile, colClasses = "character")

user_libraries <- strsplit(Sys.getenv("R_LIBS_USER"), .Platform$path.sep, fixed = TRUE)[[1L]]
target <- if (length(args)) args[[1L]] else if (length(user_libraries)) user_libraries[[1L]] else ""
if (!nzchar(target)) stop("Pass an R library directory or set R_LIBS_USER.")
target <- path.expand(target)
dir.create(target, recursive = TRUE, showWarnings = FALSE)
target <- normalizePath(target, mustWork = TRUE)
if (file.access(target, mode = 2L) != 0L) stop("Cannot write to the R library ", target)
.libPaths(c(target, .libPaths()))

installed_version <- function(package) {
  suppressWarnings(utils::packageDescription(package, lib.loc = target, fields = "Version"))
}

cran <- sub("/+$", "", Sys.getenv("SCDECODE_CRAN", "https://cloud.r-project.org"))
cache <- Sys.getenv("SCDECODE_R_SOURCE_CACHE", tempdir())
dir.create(cache, recursive = TRUE, showWarnings = FALSE)
download_source <- function(package, version, md5) {
  filename <- paste0(package, "_", version, ".tar.gz")
  path <- file.path(cache, filename)
  valid <- function(file) file.exists(file) && identical(unname(tools::md5sum(file)), md5)
  if (valid(path)) return(path)
  if (file.exists(path)) stop("Checksum mismatch for ", path)
  staging <- tempfile(tmpdir = cache)
  on.exit(unlink(staging))
  sources <- c(
    paste0(cran, "/src/contrib/", filename),
    paste0(cran, "/src/contrib/Archive/", package, "/", filename)
  )
  for (source in sources) {
    status <- tryCatch(suppressWarnings(utils::download.file(
      source, staging, mode = "wb", method = "libcurl", quiet = TRUE
    )), error = function(error) 1L)
    if (status == 0L) {
      if (!valid(staging)) stop("Checksum mismatch for ", source)
      if (!suppressWarnings(file.rename(staging, path)) && !valid(path)) {
        stop("Cannot save validated archive to ", path)
      }
      return(path)
    }
  }
  stop("Could not download ", filename, " from ", cran, " or its archive.")
}

add_png_build_paths <- function() {
  pkg_config <- Sys.which("pkg-config")
  if (!nzchar(pkg_config) || .Platform$OS.type == "windows") return(invisible(NULL))
  # svglite links libpng directly, including on systems with nonstandard prefixes.
  flags <- c(CPATH = "includedir", LIBRARY_PATH = "libdir")
  for (variable in names(flags)) {
    path <- suppressWarnings(system2(pkg_config, c(paste0("--variable=", flags[[variable]]),
                                                   "libpng"), stdout = TRUE, stderr = FALSE))
    if (length(path) == 1L && dir.exists(path)) {
      paths <- c(path, Sys.getenv(variable))
      do.call(Sys.setenv, setNames(list(paste(paths[nzchar(paths)], collapse = .Platform$path.sep)),
                                 variable))
    }
  }
}

# The lockfile lists dependencies before packages that use them.
for (i in seq_len(nrow(records))) {
  package <- records$package[[i]]
  version <- records$version[[i]]
  if (identical(installed_version(package), version)) next
  message("Installing ", package, " ", version)
  archive <- download_source(package, version, records$md5[[i]])
  if (package == "svglite") add_png_build_paths()
  utils::install.packages(archive, repos = NULL, type = "source", lib = target)
  if (!identical(installed_version(package), version)) {
    stop("Could not install ", package, " ", version, " in ", target,
         ". See the package build output above.")
  }
}
message("Locked plotting libraries installed in ", target)
