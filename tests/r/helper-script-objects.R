## Repository root, found by walking up from the working directory (testthat runs
## each file with the working directory set to tests/r, not the repo root).
repo_root <- function(){
  directory <- normalizePath(getwd(), winslash="/", mustWork=TRUE)
  repeat {
    if(file.exists(file.path(directory, "docker", "r", "transactional_publish.R"))) return(directory)
    parent <- dirname(directory)
    if(identical(parent, directory)) stop("cannot locate the repository root from ", getwd())
    directory <- parent
  }
}
