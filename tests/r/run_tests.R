## Title: Run the R testthat suite inside the pinned hrgaming-r image
## Description: Entry point for `make test-r`. Runs every tests/r/test_*.R file
##   and exits non-zero on the first failure. The suite needs the repository
##   checkout but no data/ tree, so it runs anywhere the container runs.
## Usage: docker run --rm -v "$PWD:/work:ro" -w /work hrgaming-r:latest \
##          Rscript tests/r/run_tests.R

suppressMessages(library(testthat))

if(!file.exists("docker/r/transactional_publish.R"))
  stop("run from the repository root (the container mounts it at /work)")

testthat::test_dir("tests/r", reporter="summary", stop_on_failure=TRUE)
cat("R test suite passed\n")
