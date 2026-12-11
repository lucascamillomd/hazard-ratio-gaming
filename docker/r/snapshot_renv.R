## Title: Snapshot or verify the R library of the pinned hrgaming-r image
## Description: Writes docker/r/renv.lock from the packages installed in the
##   built image (`make renv-lock`), or checks a rebuilt image against that lock
##   (`make renv-check`, which `make test-r` also runs first). The image installs
##   packages directly rather than through renv::restore(), so the lock records
##   what a build produced and does not drive the install. The check stops with an
##   error on a missing package, a version mismatch, an unrecorded extra package
##   or a different R version.
## Inputs: The container's R library paths (.libPaths()) and, for --check, the
##   lockfile given on the command line.
## Outputs: --write <lockfile> writes the lockfile. --check <lockfile> prints a
##   report and exits non-zero if anything differs.
## Usage: Rscript docker/r/snapshot_renv.R --write /lock/renv.lock
##        Rscript docker/r/snapshot_renv.R --check /lock/renv.lock

args <- commandArgs(trailingOnly=TRUE)
if(length(args) != 2 || !(args[1] %in% c("--write", "--check")))
  stop("usage: Rscript snapshot_renv.R {--write|--check} <lockfile>")
mode <- args[1]
lockfile <- args[2]

suppressMessages(library(renv))

# Return the installed non-base packages across all library paths, as a vector of
# versions named by package.
installed_versions <- function(){
  ip <- installed.packages(lib.loc=.libPaths(), noCache=TRUE)
  ip <- ip[is.na(ip[, "Priority"]) | ip[, "Priority"] != "base", , drop=FALSE]
  # When a package is in several library paths, keep the first one, which is the
  # copy library() would load.
  ip <- ip[!duplicated(ip[, "Package"]), , drop=FALSE]
  stats::setNames(as.character(ip[, "Version"]), as.character(ip[, "Package"]))
}

if(mode == "--write"){
  project <- file.path(tempdir(), "renv-snapshot-project")
  dir.create(project, showWarnings=FALSE, recursive=TRUE)
  renv::snapshot(project=project, library=.libPaths(), lockfile=lockfile,
                 type="all", prompt=FALSE, force=TRUE)
  lock <- renv::lockfile_read(lockfile)
  cat(sprintf("wrote %s: R %s, %d packages\n", lockfile, lock$R$Version, length(lock$Packages)))
  quit(save="no", status=0)
}

lock <- renv::lockfile_read(lockfile)
recorded <- vapply(lock$Packages, function(p) p$Version, character(1))
names(recorded) <- vapply(lock$Packages, function(p) p$Package, character(1))
have <- installed_versions()

problems <- character(0)
if(!identical(as.character(lock$R$Version), as.character(getRversion())))
  problems <- c(problems, sprintf("R version: lock %s, image %s",
                                  lock$R$Version, as.character(getRversion())))
missing_pkgs <- setdiff(names(recorded), names(have))
if(length(missing_pkgs) > 0)
  problems <- c(problems, sprintf("missing from image: %s", paste(sort(missing_pkgs), collapse=", ")))
extra_pkgs <- setdiff(names(have), names(recorded))
if(length(extra_pkgs) > 0)
  problems <- c(problems, sprintf("installed but not in lock: %s",
                                  paste(sort(extra_pkgs), collapse=", ")))
shared <- intersect(names(recorded), names(have))
changed <- shared[recorded[shared] != have[shared]]
if(length(changed) > 0)
  problems <- c(problems, sprintf("version mismatch: %s",
                                  paste(sprintf("%s lock %s != image %s", changed,
                                                recorded[changed], have[changed]),
                                        collapse="; ")))

if(length(problems) > 0){
  cat("renv-check FAILED\n")
  cat(paste0("  - ", problems, "\n"), sep="")
  cat("Regenerate with `make renv-lock` only if the change is intended.\n")
  quit(save="no", status=1)
}
cat(sprintf("renv-check OK: R %s, %d packages match %s\n",
            lock$R$Version, length(recorded), lockfile))
