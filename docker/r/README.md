# Containerized R processing (`hrgaming-r`)

The R test suite (`make test-r`) runs inside one Docker image built against the
Bioconductor 3.19 release, and `docker/r/run_r.sh` runs any R stage script under
`docker/r/stages/` in that image. The current pipeline has no R stage. Every
acquisition, build and scoring rule is Python, and no Snakemake rule calls this
image. The host needs Docker but no R toolchain.

The Dockerfile pins the base image by digest, and it pins the primary CRAN versions
and the BioAge source commit. **`docker/r/renv.lock` records every R package version
the build produced** (214 packages, R 4.4.1). `make renv-check` compares a built
image against that lock and fails if any version differs.

## Base image

**`bioconductor/bioconductor_docker@sha256:c74fd973…`** (tag `RELEASE_3_19`,
R 4.4.1, Bioconductor 3.19).

The 3.19 release ships **sesame 1.22.x and sesameData 1.22.x**, which the image
installs, although no current R script uses them (see the package table below).
`BiocManager` inside the image is locked to the 3.19 release, so
`BiocManager::install()` resolves Bioconductor packages to their 3.19 versions.

### The pinned digest

`RELEASE_3_19` is a moving tag within its release line, so `Dockerfile.r` pins the
**multi-platform index digest** instead. The single `FROM` line still resolves on
both `linux/amd64` and `linux/arm64`. `docker/r/BASE_IMAGE_DIGEST` records the
resolved digests, and `tests/test_docker_r_environment.py` checks that file against
the `FROM` line:

| key | digest |
|-----|--------|
| index | `sha256:c74fd973f50818c4044225c8cfcf318fa11087d5df1b6a08a5a604abbe91195a` |
| linux/amd64 | `sha256:4ad625d91f659345aa3d60a9c9a4713517c0c1c7af265806fe6820eddab17ed4` |
| linux/arm64 | `sha256:0d30d92ae2f05516e0ebe87aca0867967df6e1f5865f59bf16db466b24209bcd` |

To resolve the digests again (this needs registry access):

```bash
docker pull bioconductor/bioconductor_docker:RELEASE_3_19
docker buildx imagetools inspect bioconductor/bioconductor_docker:RELEASE_3_19
# top-level "Digest:" -> the FROM line in docker/r/Dockerfile.r
#                     -> the `index` key in docker/r/BASE_IMAGE_DIGEST
```

### Failed installs fail the build

`install.packages()` and `BiocManager::install()` only *warn* when an install fails,
and `R -e` still exits 0. A truncated source tarball could therefore leave an image
without `sesame` while the build reports success. The last layer of the Dockerfile
calls `requireNamespace()` on every package it installs and calls `stop()` if any is
missing, so such a failure stops the build.

### Sources are not checksummed

The lock records versions, not bit-identical sources. CRAN and Bioconductor source
tarballs for a given version rarely change, but this build does not verify their
checksums. A bit-identical rebuild for archiving therefore needs the built image as
well as the source repository.

## Dependency lock (`docker/r/renv.lock`)

The image installs packages directly, not through `renv::restore()`. renv is used
only to **snapshot** the built library and to **verify** a rebuild against it.

```bash
make renv-lock     # rebuild the image, then write docker/r/renv.lock from it
make renv-check    # compare the current image against docker/r/renv.lock
```

`docker/r/snapshot_renv.R` implements both modes. `--check` stops with an error on a
missing package, a version mismatch, an installed package missing from the lock, or
a different R version. `make test-r` runs it first.

## R tests (`make test-r`)

```bash
make test-r        # renv-check, then testthat in the container
```

`tests/r/` holds a testthat suite that reads no repository data. It tests the shared
transactional publisher and stage logging on synthetic inputs.
`tests/r/helper-script-objects.R` locates the repository root.

## What is pinned, and what is not

Three pins fix the identity of this image, and Bioconductor is left unpinned:

1. **The base image, by digest.** The Dockerfile uses
   `FROM bioconductor/bioconductor_docker@sha256:...`, not the moving
   `RELEASE_3_19` tag.
2. **CRAN, by dated snapshot.** All CRAN packages come from a Posit Package Manager
   snapshot (`.../jammy/2026-07-25`), which `Rprofile.site` sets for every R
   process. To change a dependency source, edit the Dockerfile, review the
   resulting package changes, and only then regenerate the lock.
3. **BioAge, by commit.** See below.

**Bioconductor packages can change within the release line.**
`BiocManager::install()` resolves `sesame`, `sesameData` and `BiocParallel` within
the 3.19 *release line*, which is stable but not frozen, so a package can receive a
patch release. `docker/r/renv.lock` records the resolved versions and
`make renv-check` fails if any of them changes, so such a change cannot go
unnoticed. Unlike CRAN, though, Bioconductor is not pinned to a date, and a rebuild
months from now may need a regenerated lock.

## Packages installed

`docker/r/renv.lock` records every version below, together with the transitive
packages that the base image and these installs bring in. The current R code
(`docker/r/stage_logging.R`, `docker/r/transactional_publish.R`,
`docker/r/snapshot_renv.R` and `tests/r/`) uses logger, renv and testthat, plus the
`digest` and `jsonlite` packages that the base image already provides. The packages
marked "no current R script" are installed, and the final check in the Dockerfile
requires them. Removing one needs a Dockerfile edit, an image rebuild and a
regenerated lock.

| package      | source                       | pin                         | used by |
|--------------|------------------------------|-----------------------------|---------|
| data.table   | CRAN (`install_version`)     | 1.15.4                      | no current R script |
| dplyr        | CRAN (`install_version`)     | 1.1.4                       | no current R script |
| glmnet       | CRAN (`install_version`)     | 4.1-8                       | no current R script |
| survival     | CRAN (`install_version`)     | 3.6-4                       | no current R script |
| renv         | CRAN (`install_version`)     | 1.0.7                       | docker/r/snapshot_renv.R (lock and check only) |
| testthat     | CRAN (`install_version`)     | 3.2.1                       | tests/r/ (`make test-r`) |
| logger       | CRAN (`install_version`)     | 0.4.2                       | R stage logging |
| nanoparquet  | CRAN (`install_version`)     | 0.5.1                       | no current R script |
| yaml         | base image                   | 2.3.8 (locked)              | no current R script |
| sesame       | Bioconductor 3.19            | release line                | no current R script |
| sesameData   | Bioconductor 3.19            | release line                | no current R script |
| BiocParallel | Bioconductor 3.19            | release line                | sesame dependency |
| flexsurv     | BioAge dependency            | resolved at build (locked)  | no current R script |
| survey       | BioAge dependency            | resolved at build (locked)  | no current R script |
| BioAge       | GitHub `dayoonkwon/BioAge`   | `Dockerfile.r` commit       | no current R script |

### BioAge is not on CRAN

`BioAge` is distributed only on GitHub (`dayoonkwon/BioAge`), and the image installs
it with `remotes::install_github`. The Dockerfile fixes the BioAge source at commit
`b1f9fc02f086cd4aa74185f2335ab1366082e7fe`. Its transitive CRAN dependencies come
from the dated snapshot above. The Dockerfile and `renv.lock` fix these dependency
versions, and shell variables cannot override them.

No R code in the repository calls BioAge. The NHANES cohort builder reads BioAge's
`NHANES3.rda` and `NHANES4.rda` data files in Python (`pyreadr`). They are downloaded
at the same commit into `data/raw/NHANES_III/` and `data/raw/NHANES_IV/`.

### ExperimentHub cache

The image sets the ExperimentHub and AnnotationHub cache to `/work/.cache`, and
`run_r.sh` creates and mounts `<repo>/.cache/ExperimentHub`. Reference data that a
Bioconductor package downloads at run time therefore persists across
`docker run --rm` invocations.

## Build

```bash
docker/r/build.sh                            # -> hrgaming-r:latest
IMAGE_TAG=hrgaming-r:3.19 docker/r/build.sh  # custom tag
```

## Run an R stage

`run_r.sh` mounts the repo root at `/work` (`-w /work`), so scripts, configuration
and tests resolve as usual. Before Docker starts, the wrapper also resolves the
physical host directories behind the four data children and mounts them at
`/work/data/{raw,external,interim,processed}`. Ordinary checkouts and worktrees whose
data children are absolute symlinks then behave the same way. The wrapper stops with
an error if a child is missing or is not a directory. It uses Docker `--mount` bind
arguments, which make Docker refuse a missing source instead of creating an empty
one. It rejects resolved mount sources that contain control characters or a comma
(the `--mount` key-value delimiter). Spaces and colons are allowed.

Stage runs mount `raw` and `external` read-only and mount `interim` and `processed`
read-write. A `tests/r/run_tests.R` run mounts the repository and all four data
directories read-only. Every read-only bind uses `bind-recursive=readonly`, so a
writable host submount cannot bypass the parent's read-only setting. Each
recursive read-only bind also sets `bind-propagation=rprivate`, which Docker requires
for this mode. If the daemon refuses that combination, container creation fails
before R starts. Writable binds use neither option.

Recursive read-only mounts require [Docker Engine 25.0 or later](https://docs.docker.com/engine/release-notes/25.0/)
and a Linux daemon kernel 5.12 or later. For Docker Desktop, the requirement applies
to its embedded daemon and kernel. Before `docker run`, the wrapper reads the
daemon's `Server.APIVersion` and requires API 1.44 or later, the API version of
Engine 25. If the query fails, returns a missing or malformed value, or reports an
older API, the wrapper stops before creating a container. The check reads the server
version, not the locally installed client version, and it compares the major and
minor numbers as integers rather than as strings or floats.

An older Engine rejects the recursive mount option, and an older kernel returns an
error when recursive read-only is requested. In both cases the wrapper stops before
R starts, rather than running with writable submounts. See Docker's
[recursive bind-mount documentation](https://docs.docker.com/engine/storage/bind-mounts/#recursive-mounts).

The wrapper rejects any physical directory overlap between a writable data root and
a read-only root, and between the two writable roots, so symlink aliases or nested
roots cannot get around these settings. It never creates data directories. It then
calls `Rscript` with the stage script path:

```bash
docker/r/run_r.sh docker/r/stages/<name>.R [args...]
```

A stage script writes to the physically resolved host `data/interim/` or
`data/processed/` through the bind mounts. The wrapper requires the full path from
the repository root and passes any extra arguments to `Rscript` unchanged. Before
starting Docker, it reads the host repository's Git commit, checks that it is a full
40-character hash, and passes it to the container as `HRGAMING_GIT_COMMIT`. Scripts
can then record the commit even when `/work/.git` is a worktree pointer to a
directory outside the bind mount.
