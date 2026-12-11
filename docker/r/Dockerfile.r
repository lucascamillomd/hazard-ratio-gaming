# syntax=docker/dockerfile:1
# R 4.4 and Bioconductor 3.19, pinned by the multi-platform index digest.
# The dated CRAN snapshot fixes the transitive dependencies. dbplyr 2.5.0 works with
# the pinned dplyr 1.1.4, and newer dbplyr versions need a different dplyr API.
# renv.lock records the built library. A rebuild still depends on Bioconductor and
# ExperimentHub staying available, which this image cannot pin.
FROM bioconductor/bioconductor_docker@sha256:c74fd973f50818c4044225c8cfcf318fa11087d5df1b6a08a5a604abbe91195a

ENV CRAN_SNAPSHOT=https://packagemanager.posit.co/cran/__linux__/jammy/2026-07-25

RUN printf '%s\n' \
      'options(repos = c(CRAN = Sys.getenv("CRAN_SNAPSHOT")))' \
      'options(HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(), paste(getRversion(), R.version$platform, R.version$arch, R.version$os)))' \
      'options(timeout = 1800)' \
      >> "${R_HOME}/etc/Rprofile.site"

RUN R -q -e 'if(!requireNamespace("remotes", quietly=TRUE)) install.packages("remotes", repos=Sys.getenv("CRAN_SNAPSHOT"))'

RUN R -q -e 'remotes::install_version("data.table", version="1.15.4", repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")' \
 && R -q -e 'remotes::install_version("dplyr",      version="1.1.4",  repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")' \
 && R -q -e 'remotes::install_version("glmnet",     version="4.1-8",  repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")' \
 && R -q -e 'remotes::install_version("survival",   version="3.6-4",  repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")'

RUN R -q -e 'remotes::install_version("logger", version="0.4.2", repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")'

RUN R -q -e 'remotes::install_version("dbplyr", version="2.5.0", repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")'

RUN R -q -e 'remotes::install_version("nanoparquet", version="0.5.1", repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")'

RUN R -q -e 'remotes::install_version("renv",     version="1.0.7", repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")' \
 && R -q -e 'remotes::install_version("testthat", version="3.2.1", repos=Sys.getenv("CRAN_SNAPSHOT"), upgrade="never")'

RUN R -q -e 'BiocManager::install(c("sesame","sesameData","BiocParallel"), update=FALSE, ask=FALSE)'

ENV BIOAGE_REF=b1f9fc02f086cd4aa74185f2335ab1366082e7fe
RUN R -q -e "remotes::install_github('dayoonkwon/BioAge', ref='${BIOAGE_REF}', upgrade='never', dependencies=TRUE)"

RUN R -q -e 'required <- c("BioAge","BiocParallel","data.table","dplyr","flexsurv","glmnet","logger","nanoparquet","renv","sesame","sesameData","survey","survival","testthat","yaml"); \
  absent <- required[!vapply(required, requireNamespace, logical(1), quietly=TRUE)]; \
  if(length(absent) > 0) stop("required R packages failed to install: ", paste(absent, collapse=", ")); \
  cat("all", length(required), "required R packages present\n")'

ENV EXPERIMENT_HUB_CACHE=/work/.cache/ExperimentHub
ENV ANNOTATION_HUB_CACHE=/work/.cache/AnnotationHub
ENV SESAMEDATA_CACHE=/work/.cache/ExperimentHub

WORKDIR /work
CMD ["R", "--version"]
