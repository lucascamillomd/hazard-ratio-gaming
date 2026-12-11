## Behavioural contract for the shared crash-recoverable R publisher.

source(file.path(repo_root(), "docker", "r", "transactional_publish.R"), local=TRUE)

make_publication_group <- function(directory, generation="new") {
  csv_path <- file.path(directory, "scores.csv")
  rds_path <- file.path(directory, "model.rds")
  json_path <- file.path(directory, "provenance.json")
  artifacts <- setNames(
    list(
      transactional_csv_artifact(
        data.frame(sample_id=c("a", "b"), score=c(1.25, 2.5)),
        validate=function(reopened) {
          if(!identical(reopened$sample_id, c("a", "b")))
            stop("CSV identifier validation failed")
        }),
      transactional_rds_artifact(
        list(generation=generation, coefficients=c(age=0.1, pc1=0.2)),
        validate=function(reopened) {
          if(!identical(reopened$generation, generation))
            stop("RDS model validation failed")
        }),
      transactional_json_artifact(
        list(schema_version=1L, operation="test_publication", generation=generation),
        validate=function(reopened) {
          if(!identical(reopened$operation, "test_publication"))
            stop("JSON provenance validation failed")
        })
    ),
    c(csv_path, rds_path, json_path)
  )
  list(paths=c(csv_path, rds_path, json_path), artifacts=artifacts)
}

write_prior_group <- function(paths) {
  bytes <- setNames(
    list(
      charToRaw("sample_id,score\nold,9\n"),
      serialize(list(generation="old", coefficients=c(age=9)), NULL, xdr=TRUE),
      charToRaw('{"schema_version":1,"operation":"old"}\n')
    ),
    paths
  )
  for(path in paths) writeBin(bytes[[path]], path)
  bytes
}

read_group_bytes <- function(paths) {
  setNames(lapply(paths, function(path) readBin(path, "raw", n=file.info(path)$size)), paths)
}

control_files <- function(directory) {
  list.files(directory, pattern="(backup|publish-journal|[.]staged)", all.files=TRUE)
}

test_that("serialization failure preserves every previous final exactly", {
  directory <- tempfile("r-publish-serialize-")
  dir.create(directory)
  group <- make_publication_group(directory)
  prior <- write_prior_group(group$paths)
  group$artifacts[[2]] <- transactional_artifact(
    serialize=function(path) stop("injected serialization failure"),
    reopen=readRDS,
    validate=function(value) invisible(value)
  )

  expect_error(transactional_publish(group$artifacts), "injected serialization failure")
  expect_identical(read_group_bytes(group$paths), prior)
  expect_identical(control_files(directory), character())
})

test_that("staged validation failure preserves every previous final exactly", {
  directory <- tempfile("r-publish-validate-")
  dir.create(directory)
  group <- make_publication_group(directory)
  prior <- write_prior_group(group$paths)
  group$artifacts[[2]] <- transactional_rds_artifact(
    list(generation="new"),
    validate=function(value) stop("injected staged validation failure")
  )

  expect_error(transactional_publish(group$artifacts), "injected staged validation failure")
  expect_identical(read_group_bytes(group$paths), prior)
  expect_identical(control_files(directory), character())
})

test_that("ordinary promotion failure rolls CSV RDS and JSON back byte-for-byte", {
  directory <- tempfile("r-publish-rollback-")
  dir.create(directory)
  group <- make_publication_group(directory)
  prior <- write_prior_group(group$paths)
  promotions <- 0L
  rename_with_failure <- function(from, to) {
    if(grepl("[.]staged$", from) && to %in% group$paths) {
      promotions <<- promotions + 1L
      if(promotions == 2L) return(FALSE)
    }
    file.rename(from, to)
  }

  expect_error(
    transactional_publish(group$artifacts, rename_file=rename_with_failure),
    "could not promote"
  )
  expect_identical(promotions, 2L)
  expect_identical(read_group_bytes(group$paths), prior)
  expect_identical(control_files(directory), character())
})

test_that("every precommit interruption boundary is recovered by the next run", {
  boundaries <- c(
    "after_precommit_marker",
    sprintf("after_backup:%d", 0:2),
    sprintf("after_promotion:%d", 0:2),
    "before_commit_marker"
  )
  for(boundary in boundaries) {
    directory <- tempfile(paste0("r-publish-interrupt-", gsub(":", "-", boundary), "-"))
    dir.create(directory)
    group <- make_publication_group(directory)
    prior <- write_prior_group(group$paths)
    checkpoint <- function(phase, index=NULL) {
      observed <- if(is.null(index)) phase else sprintf("%s:%d", phase, index)
      if(identical(observed, boundary))
        signal_transactional_interruption(paste("injected interruption at", boundary))
    }

    expect_error(
      transactional_publish(group$artifacts, checkpoint=checkpoint),
      "injected interruption",
      class="transactional_interruption"
    )
    expect_true(any(grepl("publish-journal", control_files(directory))))

    invalid <- group$artifacts
    invalid[[1]] <- transactional_artifact(
      serialize=function(path) stop("stop after recovery"),
      reopen=readLines,
      validate=function(value) invisible(value)
    )
    expect_error(transactional_publish(invalid), "stop after recovery")
    expect_identical(read_group_bytes(group$paths), prior, info=boundary)
    expect_identical(control_files(directory), character(), info=boundary)
    unlink(directory, recursive=TRUE)
  }
})

test_that("an interruption after the commit marker preserves the complete new group", {
  directory <- tempfile("r-publish-committed-")
  dir.create(directory)
  group <- make_publication_group(directory, generation="committed")
  write_prior_group(group$paths)
  checkpoint <- function(phase, index=NULL) {
    if(identical(phase, "after_commit_marker"))
      signal_transactional_interruption("injected interruption after commit")
  }
  expect_error(
    transactional_publish(group$artifacts, checkpoint=checkpoint),
    "injected interruption",
    class="transactional_interruption"
  )

  expect_identical(read.csv(group$paths[[1]])$sample_id, c("a", "b"))
  expect_identical(readRDS(group$paths[[2]])$generation, "committed")
  expect_identical(jsonlite::fromJSON(group$paths[[3]])$generation, "committed")

  next_group <- make_publication_group(directory, generation="next")
  expect_silent(transactional_publish(next_group$artifacts))
  expect_identical(readRDS(group$paths[[2]])$generation, "next")
  expect_identical(control_files(directory), character())
})

test_that("a backup without its exact journal is ambiguous and fails closed", {
  directory <- tempfile("r-publish-ambiguous-")
  dir.create(directory)
  group <- make_publication_group(directory)
  prior <- write_prior_group(group$paths)
  backup <- paste0(group$paths[[2]], ".backup")
  writeBin(charToRaw("ambiguous-backup"), backup)

  expect_error(transactional_publish(group$artifacts), "backup.*without.*journal")
  expect_identical(read_group_bytes(group$paths), prior)
  expect_identical(readBin(backup, "raw", n=file.info(backup)$size),
                   charToRaw("ambiguous-backup"))
})

test_that("shared R stage logging writes context and restores logger state", {
  skip_if_not_installed("logger")
  source(file.path(repo_root(), "docker", "r", "stage_logging.R"), local=TRUE)
  log_dir <- tempfile("stage-logs-")
  dir.create(log_dir)
  on.exit(unlink(log_dir, recursive=TRUE), add=TRUE)

  previous_appender <- logger::log_appender()
  previous_formatter <- logger::log_formatter()
  previous_layout <- logger::log_layout()
  previous_threshold <- logger::log_threshold()

  with_stage_logging(
    "03-score-bloodchem",
    log_dir=log_dir,
    context=list(dataset="NHANES_III", config_hash="abc123"),
    {
      logger::log_info("R logging smoke marker")
    })

  paths <- list.files(log_dir, pattern="\\.log$", full.names=TRUE)
  expect_length(paths, 1)
  rendered <- paste(readLines(paths, warn=FALSE), collapse="\n")
  expect_match(rendered, "stage=03-score-bloodchem", fixed=TRUE)
  expect_match(rendered, "dataset=NHANES_III", fixed=TRUE)
  expect_match(rendered, "config_hash=abc123", fixed=TRUE)
  expect_match(rendered, "R logging smoke marker", fixed=TRUE)
  expect_identical(logger::log_appender(), previous_appender)
  expect_identical(logger::log_formatter(), previous_formatter)
  expect_identical(logger::log_layout(), previous_layout)
  expect_identical(logger::log_threshold(), previous_threshold)
})
