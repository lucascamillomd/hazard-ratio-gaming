## Publish a group of related R artifacts so that a crash leaves either all old or
## all new files.
##
## Callers pass one named list of artifacts, keyed by final destination. Each
## artifact supplies its own serialization, reopening and format-specific
## validation. The publisher stages and validates the whole group, writes one
## persistent precommit journal, moves the previous files aside, moves every staged
## file into place and marks the group committed. If a later call finds a leftover
## journal, it restores all old files (precommit) or keeps all new files
## (committed) before staging anything new.

transactional_artifact <- function(serialize, reopen, validate) {
  if(!is.function(serialize) || !is.function(reopen) || !is.function(validate))
    stop("transactional artifact callbacks must be functions")
  structure(
    list(serialize=serialize, reopen=reopen, validate=validate),
    class="transactional_artifact"
  )
}

transactional_csv_artifact <- function(frame, validate=function(reopened) invisible(TRUE)) {
  expected <- as.data.frame(frame, stringsAsFactors=FALSE)
  transactional_artifact(
    serialize=function(path) write.csv(expected, path, row.names=FALSE),
    reopen=function(path) read.csv(path, stringsAsFactors=FALSE, check.names=FALSE),
    validate=function(reopened) {
      if(!identical(dim(reopened), dim(expected)) ||
         !identical(names(reopened), names(expected)))
        stop("CSV staged round-trip changed shape or columns")
      for(column in names(expected)) {
        if(!identical(is.na(reopened[[column]]), is.na(expected[[column]])))
          stop("CSV staged round-trip changed missingness in column ", column)
        if(is.numeric(expected[[column]])) {
          finite <- is.finite(expected[[column]])
          delta <- max(
            abs(reopened[[column]][finite] - expected[[column]][finite]) /
              pmax(abs(expected[[column]][finite]), 1),
            0
          )
          if(!is.finite(delta) || delta > 1e-9)
            stop("CSV staged round-trip lost numeric precision in column ", column)
        }
      }
      validate(reopened)
      invisible(TRUE)
    }
  )
}

transactional_rds_artifact <- function(object, validate=function(reopened) invisible(TRUE)) {
  transactional_artifact(
    serialize=function(path) saveRDS(object, path),
    reopen=readRDS,
    validate=validate
  )
}

transactional_json_artifact <- function(object, validate=function(reopened) invisible(TRUE)) {
  transactional_artifact(
    serialize=function(path) {
      payload <- jsonlite::toJSON(
        object, auto_unbox=TRUE, pretty=TRUE, null="null", digits=NA
      )
      writeLines(payload, path, useBytes=TRUE)
    },
    reopen=function(path) jsonlite::fromJSON(path, simplifyVector=FALSE),
    validate=validate
  )
}

signal_transactional_interruption <- function(message="injected transactional interruption") {
  condition <- structure(
    list(message=message, call=NULL),
    class=c("transactional_interruption", "error", "condition")
  )
  stop(condition)
}

.transactional_no_checkpoint <- function(phase, index=NULL) invisible(NULL)

.transactional_backup_path <- function(destination) paste0(destination, ".backup")

.transactional_id <- function(destinations) {
  digest::digest(
    paste0(paste(sort(destinations), collapse="\n"), "\n"),
    algo="sha256", serialize=FALSE
  )
}

.transactional_journal_path <- function(destinations) {
  first <- sort(destinations)[[1]]
  file.path(
    dirname(first),
    sprintf(".%s.publish-journal.json", substr(.transactional_id(destinations), 1L, 24L))
  )
}

.transactional_staged_paths <- function(destinations) {
  transaction <- substr(.transactional_id(destinations), 1L, 16L)
  vapply(seq_along(destinations), function(index) {
    destination <- destinations[[index]]
    file.path(
      dirname(destination),
      sprintf(".%s.%s.%03d.staged", basename(destination), transaction, index)
    )
  }, character(1))
}

.transactional_move <- function(from, to, rename_file, action) {
  if(!isTRUE(rename_file(from, to))) stop(action, ": ", to)
  invisible(TRUE)
}

.transactional_write_journal <- function(path, document, rename_file) {
  temporary <- paste0(path, ".staged")
  handed_over <- FALSE
  on.exit(if(!handed_over && file.exists(temporary)) unlink(temporary), add=TRUE)
  writeLines(
    jsonlite::toJSON(document, auto_unbox=TRUE, pretty=TRUE, null="null"),
    temporary,
    useBytes=TRUE
  )
  jsonlite::fromJSON(temporary, simplifyVector=FALSE)
  .transactional_move(temporary, path, rename_file, "could not publish transaction journal")
  handed_over <- TRUE
  invisible(path)
}

.transactional_load_journal <- function(path, destinations) {
  document <- tryCatch(
    jsonlite::fromJSON(path, simplifyVector=FALSE),
    error=function(error) stop("publication transaction journal is invalid: ", path)
  )
  required <- c("schema_version", "transaction_id", "state", "entries")
  if(!identical(sort(names(document)), sort(required)) ||
     !identical(document$schema_version, 1L) ||
     !identical(document$transaction_id, .transactional_id(destinations)) ||
     !document$state %in% c("precommit", "committed") ||
     !is.list(document$entries) || length(document$entries) != length(destinations))
    stop("publication transaction journal schema/group drift: ", path)

  observed <- vapply(document$entries, function(entry) entry$destination, character(1))
  if(anyDuplicated(observed) || !setequal(observed, destinations))
    stop("publication transaction journal destination drift: ", path)
  for(entry in document$entries) {
    expected_names <- c("destination", "backup", "staged", "had_original")
    if(!identical(sort(names(entry)), sort(expected_names)) ||
       !identical(entry$backup, .transactional_backup_path(entry$destination)) ||
       !is.logical(entry$had_original) || length(entry$had_original) != 1L ||
       dirname(entry$staged) != dirname(entry$destination) ||
       !endsWith(entry$staged, ".staged"))
      stop("publication transaction journal entry drift: ", path)
  }
  document
}

.transactional_cleanup <- function(paths) {
  failures <- character()
  for(path in unique(paths[file.exists(paths)])) {
    if(unlink(path) != 0L || file.exists(path)) failures <- c(failures, path)
  }
  failures
}

.transactional_recover <- function(journal, destinations, rename_file=file.rename) {
  document <- .transactional_load_journal(journal, destinations)
  entries <- document$entries
  if(identical(document$state, "committed")) {
    missing <- vapply(entries, function(entry) !file.exists(entry$destination), logical(1))
    if(any(missing))
      stop("committed publication is missing destination(s): ",
           paste(vapply(entries[missing], function(entry) entry$destination, character(1)),
                 collapse=", "))
    leftovers <- c(
      vapply(entries, function(entry) entry$backup, character(1)),
      vapply(entries, function(entry) entry$staged, character(1))
    )
    failures <- .transactional_cleanup(leftovers)
    if(length(failures) > 0L)
      stop("committed publication cleanup failed; journal retained: ", journal)
    if(unlink(journal) != 0L || file.exists(journal))
      stop("committed publication journal cleanup failed: ", journal)
    return(invisible(TRUE))
  }

  for(entry in entries) {
    final_exists <- file.exists(entry$destination)
    backup_exists <- file.exists(entry$backup)
    if(entry$had_original && !final_exists && !backup_exists)
      stop("precommit recovery lost prior bytes for destination: ", entry$destination)
    if(!entry$had_original && backup_exists)
      stop("precommit journal has unexpected prior backup: ", entry$backup)
  }

  for(entry in rev(entries)) {
    if(entry$had_original && file.exists(entry$backup)) {
      if(file.exists(entry$destination) &&
         (unlink(entry$destination) != 0L || file.exists(entry$destination)))
        stop("could not remove promoted output during rollback: ", entry$destination)
      .transactional_move(
        entry$backup, entry$destination, rename_file,
        "could not restore prior output during rollback"
      )
    } else if(!entry$had_original && file.exists(entry$destination)) {
      if(unlink(entry$destination) != 0L || file.exists(entry$destination))
        stop("could not remove new output during rollback: ", entry$destination)
    }
  }
  staged <- vapply(entries, function(entry) entry$staged, character(1))
  failures <- .transactional_cleanup(staged)
  if(length(failures) > 0L)
    stop("could not clean staged output(s) during rollback: ", paste(failures, collapse=", "))
  if(unlink(journal) != 0L || file.exists(journal))
    stop("could not remove recovered publication journal: ", journal)
  invisible(TRUE)
}

transactional_publish <- function(
  artifacts,
  rename_file=file.rename,
  checkpoint=.transactional_no_checkpoint
) {
  if(!is.list(artifacts) || length(artifacts) == 0L || is.null(names(artifacts)) ||
     anyNA(names(artifacts)) || any(!nzchar(names(artifacts))) || anyDuplicated(names(artifacts)))
    stop("transactional publication requires uniquely named artifacts")
  if(!is.function(rename_file) || !is.function(checkpoint))
    stop("transactional publication hooks must be functions")
  if(any(!vapply(artifacts, inherits, logical(1), what="transactional_artifact")))
    stop("every publication value must be a transactional artifact")

  parents <- vapply(names(artifacts), dirname, character(1))
  if(any(!dir.exists(parents)))
    stop("transactional publication destination parent does not exist")
  destinations <- names(artifacts)
  canonical <- vapply(
    destinations,
    function(path) file.path(normalizePath(dirname(path), winslash="/", mustWork=TRUE), basename(path)),
    character(1)
  )
  if(anyDuplicated(canonical)) stop("transactional publication destinations are not unique")
  names(artifacts) <- destinations
  journal <- .transactional_journal_path(destinations)
  backups <- vapply(destinations, .transactional_backup_path, character(1))

  if(file.exists(journal)) .transactional_recover(journal, destinations, rename_file)
  orphaned <- backups[file.exists(backups)]
  if(length(orphaned) > 0L)
    stop("publication backup exists without its exact journal: ", paste(orphaned, collapse=", "))
  checkpoint("after_recovery")

  staged <- setNames(.transactional_staged_paths(destinations), destinations)
  marker_written <- FALSE
  committed <- FALSE
  interrupted <- FALSE
  on.exit(if(!interrupted) .transactional_cleanup(staged), add=TRUE)
  result <- tryCatch({
    for(destination in destinations) {
      temporary <- staged[[destination]]
      if(file.exists(temporary) &&
         (unlink(temporary) != 0L || file.exists(temporary)))
        stop("could not remove orphaned staged artifact: ", temporary)
      artifact <- artifacts[[destination]]
      artifact$serialize(temporary)
      if(!file.exists(temporary)) stop("artifact serializer produced no staged file: ", destination)
      reopened <- artifact$reopen(temporary)
      artifact$validate(reopened)
    }

    entries <- lapply(destinations, function(destination) list(
      destination=destination,
      backup=.transactional_backup_path(destination),
      staged=unname(staged[[destination]]),
      had_original=file.exists(destination)
    ))
    document <- list(
      schema_version=1L,
      transaction_id=.transactional_id(destinations),
      state="precommit",
      entries=entries
    )
    .transactional_write_journal(journal, document, rename_file)
    marker_written <- TRUE
    checkpoint("after_precommit_marker")

    for(index in seq_along(entries)) {
      entry <- entries[[index]]
      if(entry$had_original)
        .transactional_move(
          entry$destination, entry$backup, rename_file,
          "could not stage prior output for rollback"
        )
      checkpoint("after_backup", index - 1L)
    }
    for(index in seq_along(entries)) {
      entry <- entries[[index]]
      .transactional_move(
        entry$staged, entry$destination, rename_file,
        "could not promote staged output"
      )
      checkpoint("after_promotion", index - 1L)
    }
    checkpoint("before_commit_marker")
    document$state <- "committed"
    .transactional_write_journal(journal, document, rename_file)
    committed <- TRUE
    checkpoint("after_commit_marker")
    .transactional_recover(journal, destinations, rename_file)
    invisible(destinations)
  }, error=function(condition) {
    if(inherits(condition, "transactional_interruption")) {
      interrupted <<- TRUE
      stop(condition)
    }
    if(marker_written && !committed) {
      recovery_error <- tryCatch({
        .transactional_recover(journal, destinations, rename_file)
        NULL
      }, error=function(error) error)
      if(!is.null(recovery_error))
        stop("output rollback failed; transaction journal retained at ", journal,
             ": ", conditionMessage(recovery_error))
    }
    stop(condition)
  })
  result
}
