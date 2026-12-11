## Stage logging to a log file, shared by the R pipeline drivers.
##
## Source this helper from an R stage driver. Sourcing it alone changes no files and
## no logger state. with_stage_logging() restores the four global logger settings
## it changes, even when the stage fails.

.stage_logging_safe_stage <- function(stage){
  is.character(stage) && length(stage) == 1L && !is.na(stage) &&
    grepl("^[A-Za-z0-9][A-Za-z0-9_.-]*$", stage)
}

.stage_logging_sensitive_key <- function(key){
  grepl(
    "(^|[_.-])(auth|credential|password|secret|token|api[_-]?key)($|[_.-])",
    key,
    ignore.case=TRUE)
}

.stage_logging_flatten_context <- function(context, prefix=""){
  if(!is.list(context) || is.null(names(context)) || any(!nzchar(names(context))))
    stop("stage logging context must be a named list")
  fields <- character(0)
  for(key in sort(names(context))){
    qualified <- if(nzchar(prefix)) paste(prefix, key, sep=".") else key
    value <- context[[key]]
    if(.stage_logging_sensitive_key(qualified)){
      fields[qualified] <- "<redacted>"
    } else if(is.list(value)){
      fields <- c(fields, .stage_logging_flatten_context(value, qualified))
    } else {
      rendered <- paste(as.character(value), collapse=",")
      fields[qualified] <- gsub("[\r\n]", " ", rendered)
    }
  }
  fields
}

start_stage_logging <- function(stage, log_dir, context=list()){
  if(!.stage_logging_safe_stage(stage)) stop("invalid stage logging identifier")
  dir.create(log_dir, recursive=TRUE, showWarnings=FALSE)
  timestamp <- format(Sys.time(), "%Y%m%dT%H%M%OS6Z", tz="UTC")
  log_path <- file.path(log_dir, paste0(stage, "_", timestamp, ".log"))
  fields <- c(stage=stage, .stage_logging_flatten_context(context))
  context_text <- paste(paste(names(fields), fields, sep="="), collapse=" ")
  layout <- function(level, msg, namespace=NA_character_, .logcall=sys.call(),
                     .topcall=sys.call(-1), .topenv=parent.frame(), .timestamp=Sys.time())
    sprintf("%s | %-8s | %s | %s", format(.timestamp, "%Y-%m-%dT%H:%M:%OS3Z", tz="UTC"),
            level, context_text, msg)
  logger::log_threshold(logger::DEBUG)
  logger::log_formatter(logger::formatter_sprintf)
  logger::log_layout(layout)
  logger::log_appender(logger::appender_tee(log_path))
  logger::log_errors(traceback=TRUE)
  logger::log_info("stage started")
  invisible(log_path)
}

with_stage_logging <- function(stage, log_dir, context=list(), code){
  if(!.stage_logging_safe_stage(stage))
    stop("stage must contain only letters, digits, '.', '_' or '-'")
  if(!is.character(log_dir) || length(log_dir) != 1L || is.na(log_dir) || !nzchar(log_dir))
    stop("log_dir must be one non-empty path")

  expression <- substitute(code)
  caller <- parent.frame()
  dir.create(log_dir, recursive=TRUE, showWarnings=FALSE)
  if(!dir.exists(log_dir)) stop("could not create stage log directory: ", log_dir)

  timestamp <- format(Sys.time(), "%Y%m%dT%H%M%OS6Z", tz="UTC")
  log_path <- file.path(log_dir, paste0(stage, "_", timestamp, ".log"))
  flattened <- .stage_logging_flatten_context(context)
  context_fields <- c(stage=stage, flattened)
  context_text <- paste(paste(names(context_fields), context_fields, sep="="), collapse=" ")

  previous_appender <- logger::log_appender()
  previous_formatter <- logger::log_formatter()
  previous_layout <- logger::log_layout()
  previous_threshold <- logger::log_threshold()
  restore_function <- function(value){
    if(is.function(value)) return(value)
    get(as.character(value), envir=asNamespace("logger"), inherits=FALSE)
  }
  on.exit({
    logger::log_appender(restore_function(previous_appender))
    logger::log_formatter(restore_function(previous_formatter))
    logger::log_layout(restore_function(previous_layout))
    logger::log_threshold(previous_threshold)
  }, add=TRUE)

  layout <- function(level, msg, namespace=NA_character_, .logcall=sys.call(),
                     .topcall=sys.call(-1), .topenv=parent.frame(), .timestamp=Sys.time()){
    sprintf(
      "%s | %-8s | %s | %s",
      format(.timestamp, "%Y-%m-%dT%H:%M:%OS3Z", tz="UTC"),
      level,
      context_text,
      msg)
  }
  logger::log_threshold(logger::DEBUG)
  logger::log_formatter(logger::formatter_sprintf)
  logger::log_layout(layout)
  logger::log_appender(logger::appender_tee(log_path))
  logger::log_info("stage started")

  tryCatch(
    {
      value <- eval(expression, envir=caller)
      logger::log_info("stage completed")
      invisible(value)
    },
    error=function(condition){
      calls <- paste(vapply(sys.calls(), deparse1, character(1)), collapse=" <- ")
      logger::log_error("stage failed: %s | calls: %s", conditionMessage(condition), calls)
      stop(condition)
    })
}
