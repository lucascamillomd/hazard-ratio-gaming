"""Shared durable logging for pipeline stage drivers.

Importing this module does not create directories or mutate Loguru's global sinks.
Each configured invocation owns its file and console sinks and removes them when
the invocation finishes.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from loguru import logger

from hrgaming.configuration import LoggingConfig, load_analysis
from hrgaming.credential_safety import is_sensitive_key_name
from hrgaming.paths import require_not_merge_owned


class _ProgressWriter:
    """Tee stdout byte-for-byte while copying complete lines to the stage log."""

    def __init__(self, stage_logger: Any, delegate: Any) -> None:
        self._logger = stage_logger
        self._delegate = delegate
        self._buffer = ""

    def write(self, text: str) -> int:
        """Write unchanged stdout, then buffer a copy for durable logging."""
        written = self._delegate.write(text)
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line:
                self._logger.info("{}", line)
        return written

    def flush(self) -> None:
        """Flush stdout and log a final partial line."""
        self._delegate.flush()
        if self._buffer:
            self._logger.info("{}", self._buffer)
            self._buffer = ""


_SAFE_STAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_FORMAT = (
    "{time:YYYY-MM-DDTHH:mm:ss.SSS!UTC} | {level:<8} | "
    "{extra[stage_context]} | {message}\n{exception}"
)


def stage_context(
    *,
    config_paths: Sequence[Path] = (),
    inputs: Sequence[Path] = (),
    outputs: Sequence[Path] = (),
    effective_config_hash: str | None = None,
    overrides: Sequence[Mapping[str, object]] = (),
    invocation: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build safe common context for one declared stage invocation.

    Args:
        config_paths: Ordered configuration files controlling the invocation.
            Existing file bytes are hashed in declaration order. A missing path
            contributes an explicit marker so setup can still log the later failure.
        inputs: Declared input paths, whether or not they currently exist.
        outputs: Declared output paths, whether or not they currently exist.
        effective_config_hash: Hash of a materialized effective configuration.
            When supplied, this becomes ``config_hash`` and the source-file hash
            remains available as ``config_source_hash``.
        overrides: Validated effective-configuration override ledger.
        invocation: Additional non-secret invocation controls, such as resolved
            destination-directory overrides.

    Returns:
        A context mapping containing the combined configuration hash and string
        inventories of declared inputs and outputs.
    """
    digest = sha256()
    for path in config_paths:
        candidate = Path(path)
        digest.update(candidate.read_bytes() if candidate.is_file() else b"<missing>")
    source_hash = digest.hexdigest()
    context: dict[str, object] = {
        "config_hash": effective_config_hash or source_hash,
        "inputs": [str(Path(path).resolve()) for path in inputs],
        "outputs": [str(Path(path).resolve()) for path in outputs],
    }
    if effective_config_hash is not None:
        context["config_source_hash"] = source_hash
    if overrides:
        context["overrides"] = {
            f"{entry['section']}.{entry['field']}": {
                "configured_value": entry["configured_value"],
                "effective_value": entry["effective_value"],
                "source": entry["source"],
            }
            for entry in overrides
        }
    if invocation:
        context.update(invocation)
    return context


def run_stage(
    stage: str,
    operation: Callable[[], Any],
    *,
    log_dir: Path,
    config_paths: Sequence[Path] = (),
    inputs: Sequence[Path] = (),
    outputs: Sequence[Path] = (),
    effective_config_hash: str | None = None,
    overrides: Sequence[Mapping[str, object]] = (),
    invocation: Mapping[str, object] | None = None,
    capture_progress: bool = True,
    logging_config: LoggingConfig | None = None,
) -> Any:
    """Run a driver operation inside the standard durable logging lifecycle."""
    context = stage_context(
        config_paths=config_paths,
        inputs=inputs,
        outputs=outputs,
        effective_config_hash=effective_config_hash,
        overrides=overrides,
        invocation=invocation,
    )
    with configure_stage_logging(
        stage,
        log_dir=log_dir,
        context=context,
        logging_config=logging_config,
    ) as stage_logger:
        if not capture_progress:
            return operation()
        writer = _ProgressWriter(stage_logger, sys.stdout)
        with redirect_stdout(writer):
            value = operation()
        writer.flush()
        return value


def _safe_text(value: object) -> str:
    """Render one context value without permitting multiline log injection."""
    return str(value).replace("\r", r"\r").replace("\n", r"\n")


def _flatten_context(
    values: Mapping[str, object], *, prefix: str = ""
) -> Iterator[tuple[str, str]]:
    """Yield deterministic flattened context pairs with credential values redacted."""
    for key in sorted(values):
        qualified = f"{prefix}.{key}" if prefix else key
        value = values[key]
        if is_sensitive_key_name(qualified):
            yield qualified, "<redacted>"
        elif isinstance(value, Mapping):
            nested = cast(Mapping[str, object], value)
            yield from _flatten_context(nested, prefix=qualified)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            yield qualified, ",".join(_safe_text(item) for item in value)
        else:
            yield qualified, _safe_text(value)


def _render_context(stage: str, context: Mapping[str, object]) -> str:
    """Render stage and caller context in a stable, grep-friendly form."""
    fields = [("stage", stage), *_flatten_context(context)]
    return " ".join(f"{key}={value}" for key, value in fields)


@contextmanager
def configure_stage_logging(
    stage: str,
    *,
    log_dir: Path,
    context: Mapping[str, object],
    logging_config: LoggingConfig | None = None,
    log_path: Path | None = None,
) -> Generator[Any]:
    """Configure console and timestamped-file logging for one stage invocation.

    Args:
        stage: Stable stage or driver identifier used in every record and filename.
        log_dir: Directory that will receive the timestamped UTF-8 log file.
        context: Non-secret run metadata such as configuration hashes, datasets,
            and declared inputs or outputs. Values under credential-like keys are
            replaced with ``<redacted>`` recursively.
        logging_config: Validated immutable sink thresholds. If omitted, load the
            ``run`` concern of the canonical analysis configuration.
        log_path: Explicit workflow log destination, or a timestamped file when omitted.

    Yields:
        A Loguru logger bound to this invocation's safe stage context.

    Raises:
        ValueError: If ``stage`` is not safe for use in a filename.
        BaseException: Re-raises any exception from the managed stage after
            recording its traceback.

    Notes:
        Loguru installs handler 0 as an implicit stderr sink. After both explicit
        sinks are installed, the first successful stage configuration removes that
        library default so records are not duplicated. Each invocation later removes
        only its two owned sinks; any sinks a caller added remain untouched.
    """
    if not _SAFE_STAGE.fullmatch(stage):
        raise ValueError("stage must contain only letters, digits, '.', '_' or '-'")
    if not isinstance(context, Mapping):
        raise TypeError("context must be a mapping")
    levels = load_analysis().run if logging_config is None else logging_config
    if not isinstance(levels, LoggingConfig):
        raise TypeError("logging_config must be a LoggingConfig")

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    log_path = Path(log_path) if log_path is not None else log_dir / f"{stage}_{timestamp}.log"
    require_not_merge_owned(log_path, stage=stage, role="log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    stage_context = _render_context(stage, context)

    def belongs_to_run(record: Mapping[str, Any]) -> bool:
        """Select records bound to this invocation for its two owned sinks."""
        extra = record["extra"]
        return isinstance(extra, Mapping) and extra.get("_hrgaming_stage_run") == run_id

    sink_ids: list[int] = []
    try:
        sink_ids.append(
            logger.add(
                sys.stderr,
                level=levels.console_level,
                format=_FORMAT,
                filter=belongs_to_run,
                colorize=False,
                backtrace=True,
                diagnose=False,
            )
        )
        sink_ids.append(
            logger.add(
                log_path,
                level=levels.file_level,
                format=_FORMAT,
                filter=belongs_to_run,
                colorize=False,
                encoding="utf-8",
                backtrace=True,
                diagnose=False,
            )
        )
    except BaseException:
        for sink_id in reversed(sink_ids):
            try:
                logger.remove(sink_id)
            except ValueError:
                pass
        raise

    # Handler 0 is Loguru's import-time default, not a caller-configured sink.
    # Replace it only after both owned sinks are installed successfully, so a
    # setup failure leaves the caller's complete prior logger state untouched.
    try:
        logger.remove(0)
    except ValueError:
        pass

    stage_logger = logger.bind(_hrgaming_stage_run=run_id, stage_context=stage_context)
    try:
        stage_logger.info("stage started")
        yield stage_logger
    except SystemExit as exc:
        if exc.code is None or exc.code == 0:
            stage_logger.info("stage completed")
        else:
            stage_logger.error("stage exited with status {}", exc.code)
        raise
    except Exception:
        stage_logger.exception("stage failed")
        raise
    except BaseException:
        stage_logger.exception("stage interrupted")
        raise
    else:
        stage_logger.info("stage completed")
    finally:
        for sink_id in sink_ids:
            logger.remove(sink_id)
