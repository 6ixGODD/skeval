"""Console utilities for formatted output and user interaction.

Provides functions for printing messages with different levels (info,
warning, error, success), displaying progress spinners, prompting for
user input, and formatting various types of data for console output.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
import textwrap
import typing as t

import halo

from .ansi import AnsiFormatter

spinner = halo.Halo(spinner="dots")


def success(message: str, /, prefix: str = "✓ ") -> None:
    """Print a success message."""
    print(f"{AnsiFormatter.success(prefix)}{format_success(message)}")


def error(message: str, /, prefix: str = "✗ ") -> None:
    """Print an error message."""
    print(f"{AnsiFormatter.error(prefix)}{format_error(message)}", file=sys.stderr)


def warning(message: str, /, prefix: str = "! ") -> None:
    """Print a warning message."""
    print(f"{AnsiFormatter.warning(prefix)}{format_warning(message)}")


def info(message: str, /, prefix: str = "") -> None:
    """Print an info message."""
    print(f"{AnsiFormatter.info(prefix)}{message}")


def debug(message: str, /, prefix: str = "") -> None:
    """Print a debug message (dimmed). Only shown in verbose mode.

    Debug messages are only displayed when --verbose flag is set.

    Args:
        message: The debug message to print.
        prefix: Optional prefix (default: empty).
    """
    if _VERBOSE:
        print(AnsiFormatter.format(f"{prefix}{message}", AnsiFormatter.Styles.DIM))


def step(message: str, /, step: t.Optional[int] = None) -> None:
    """Print a step message in a process."""
    if step is not None:
        prefix = AnsiFormatter.format(f"[{step}]", AnsiFormatter.Foreground.CYAN, AnsiFormatter.Styles.BOLD)
        print(f"\n{prefix} {message}")
    else:
        print(f"\n{AnsiFormatter.format('•', AnsiFormatter.Foreground.CYAN)} {message}")


def path(
    path: t.Union[str, pathlib.Path, os.PathLike[str]],
    /,
    label: t.Optional[str] = None,
    exists: t.Optional[bool] = None,
) -> None:
    """Print a formatted file path."""
    path = pathlib.Path(path)

    parts = []
    if label:
        parts.append(AnsiFormatter.format(f"{label}:", AnsiFormatter.Styles.BOLD))

    if exists is not None:
        indicator = AnsiFormatter.success("✓") if exists else AnsiFormatter.error("✗")
        parts.append(indicator)

    parts.append(AnsiFormatter.format(str(path), AnsiFormatter.Foreground.CYAN))
    print(" ".join(parts))


def command(cmd: str, /) -> None:
    """Print a command being executed."""
    print(AnsiFormatter.format(f"  $ {cmd}", AnsiFormatter.Foreground.GRAY, AnsiFormatter.Styles.DIM))


def header(text: str, /) -> None:
    """Print a section header."""
    print()
    print(AnsiFormatter.format(text, AnsiFormatter.Styles.BOLD))
    print(AnsiFormatter.format("─" * len(text), AnsiFormatter.Foreground.GRAY))


def separator(char: str = "─", length: int = 60) -> None:
    """Print a separator line."""
    print(AnsiFormatter.format(char * length, AnsiFormatter.Foreground.GRAY))


def key_value(
    data: t.Mapping[str, t.Any],
    /,
    indent: int = 0,
) -> None:
    """Print key-value pairs in a clean format."""
    if not data:
        return

    max_key_len = max(len(str(k)) for k in data)
    indent_str = "  " * indent

    for key, value in data.items():
        key_str = AnsiFormatter.format(str(key).ljust(max_key_len), AnsiFormatter.Styles.BOLD)
        value_str = str(value)
        print(f"{indent_str}{key_str}    {value_str}")


def list_items(
    items: t.Sequence[str],
    /,
    bullet: str = "•",
    indent: int = 0,
) -> None:
    """Print a bulleted list of items."""
    indent_str = "  " * indent
    for item in items:
        print(f"{indent_str}{AnsiFormatter.format(bullet, AnsiFormatter.Foreground.CYAN)} {item}")


@contextlib.contextmanager
def loading(
    text: str = "Loading",
    /,
    success_text: t.Optional[str] = None,
    error_text: t.Optional[str] = None,
) -> t.Generator[halo.Halo, None, None]:
    """Context manager for showing a loading spinner."""
    spinner.text = text
    spinner.start()

    try:
        yield spinner
        if success_text:
            spinner.succeed(success_text)
        else:
            spinner.succeed()
    except Exception as e:
        if error_text:
            spinner.fail(error_text)
        else:
            spinner.fail(f"{text} failed: {e}")
        raise
    finally:
        spinner.stop()


@contextlib.contextmanager
def section(title: str, /) -> t.Generator[None, None, None]:
    """Context manager for a named section."""
    print()
    print(AnsiFormatter.format(f"┌─ {title}", AnsiFormatter.Foreground.CYAN, AnsiFormatter.Styles.BOLD))

    try:
        yield
    finally:
        print(AnsiFormatter.format("└─" + "─" * (len(title) + 2), AnsiFormatter.Foreground.CYAN))


def banner(text: str, /, subtitle: t.Optional[str] = None, version: t.Optional[str] = None) -> None:
    """Print an application banner."""
    width = max(len(text), len(subtitle) if subtitle else 0) + 4

    print()
    print(AnsiFormatter.format("┌" + "─" * (width - 2) + "┐", AnsiFormatter.Foreground.CYAN, AnsiFormatter.Styles.BOLD))
    print(
        AnsiFormatter.format(f"│ {text.center(width - 4)} │", AnsiFormatter.Foreground.CYAN, AnsiFormatter.Styles.BOLD)
    )

    if subtitle:
        print(AnsiFormatter.format(f"│ {subtitle.center(width - 4)} │", AnsiFormatter.Foreground.CYAN))

    if version:
        version_text = f"v{version}"
        print(AnsiFormatter.format(f"│ {version_text.center(width - 4)} │", AnsiFormatter.Foreground.GRAY))

    print(AnsiFormatter.format("└" + "─" * (width - 2) + "┘", AnsiFormatter.Foreground.CYAN, AnsiFormatter.Styles.BOLD))
    print()


def confirm(prompt: str, /, default: bool = False) -> bool:
    """Ask for user confirmation with a yes/no prompt."""
    suffix = AnsiFormatter.format("[Y/n]" if default else "[y/N]", AnsiFormatter.Styles.DIM)
    response = input(f"{prompt} {suffix} ").strip().lower()

    if not response:
        return default

    if response in ("y", "yes"):
        return True
    if response in ("n", "no"):
        return False

    error("Please answer 'y' or 'n'")
    return confirm(prompt, default)


def prompt_input(message: str, /, default: str = "") -> str:
    """Prompt user for input."""
    if default:
        default_text = AnsiFormatter.format(f"[{default}]", AnsiFormatter.Styles.DIM)
        full_message = f"{message} {default_text}: "
    else:
        full_message = f"{message}: "

    response = input(full_message).strip()
    return response if response else default


def exception_detail(exc: Exception, /, show_traceback: bool = False) -> None:
    """Display detailed exception information."""
    print()
    print(AnsiFormatter.error("┌" + "─" * 68 + "┐"))
    print(AnsiFormatter.error(f"│ ERROR: {type(exc).__name__}".ljust(70) + "│"))

    print(AnsiFormatter.error("├" + "─" * 68 + "┤"))

    # Wrap error message
    msg = str(exc)
    for line in textwrap.wrap(msg, width=66):
        print(AnsiFormatter.error(f"│ {line}".ljust(70) + "│"))

    print(AnsiFormatter.error("└" + "─" * 68 + "┘"))

    if show_traceback:
        print()
        print(AnsiFormatter.format("Traceback:", AnsiFormatter.Styles.DIM))
        print(AnsiFormatter.format("─" * 70, AnsiFormatter.Foreground.GRAY))
        import traceback

        traceback.print_exception(type(exc), exc, exc.__traceback__)


def error_summary(
    title: str,
    /,
    details: t.Optional[t.Mapping[str, str]] = None,
    suggestions: t.Optional[t.Sequence[str]] = None,
) -> None:
    """Display an error summary with optional details and
    suggestions."""
    print()
    print(AnsiFormatter.error(f"✗ {title}"))
    print()

    if details:
        print(AnsiFormatter.format("Details:", AnsiFormatter.Styles.BOLD))
        key_value(details, indent=1)
        print()

    if suggestions:
        print(AnsiFormatter.format("Suggestions:", AnsiFormatter.Styles.BOLD))
        list_items(suggestions, bullet="→", indent=1)
        print()


def fatal_error(message: str, /, exit_code: int = 1) -> t.NoReturn:
    """Display a fatal error and exit."""
    print()
    print(AnsiFormatter.error("╔" + "═" * 68 + "╗"))
    print(AnsiFormatter.error("║" + " FATAL ERROR ".center(68) + "║"))
    print(AnsiFormatter.error("╠" + "═" * 68 + "╣"))

    for line in textwrap.wrap(message, width=66):
        print(AnsiFormatter.error("║ " + line.ljust(67) + "║"))

    print(AnsiFormatter.error("╚" + "═" * 68 + "╝"))
    print()
    sys.exit(exit_code)


def show_error(exc: Exception, /, verbose: bool = False) -> None:
    """Display error information."""
    error(f"{type(exc).__name__}: {exc}")
    if verbose:
        print()
        print(AnsiFormatter.format("Traceback:", AnsiFormatter.Styles.DIM))
        import traceback

        traceback.print_exception(type(exc), exc, exc.__traceback__)


def table_dict(
    data: t.Mapping[str, t.Any],
    /,
) -> None:
    """Print a simple table from a dictionary."""
    if not data:
        return

    max_key_len = max(len(str(k)) for k in data)

    for key, value in data.items():
        key_str = AnsiFormatter.format(str(key).ljust(max_key_len), AnsiFormatter.Styles.BOLD)
        print(f"  {key_str}  {value}")


# Utility functions for file operations
def ensure_dir(directory: t.Union[str, pathlib.Path], /) -> pathlib.Path:
    """Ensure a directory exists, create if it doesn't."""
    path = pathlib.Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_file_exists(filepath: pathlib.Path, /, force: bool = False) -> bool:
    """Check if file exists and handle accordingly.

    Returns:
        True if should proceed with overwrite, False otherwise
    """
    if not filepath.exists():
        return False

    if force:
        warning(f"Overwriting existing file: {filepath}")
        return True

    warning(f"File already exists: {filepath}")
    if confirm("Overwrite?", default=False):
        info("Overwriting file...")
        return True

    info("Skipping file generation")
    return False


def dir_exists(directory: t.Union[str, pathlib.Path], /) -> bool:
    """Check if a directory exists."""
    return pathlib.Path(directory).is_dir()


def file_exists(filepath: t.Union[str, pathlib.Path], /) -> bool:
    """Check if a file exists."""
    return pathlib.Path(filepath).is_file()


# Formatting helper functions
def format_path(path: t.Union[str, pathlib.Path], /) -> str:
    """Format a file path with colour."""
    return AnsiFormatter.format(str(path), AnsiFormatter.Foreground.CYAN, AnsiFormatter.Styles.BOLD)


def format_command(command: str, /) -> str:
    """Format a command with color."""
    return AnsiFormatter.format(command, AnsiFormatter.Foreground.BRIGHT_CYAN)


def format_key(key: str, /) -> str:
    """Format a key/identifier with color."""
    return AnsiFormatter.format(key, AnsiFormatter.Foreground.YELLOW)


def format_code(text: str, /) -> str:
    """Format inline code."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.MAGENTA)


def format_value(value: str, /) -> str:
    """Format a value with color."""
    return AnsiFormatter.format(value, AnsiFormatter.Foreground.GREEN)


def format_title(text: str, /) -> str:
    """Format text as title (bold)."""
    return AnsiFormatter.format(text, AnsiFormatter.Styles.BOLD, AnsiFormatter.Foreground.GREEN)


def format_dim(text: str, /) -> str:
    """Format text as dimmed."""
    return AnsiFormatter.format(text, AnsiFormatter.Styles.DIM)


def format_bold(text: str, /) -> str:
    """Format text as bold."""
    return AnsiFormatter.format(text, AnsiFormatter.Styles.BOLD)


def format_italic(text: str, /) -> str:
    """Format text as italic."""
    return AnsiFormatter.format(text, AnsiFormatter.Styles.ITALIC)


def format_underline(text: str, /) -> str:
    """Format text as underlined."""
    return AnsiFormatter.format(text, AnsiFormatter.Styles.UNDERLINE)


def format_info(text: str, /) -> str:
    """Format text as info (blue)."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.BLUE)


def format_success(text: str, /) -> str:
    """Format text as success (green)."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.GREEN)


def format_error(text: str, /) -> str:
    """Format text as error (red)."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.RED)


def format_warning(text: str, /) -> str:
    """Format text as warning (yellow)."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.YELLOW)


def format_debug(text: str, /) -> str:
    """Format text as debug (dimmed)."""
    return AnsiFormatter.format(text, AnsiFormatter.Styles.DIM)


def format_white(text: str, /) -> str:
    """Format text as white."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.WHITE)


def format_gray(text: str, /) -> str:
    """Format text as gray."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.GRAY)


def format_cyan(text: str, /) -> str:
    """Format text as cyan."""
    return AnsiFormatter.format(text, AnsiFormatter.Foreground.CYAN)


def init_ansi_formatter() -> None:
    """Initialize ANSI formatter based on environment."""
    if not AnsiFormatter.supports_color():
        AnsiFormatter.enable(False)


def setup_quiet_mode() -> None:
    """Redirect stdout to devnull for quiet mode.

    In quiet mode, all output except errors (stderr) is suppressed.
    This is useful for scripts and automation where only error output
    is needed.

    Warning:
        This redirects sys.stdout globally and cannot be undone.
        Should only be called once at CLI startup.
    """
    sys.stdout = open(os.devnull, "w")  # noqa: PTH123, SIM115


_VERBOSE = False


def set_verbose_mode(enabled: t.Optional[bool] = None) -> None:
    """Enable or disable verbose mode globally.

    When verbose mode is enabled:
        - debug() messages are shown
        - Tracebacks are printed on errors
        - Additional diagnostic info is displayed

    Args:
        enabled: True to enable, False to disable, None to toggle.

    Examples:
        ```python
        set_verbose_mode(True)  # Enable verbose output
        set_verbose_mode(False)  # Disable verbose output
        set_verbose_mode()  # Toggle current state
        ```
    """
    global _VERBOSE
    _VERBOSE = enabled if enabled is not None else not _VERBOSE
