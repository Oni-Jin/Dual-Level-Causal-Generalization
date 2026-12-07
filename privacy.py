"""Keep machine-specific parent directories out of exported metadata."""

from pathlib import Path, PureWindowsPath


def public_path(value, root=None):
    """Keep paths under root relative; retain only external file basenames.

    This is an export label, not a replacement for a path used to open a file.
    Public URLs and relative paths are retained unchanged.
    """
    value = str(value)
    if PureWindowsPath(value).is_absolute() and not value.startswith("/"):
        return PureWindowsPath(value).name
    path = Path(value).expanduser()
    if not path.is_absolute():
        return value
    root = Path(root or Path.cwd()).resolve()
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.name or "."


def public_argument(value, root=None):
    value = str(value)
    if value.startswith("-") and "=" in value:
        option, argument = value.split("=", 1)
        return option + "=" + public_path(argument, root)
    return public_path(value, root)


def public_metadata(value, root=None):
    """Return a sanitized copy without changing tensors or numeric values."""
    if isinstance(value, dict):
        return {key: public_metadata(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [public_metadata(item, root) for item in value]
    if isinstance(value, tuple):
        return tuple(public_metadata(item, root) for item in value)
    if isinstance(value, (str, Path)):
        return public_argument(value, root)
    return value
