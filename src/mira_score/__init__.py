# src/mira_score/__init__.py

from .mira import get_device, mira, mira_bootstrap
from .plotting import plot_mira_scores

try:
    from importlib.metadata import PackageNotFoundError, version as _version

    try:
        __version__ = _version("mira_score")
    except PackageNotFoundError:  # running from a source tree, not installed
        __version__ = "0.0.0-dev"
except ImportError:  # pragma: no cover - Python < 3.8
    __version__ = "0.0.0-dev"

__all__ = (
    "get_device",
    "mira",
    "mira_bootstrap",
    "plot_mira_scores",
    "__version__",
)
