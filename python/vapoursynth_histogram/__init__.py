"""VapourSynth Histogram scopes, packaged for pip installation.

The platform binary ships inside ``vapoursynth_histogram/bin``. Either copy
it into VapourSynth's plugins directory yourself, or call :func:`install`,
which locates the plugins directory of an installed ``vapoursynth`` package.
"""

import shutil
from pathlib import Path

__version__ = "2.5"

_BINARY_NAMES = {
    "win32": "histogram.dll",
    "darwin": "libhistogram.dylib",
}


def binary_name():
    """Filename of the plugin binary bundled for this platform."""
    return _BINARY_NAMES.get(_sys_platform(), "libhistogram.so")


def plugin_path():
    """Path of the bundled plugin binary."""
    return Path(__file__).resolve().parent / "bin" / binary_name()


def vapoursynth_plugins_dir():
    """Plugins directory of the installed ``vapoursynth`` package, if any."""
    try:
        import vapoursynth
    except ImportError:
        return None
    return Path(vapoursynth.__file__).resolve().parent / "plugins"


def install(dest=None):
    """Copy the bundled plugin into a VapourSynth plugins directory.

    ``dest`` defaults to the plugins directory of the installed
    ``vapoursynth`` package and raises if that package is missing.
    """
    target = Path(dest) if dest is not None else vapoursynth_plugins_dir()
    if target is None:
        raise RuntimeError(
            "vapoursynth is not installed; pass dest=<plugins directory>")
    src = plugin_path()
    if not src.is_file():
        raise RuntimeError(f"bundled plugin not found at {src}")
    target.mkdir(parents=True, exist_ok=True)
    dst = target / src.name
    shutil.copy2(src, dst)
    return dst


def _sys_platform():
    import sys
    return sys.platform