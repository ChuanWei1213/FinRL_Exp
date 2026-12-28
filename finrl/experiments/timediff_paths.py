"""Shared locations for TimeDiff inputs and FinRL experiment outputs."""
import os
from pathlib import Path


def _path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable) or default).expanduser().resolve()


# Keep generated banks and checkpoints on the data disk when it is available.
_home = Path.home()
_disk = Path("/mnt/sda") / _home.name
_default = (_disk if _disk.is_dir() else _home) / "timediff_finrl"
EXPERIMENT_ROOT = _path("TIMEDIFF_FINRL_ROOT", _default)
TIMEDIFF_ROOT = _path("TIMEDIFF_ROOT", Path(__file__).resolve().parents[3] / "TimeDiff")

if __name__ == "__main__":
    print(EXPERIMENT_ROOT)
