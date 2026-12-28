"""Shared constants, numerical helpers and provenance for TimeDiff PPO runs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

N_ENVS, N_STEPS = 16, 504
BATCH = N_ENVS * N_STEPS


def now():
    return datetime.now(timezone.utc).isoformat()


def serial(x):
    if isinstance(x, dict):
        return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [serial(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serial(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(payload):
    return hashlib.sha256(json.dumps(serial(payload), sort_keys=True).encode()).hexdigest()


def parameter_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.policy.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def se(values):
    values = np.asarray(values)
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.


def shared_sources():
    """Include implementation files moved out of the original experiment modules."""
    return {
        name: sha(Path(__file__).with_name(name))
        for name in ("timediff_common.py", "timediff_ppo.py", "timediff_calibration.py")
    }


def save_plan(out, plan, source, hash_key="code_sha256"):
    """Keep the original plan on resume and snapshot the shared training code."""
    path = out / "plan.json"
    if path.exists():
        prior = json.loads(path.read_text())
        if any(prior.get(key) != plan[key] for key in (hash_key, "shared_sources")):
            raise RuntimeError(f"Experiment code changed since {path} was written")
    else:
        write_json(path, plan)
    (out / "source_snapshot.py").write_bytes(Path(source).read_bytes())
    snapshot = out / "source_snapshot" / "finrl" / "experiments"
    snapshot.mkdir(parents=True, exist_ok=True)
    for filename in plan["shared_sources"]:
        (snapshot / filename).write_bytes(Path(__file__).with_name(filename).read_bytes())
