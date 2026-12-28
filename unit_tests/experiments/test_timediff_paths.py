"""Check output layout without starting any PPO training."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_overrides_from_another_directory(tmp_path):
    env = dict(
        os.environ,
        TIMEDIFF_ROOT=str(tmp_path / "sources"),
        TIMEDIFF_FINRL_ROOT=str(tmp_path / "shared data"),
        PYTHONPATH=str(ROOT),
    )
    check = """
from pathlib import Path
from finrl.experiments import timediff_paths as paths
assert paths.TIMEDIFF_ROOT == Path.cwd() / 'sources'
assert paths.EXPERIMENT_ROOT == Path.cwd() / 'shared data'
"""
    subprocess.run([sys.executable, "-c", check], env=env, cwd=tmp_path, check=True)


@pytest.mark.parametrize("launcher,study,inputs", [
    ("timediff_e0_1m_20261123/run.sh", "e0_1m", "e1_analysts"),
    ("timediff_e1_analysts_20261122/run_all.sh", "e1_analysts", "e1_analysts"),
    ("timediff_e2_wrong_direction_20261123/run_all.sh", "e2_wrong_direction", "e2_wrong_direction"),
])
def test_launchers_use_shared_root(tmp_path, launcher, study, inputs):
    shared = tmp_path / "shared data"
    for log, marker in [("e1_analysts/run_all.log", "ALL DONE"),
                        ("e2_wrong_direction/generate.log", "GEN DONE")]:
        path = shared / log
        path.parent.mkdir(parents=True)
        path.write_text(marker)
    # Resolve paths with the real interpreter, capture all training invocations.
    stub = tmp_path / "python stub"
    stub.write_text('''#!/usr/bin/env bash
if [[ "$2" == finrl.experiments.timediff_paths ]]; then
    exec "$TEST_PYTHON" "$@"
fi
printf '%s\\n' "$@" >> "$TEST_ARGS"
''')
    stub.chmod(0o700)
    args = tmp_path / "args"
    env = {key: value for key, value in os.environ.items()
           if key not in {"OUT", "GEN", "E1_OUT", "E1_LOG", "GEN_LOG"}}
    env.update(TIMEDIFF_FINRL_ROOT=str(shared), PY=str(stub),
               TEST_PYTHON=sys.executable, TEST_ARGS=str(args))
    subprocess.run(["bash", ROOT / "experiments" / launcher], cwd=tmp_path,
                   env=env, check=True, timeout=15)
    values = args.read_text().splitlines()
    assert values[values.index("--out") + 1] == str(shared / study / "ppo")
    assert values[values.index("--generation-root") + 1] == str(shared / inputs / "generation")
    if study == "e2_wrong_direction":
        assert values[values.index("--e1-out") + 1] == str(shared / "e1_analysts/ppo")
