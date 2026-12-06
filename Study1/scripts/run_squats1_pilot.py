"""Run the one-participant squats1 pilot from pose estimation through the metrics."""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pilot_common import STUDY  # noqa: E402


def require_venv() -> None:
    prefix = Path(sys.prefix).resolve()
    venv = (STUDY / ".venv").resolve()
    if prefix != venv:
        raise SystemExit(
            "This pilot needs the Study1 environment.\n"
            f"Run: {venv / 'Scripts' / 'python.exe'} {Path(__file__).resolve()}"
        )


def main() -> None:
    require_venv()
    from prepare_session import prepare
    from check_cuda import verify_cuda
    from run_markerless import reconstruct
    from degrade_and_reconstruct import degrade
    from run_weighted_ik import run_weighted
    from run_reference_ik import run_reference
    from compute_metrics import compute

    print("Preparing videos, calibration and Config.toml")
    prepare()
    print("Checking CUDA RTMPose")
    verify_cuda()
    print("Reconstructing static1 and squats1")
    reconstruct()
    print("Degrading knee and ankle tracking")
    degrade()
    print("Running the six markerless inverse-kinematics solutions")
    run_weighted()
    print("Running the marker-based reference")
    run_reference()
    print("Computing accuracy and robustness")
    compute()
    print(f"Results written to {STUDY / 'results' / 'squats1'}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
