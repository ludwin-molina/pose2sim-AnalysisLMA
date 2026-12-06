"""Run the squats1 analysis for every subject that was not in the first pilot.

subject2 is already complete and is not reconstructed again. subject6 has no videos.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pilot_common import NEW_SUBJECTS, RESULTS, STRATEGIES, STUDY, use_subject  # noqa: E402


def require_venv() -> None:
    prefix = Path(sys.prefix).resolve()
    venv = (STUDY / ".venv").resolve()
    if prefix != venv:
        raise SystemExit(
            "This analysis needs the Study1 environment.\n"
            f"Run: {venv / 'Scripts' / 'python.exe'} {Path(__file__).resolve()}"
        )


def subject_is_complete() -> bool:
    needed = [
        RESULTS / "metrics.csv",
        RESULTS / "reference" / "squats1_reference.mot",
        RESULTS / "summary.json",
    ]
    for condition in ("original", "degraded"):
        for strategy in STRATEGIES:
            needed.append(RESULTS / "mot" / f"{condition}_{strategy}.mot")
    return all(path.is_file() for path in needed)


def run_subject(subject: str, check_cuda: bool) -> bool:
    """Run one subject. Return whether CUDA has been checked."""
    use_subject(subject)
    print(f"===== {subject} =====", flush=True)
    if subject_is_complete():
        print(f"{subject} already has metrics; leaving it unchanged", flush=True)
        return check_cuda

    from prepare_session import prepare
    from run_markerless import reconstruct
    from degrade_and_reconstruct import degrade
    from run_weighted_ik import run_weighted
    from run_reference_ik import run_reference
    from compute_metrics import compute

    print(f"{subject}: copying synchronized videos and writing the session", flush=True)
    prepare()
    if check_cuda:
        from check_cuda import verify_cuda
        print(f"{subject}: checking CUDA RTMPose", flush=True)
        verify_cuda()
    print(f"{subject}: pose, triangulation, filter, and static scaling", flush=True)
    reconstruct()
    print(f"{subject}: degrading knee and ankle tracking", flush=True)
    degrade()
    print(f"{subject}: six markerless inverse-kinematics solutions", flush=True)
    run_weighted()
    print(f"{subject}: marker-based reference", flush=True)
    run_reference()
    print(f"{subject}: metrics", flush=True)
    compute()
    print(f"{subject} written to {RESULTS}", flush=True)
    return True


def main() -> None:
    require_venv()
    requested = sys.argv[1:] or list(NEW_SUBJECTS)
    cuda_checked = False
    for subject in requested:
        cuda_checked = run_subject(subject, check_cuda=not cuda_checked)
    from write_group_report import write_group
    write_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
