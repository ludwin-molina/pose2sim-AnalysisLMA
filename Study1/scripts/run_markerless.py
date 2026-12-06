"""Pose, zero-offset sync, triangulation and static-trial scaling."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import rtoml

from pilot_common import RESULTS, SESSION, VIDEO_TRIALS, trial_config


def set_pose_workers(workers: int, overwrite: bool) -> None:
    path = SESSION / "Config.toml"
    config = rtoml.load(path)
    config["pose"]["parallel_workers_pose"] = workers
    config["pose"]["overwrite_pose"] = overwrite
    rtoml.dump(config, path, pretty=True)


def zero_offset_sync(trial_dir: Path) -> None:
    """Copy pose JSON across cameras without shifting frames.

    The AVI files are already the mocap-synchronized cuts, so correlation sync
    is not allowed to move them.
    """
    source = trial_dir / "pose"
    destination = trial_dir / "pose-sync"
    if not source.is_dir():
        raise FileNotFoundError(source)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    cameras = sorted(path.name for path in destination.iterdir() if path.is_dir())
    report = {
        "offsets_frames": [0] * len(cameras),
        "cameras": cameras,
        "reason": "Input videos are the syncdWithMocap cuts. Offsets are forced to zero.",
    }
    (trial_dir / "sync_offsets.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Zero-offset sync: {trial_dir.name} ({len(cameras)} cameras)")


def estimate_pose(trial: str) -> float:
    from Pose2Sim import Pose2Sim

    trial_dir = SESSION / trial
    started = time.perf_counter()
    last_error = None
    pose_existed = (trial_dir / "pose").is_dir()
    for workers in (5, 2):
        overwrite = workers == 2
        if overwrite and (trial_dir / "pose").exists():
            shutil.rmtree(trial_dir / "pose")
        set_pose_workers(workers, overwrite=overwrite)
        try:
            print(f"Pose estimation {trial} with {workers} CUDA workers")
            Pose2Sim.poseEstimation(str(trial_config(trial)))
            elapsed = time.perf_counter() - started
            if pose_existed and not overwrite and elapsed < 1.0:
                previous = _previous_pose_seconds(trial)
                if previous is not None:
                    print(f"Pose for {trial} was already done; keeping the measured {previous:.1f}s")
                    return previous
            print(f"Pose estimation {trial} finished in {elapsed:.1f}s with {workers} workers")
            return elapsed
        except Exception as error:
            last_error = error
            print(f"Pose estimation {trial} failed with {workers} workers: {error}")
            if workers == 2:
                break
    raise RuntimeError(f"Pose estimation failed for {trial}") from last_error


def _previous_pose_seconds(trial: str) -> float | None:
    path = RESULTS / "pose_timing.json"
    if not path.is_file():
        return None
    stored = json.loads(path.read_text(encoding="utf-8")).get(trial)
    if isinstance(stored, (int, float)) and stored >= 1.0:
        return float(stored)
    return None


def reconstruct_trial(trial: str) -> None:
    from Pose2Sim import Pose2Sim

    config = str(trial_config(trial))
    zero_offset_sync(SESSION / trial)
    print(f"Person association, triangulation and filtering: {trial}")
    Pose2Sim.personAssociation(config)
    Pose2Sim.triangulation(config)
    Pose2Sim.filtering(config)


def calibrate() -> None:
    from Pose2Sim import Pose2Sim

    previous = Path.cwd()
    os.chdir(SESSION)
    try:
        Pose2Sim.calibration()
    finally:
        os.chdir(previous)
    toml_files = list((SESSION / "calibration").glob("*.toml"))
    if not toml_files:
        raise RuntimeError("OpenCap calibration conversion did not write a .toml file")
    print(f"Calibration written: {toml_files[0].name}")


def scale_static() -> None:
    from Pose2Sim import Pose2Sim

    print("Scaling the Pose2Sim model on static1")
    Pose2Sim.kinematics(str(trial_config("static1")))


def reconstruct() -> dict[str, float]:
    calibrate()
    timing = {}
    for trial in VIDEO_TRIALS:
        timing[trial] = estimate_pose(trial)
        reconstruct_trial(trial)
    scale_static()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "pose_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    return timing


if __name__ == "__main__":
    reconstruct()
