"""Build the Pose2Sim session for static1 (scaling) and squats1 (analysis)."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import rtoml

from pilot_common import (
    CAMERAS,
    DEMO_CONFIG,
    RESULTS,
    SESSION,
    SUBJECT,
    VIDEO_TRIALS,
    dataset_calibration,
    dataset_video,
)


def avi_info(path: Path) -> tuple[int, int, int, float]:
    data = path.read_bytes()[:4096]
    index = data.find(b"avih")
    if index < 0:
        raise ValueError(f"No AVI header in {path}")
    microseconds, _, _, _, frames, _, _, _, width, height = struct.unpack_from("<10I", data, index + 8)
    fps = 1e6 / microseconds if microseconds else 0.0
    return width, height, frames, fps


def write_configs() -> None:
    config = rtoml.load(DEMO_CONFIG)
    config["project"]["frame_rate"] = 60
    config["project"]["frame_range"] = "all"
    config["project"]["multi_person"] = False
    config["project"]["exclude_from_batch"] = ["squats1_degraded"]
    config["pose"]["pose_model"] = "Body_with_feet"
    config["pose"]["mode"] = "balanced"
    config["pose"]["device"] = "CUDA"
    config["pose"]["backend"] = "onnxruntime"
    config["pose"]["parallel_workers_pose"] = 5
    config["pose"]["display_detection"] = False
    config["pose"]["save_video"] = "none"
    config["pose"]["blur_faces"] = False
    config["pose"]["overwrite_pose"] = False
    config["synchronization"]["synchronization_gui"] = False
    config["synchronization"]["display_sync_plots"] = False
    config["synchronization"]["save_sync_plots"] = False
    config["calibration"]["calibration_type"] = "convert"
    config["calibration"]["convert"]["convert_from"] = "opencap"
    config["triangulation"]["make_c3d"] = False
    config["filtering"]["display_figures"] = False
    config["filtering"]["save_filt_plots"] = False
    config["filtering"]["make_c3d"] = False
    config["filtering"]["filter"] = True
    config["filtering"]["type"] = "butterworth"
    config["filtering"]["butterworth"]["cut_off_frequency"] = 6
    config["filtering"]["butterworth"]["order"] = 4
    config["kinematics"]["use_augmentation"] = False
    config["kinematics"]["use_simple_model"] = True
    config["kinematics"]["filter_ik"] = False
    config["kinematics"]["make_bvh"] = False
    config["kinematics"]["remove_individual_scaling_setup"] = False
    config["kinematics"]["remove_individual_ik_setup"] = False
    config["kinematics"]["large_hip_knee_angles"] = 45
    config["logging"]["use_custom_logging"] = False

    SESSION.mkdir(parents=True, exist_ok=True)
    rtoml.dump(config, SESSION / "Config.toml", pretty=True)

    trial_config = {"project": {"frame_range": "all"}}
    for trial in [*VIDEO_TRIALS, "squats1_degraded"]:
        trial_dir = SESSION / trial
        trial_dir.mkdir(parents=True, exist_ok=True)
        rtoml.dump(trial_config, trial_dir / "Config.toml", pretty=True)


def stage_inputs() -> None:
    """Copy the synchronized videos and calibration for the active subject.

    subject2 already has its own copies. Other subjects are read from the
    laboratory dataset and stored as real files inside the session.
    """
    if SUBJECT == "subject2":
        return
    for trial in VIDEO_TRIALS:
        destination_dir = SESSION / trial / "videos"
        destination_dir.mkdir(parents=True, exist_ok=True)
        for index, camera in enumerate(CAMERAS):
            source = dataset_video(SUBJECT, camera, trial)
            destination = destination_dir / f"cam{index}.avi"
            if not source.is_file():
                raise FileNotFoundError(source)
            if destination.is_file() and destination.stat().st_size == source.stat().st_size:
                continue
            shutil.copy2(source, destination)
    calibration_dir = SESSION / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    for camera in CAMERAS:
        source = dataset_calibration(SUBJECT, camera)
        destination = calibration_dir / f"{camera}_cameraIntrinsicsExtrinsics.pickle"
        if not source.is_file():
            raise FileNotFoundError(source)
        if destination.is_file() and destination.stat().st_size == source.stat().st_size:
            continue
        shutil.copy2(source, destination)


def prepare() -> dict[str, int]:
    stage_inputs()
    write_configs()
    calibration = SESSION / "calibration"
    missing = [
        calibration / f"{camera}_cameraIntrinsicsExtrinsics.pickle"
        for camera in CAMERAS
        if not (calibration / f"{camera}_cameraIntrinsicsExtrinsics.pickle").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Calibration pickles are missing: {missing}")

    frame_counts_by_trial = {}
    for trial in VIDEO_TRIALS:
        video_dir = SESSION / trial / "videos"
        if video_dir.is_junction():
            raise RuntimeError(f"{video_dir} is a shortcut. Copy the trial videos into that folder.")
        frame_counts = []
        for index in range(len(CAMERAS)):
            source = video_dir / f"cam{index}.avi"
            if not source.is_file():
                raise FileNotFoundError(source)
            width, height, frames, fps = avi_info(source)
            if (width, height) != (720, 1280):
                raise RuntimeError(f"{source} is {width}x{height}, expected 720x1280")
            if abs(fps - 60) > 0.1:
                raise RuntimeError(f"{source} is {fps:.3f} fps, expected 60")
            frame_counts.append(frames)
        if len(set(frame_counts)) != 1:
            raise RuntimeError(f"{trial} cameras do not share a frame count: {frame_counts}")
        frame_counts_by_trial[trial] = frame_counts[0]
        print(f"{trial}: {frame_counts[0]} frames, 720x1280, 60 fps, 5 cameras")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "video_frames.json").write_text(
        json.dumps(frame_counts_by_trial, indent=2),
        encoding="utf-8",
    )
    return frame_counts_by_trial


if __name__ == "__main__":
    prepare()
