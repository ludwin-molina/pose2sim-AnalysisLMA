"""Shared paths and rules for the squats1 pilot.

The weighting rule is fixed here, before any comparison with the marker reference.
"""

from __future__ import annotations

import json
import locale
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STUDY = REPO / "Study1"
DATASET = Path(r"D:\Data\LabValidation_withVideos")
DEMO_CONFIG = REPO / "Pose2Sim" / "Demo_SinglePerson" / "Config.toml"
IK_TEMPLATE = REPO / "Pose2Sim" / "OpenSim_Setup" / "IK_Setup_Pose2Sim_Halpe26.xml"
GENERIC_MODEL_NAME = "LaiArnoldModified2017_poly_withArms_weldHand_generic.osim"

CAMERAS = ["Cam0", "Cam1", "Cam2", "Cam3", "Cam4"]
VIDEO_TRIALS = ["static1", "squats1"]
# subject2 is the completed pilot. subject6 published no videos.
COMPLETED_SUBJECT = "subject2"
EXCLUDED_SUBJECTS = {
    "subject6": "This participant chose not to share their videos publicly.",
}
NEW_SUBJECTS = [
    "subject3",
    "subject4",
    "subject5",
    "subject7",
    "subject8",
    "subject9",
    "subject10",
    "subject11",
]
GROUP_SUBJECTS = [COMPLETED_SUBJECT, *NEW_SUBJECTS]


class ActivePath:
    """Path that other modules can import once and that use_subject() retargets."""

    def __init__(self, path: Path):
        self._path = Path(path)

    def set(self, path: Path) -> None:
        self._path = Path(path)

    def get(self) -> Path:
        return self._path

    def __fspath__(self) -> str:
        return os.fspath(self._path)

    def __truediv__(self, other):
        return self._path / other

    def __str__(self) -> str:
        return str(self._path)

    def __repr__(self) -> str:
        return f"ActivePath({self._path!r})"

    def __getattr__(self, name):
        return getattr(self._path, name)


SESSION = ActivePath(STUDY / "pose2sim_session")
RESULTS = ActivePath(STUDY / "results" / "squats1")
LAI_MODEL = ActivePath(STUDY / "model" / GENERIC_MODEL_NAME)
MOCAP_STATIC = ActivePath(STUDY / "mocap" / "static1.trc")
MOCAP_SQUAT = ActivePath(STUDY / "mocap" / "squats1.trc")
SUBJECT = COMPLETED_SUBJECT


def use_subject(subject: str) -> str:
    """Point SESSION, RESULTS, the Lai model, and the TRCs at one participant."""
    global SUBJECT
    if subject in EXCLUDED_SUBJECTS:
        raise RuntimeError(f"{subject} is excluded: {EXCLUDED_SUBJECTS[subject]}")
    SUBJECT = subject
    if subject == COMPLETED_SUBJECT:
        SESSION.set(STUDY / "pose2sim_session")
        RESULTS.set(STUDY / "results" / "squats1")
        LAI_MODEL.set(STUDY / "model" / GENERIC_MODEL_NAME)
        MOCAP_STATIC.set(STUDY / "mocap" / "static1.trc")
        MOCAP_SQUAT.set(STUDY / "mocap" / "squats1.trc")
        return subject

    dataset_subject = DATASET / subject
    SESSION.set(STUDY / "subjects" / subject / "session")
    RESULTS.set(STUDY / "results" / subject)
    LAI_MODEL.set(dataset_subject / "OpenSimData" / "Mocap" / "Model" / GENERIC_MODEL_NAME)
    MOCAP_STATIC.set(dataset_subject / "MarkerData" / "Mocap" / "static1.trc")
    MOCAP_SQUAT.set(dataset_subject / "MarkerData" / "Mocap" / "squats1.trc")
    return subject


def dataset_video(subject: str, camera: str, trial: str) -> Path:
    return (
        DATASET
        / subject
        / "VideoData"
        / "Session0"
        / camera
        / trial
        / f"{trial}_syncdWithMocap.avi"
    )


def dataset_calibration(subject: str, camera: str) -> Path:
    return DATASET / subject / "VideoData" / "Session0" / camera / "cameraIntrinsicsExtrinsics.pickle"

# Pre-specified before looking at reference errors.
EPSILON = 0.25
CONFIDENCE_THRESHOLD = 0.3
N_CAMERAS = 5
DEGRADED_CAMERAS = ["cam0", "cam2"]
DEGRADED_KEYPOINTS = ["LKnee", "RKnee", "LAnkle", "RAnkle"]
JOINTS = ["hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l"]
EXCLUDED_REFERENCE_MARKERS = ["R_HJC", "L_HJC", "R_HJC_reg", "L_HJC_reg"]
STRATEGIES = ["equal", "fixed", "quality"]
_DLL_DIRECTORIES = []


def enable_cuda_dlls() -> None:
    """Put pip-installed CUDA 13 libraries on the loader path before ONNX Runtime imports."""
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return
    bin_dirs = sorted({path.parent for path in nvidia_root.rglob("*.dll")})
    if not bin_dirs:
        return
    bin_text = [str(path) for path in bin_dirs]
    os.environ["PATH"] = os.pathsep.join(bin_text + [os.environ.get("PATH", "")])
    if hasattr(os, "add_dll_directory"):
        for path in bin_text:
            _DLL_DIRECTORIES.append(os.add_dll_directory(path))


enable_cuda_dlls()


def halpe_name_to_id() -> dict[str, int]:
    from anytree import RenderTree
    from Pose2Sim.skeletons import HALPE_26

    return {node.name: node.id for _, _, node in RenderTree(HALPE_26) if node.id is not None}


def trial_config(trial: str) -> Path:
    return SESSION / trial / "Config.toml"


def filtered_trc(trial_dir: Path) -> Path:
    pose3d = trial_dir / "pose-3d"
    candidates = [
        path for path in pose3d.glob("*.trc")
        if "filt" in path.name and "_LSTM" not in path.name and "_scaling" not in path.name
    ]
    if not candidates:
        candidates = [path for path in pose3d.glob("*.trc") if "_LSTM" not in path.name]
    if len(candidates) != 1:
        names = ", ".join(path.name for path in candidates) or "(none)"
        raise FileNotFoundError(f"Expected one filtered TRC in {pose3d}, found: {names}")
    return candidates[0]


def scaled_pose2sim_model() -> Path:
    kinematics = SESSION / "static1" / "kinematics"
    models = [path for path in kinematics.glob("*.osim")]
    if len(models) != 1:
        names = ", ".join(path.name for path in models) or "(none)"
        raise FileNotFoundError(f"Expected one scaled model in {kinematics}, found: {names}")
    return models[0]


def json_dirs(pose_dir: Path) -> list[Path]:
    dirs = [path for path in pose_dir.iterdir() if path.is_dir() and "json" in path.name.lower()]

    def last_number(path: Path) -> int:
        numbers = [int(part) for part in __import__("re").findall(r"\d+", path.name)]
        return numbers[-1] if numbers else 10**9

    return sorted(dirs, key=last_number)


def frame_index(path: Path) -> int:
    import re
    numbers = re.findall(r"\d+", path.name)
    if not numbers:
        raise ValueError(f"No frame index in {path.name}")
    return int(numbers[-1])


def confidence_cube(associated_dir: Path, name_to_id: dict[str, int]) -> tuple[list[str], np.ndarray]:
    """Return marker names and confidences shaped (n_markers, n_cameras, n_frames).

    Missing files or an empty detection count as confidence 0.
    """
    cameras = json_dirs(associated_dir)
    if len(cameras) != N_CAMERAS:
        raise RuntimeError(f"Expected {N_CAMERAS} camera folders in {associated_dir}, found {len(cameras)}")

    frame_ids = sorted({frame_index(path) for path in cameras[0].glob("*.json")})
    if not frame_ids:
        raise RuntimeError(f"No JSON frames in {cameras[0]}")

    marker_names = list(name_to_id)
    cube = np.zeros((len(marker_names), len(cameras), len(frame_ids)), dtype=float)
    frame_lookup = {frame_id: index for index, frame_id in enumerate(frame_ids)}

    for camera_index, camera_dir in enumerate(cameras):
        files_by_frame = {frame_index(path): path for path in camera_dir.glob("*.json")}
        for frame_id, frame_pos in frame_lookup.items():
            path = files_by_frame.get(frame_id)
            if path is None:
                continue
            people = json.loads(path.read_text(encoding="utf-8")).get("people") or []
            if not people:
                continue
            coords = people[0].get("pose_keypoints_2d") or []
            for marker_index, marker_name in enumerate(marker_names):
                keypoint_id = name_to_id[marker_name]
                score_index = keypoint_id * 3 + 2
                if score_index < len(coords):
                    cube[marker_index, camera_index, frame_pos] = float(coords[score_index])
    return marker_names, cube


def quality_scores(associated_dir: Path) -> dict[str, float]:
    """Trial-level q_m: fraction of camera-frames with confidence >= threshold."""
    name_to_id = halpe_name_to_id()
    marker_names, cube = confidence_cube(associated_dir, name_to_id)
    valid = cube >= CONFIDENCE_THRESHOLD
    scores = valid.mean(axis=(1, 2))
    return {name: float(score) for name, score in zip(marker_names, scores)}


def quality_weight(conventional_weight: float, quality: float) -> float:
    return conventional_weight * (EPSILON + (1.0 - EPSILON) * quality)


def trc_time_range(trc_path: Path) -> tuple[float, float]:
    from Pose2Sim.common import read_trc

    _, _, time_col, _, _ = read_trc(str(trc_path))
    return float(time_col.iloc[0]), float(time_col.iloc[-1])


def trc_marker_names(trc_path: Path) -> list[str]:
    from Pose2Sim.common import read_trc

    _, _, _, markers, _ = read_trc(str(trc_path))
    return list(markers)


def read_mot(path: Path):
    import pandas as pd

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    in_degrees = True
    header_row = None
    for index, line in enumerate(lines):
        lowered = line.lower()
        if "indegrees" in lowered:
            in_degrees = "yes" in lowered
        if line.strip() == "endheader":
            header_row = index + 1
            break
    if header_row is None:
        raise ValueError(f"No endheader in {path}")
    columns = lines[header_row].split()
    data = np.loadtxt(lines[header_row + 1 :])
    if data.ndim == 1:
        data = data.reshape(1, -1)
    frame = pd.DataFrame(data, columns=columns)
    if not in_degrees:
        for column in frame.columns:
            if column != "time":
                frame[column] = np.degrees(frame[column])
    return frame


def coordinate_range(osim_path: Path, coordinate: str) -> tuple[float, float]:
    import xml.etree.ElementTree as etree

    root = etree.parse(osim_path).getroot()
    for node in root.iter("Coordinate"):
        if node.get("name") == coordinate:
            low, high = node.findtext("range").split()
            return float(low), float(high)
    raise KeyError(f"{coordinate} not found in {osim_path}")


def flexion_is_positive(low: float, high: float) -> bool:
    """True when the positive side of the range is the flexion direction."""
    return high > abs(low)


def configure_opensim(log_path: Path):
    locale.setlocale(locale.LC_NUMERIC, "C")
    import opensim

    log_path.parent.mkdir(parents=True, exist_ok=True)
    opensim.Logger.setLevelString("Info")
    try:
        opensim.Logger.removeFileSink()
    except Exception:
        pass
    opensim.Logger.addFileSink(str(log_path))
    return opensim
