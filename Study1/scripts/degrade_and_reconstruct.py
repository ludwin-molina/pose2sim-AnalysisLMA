"""Hide knee and ankle detections on two cameras and reconstruct again."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pilot_common import (
    DEGRADED_CAMERAS,
    DEGRADED_KEYPOINTS,
    RESULTS,
    SESSION,
    halpe_name_to_id,
    quality_scores,
    trial_config,
)


def zero_keypoint_confidence(path: Path, keypoint_ids: list[int]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for person in payload.get("people") or []:
        coords = person.get("pose_keypoints_2d") or []
        for keypoint_id in keypoint_ids:
            score_index = keypoint_id * 3 + 2
            if score_index < len(coords):
                coords[score_index] = 0.0
        person["pose_keypoints_2d"] = coords
    path.write_text(json.dumps(payload), encoding="utf-8")


def copy_associated(source: Path, destination_root: Path, folder_name: str) -> Path:
    target = destination_root / folder_name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return target


def degrade() -> dict[str, float]:
    from Pose2Sim import Pose2Sim

    source_trial = SESSION / "squats1"
    degraded_trial = SESSION / "squats1_degraded"
    associated = source_trial / "pose-associated"
    if not associated.is_dir():
        raise FileNotFoundError(f"Associated pose JSON is missing: {associated}")

    degraded_trial.mkdir(parents=True, exist_ok=True)
    name_to_id = halpe_name_to_id()
    keypoint_ids = [name_to_id[name] for name in DEGRADED_KEYPOINTS]

    for folder_name in ("pose", "pose-associated"):
        copied = copy_associated(associated, degraded_trial, folder_name)
        for camera_dir in copied.iterdir():
            if not camera_dir.is_dir():
                continue
            camera_name = camera_dir.name.split("_")[0].lower()
            if camera_name not in DEGRADED_CAMERAS:
                continue
            for json_path in camera_dir.glob("*.json"):
                zero_keypoint_confidence(json_path, keypoint_ids)

    note = {
        "cameras": DEGRADED_CAMERAS,
        "keypoints": DEGRADED_KEYPOINTS,
        "keypoint_ids": keypoint_ids,
        "rule": "Confidence set to 0 for every frame. Coordinates are left unchanged.",
    }
    (degraded_trial / "degradation.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print("Degraded knee and ankle confidence on cam0 and cam2. Triangulating.")

    config = str(trial_config("squats1_degraded"))
    Pose2Sim.triangulation(config)
    Pose2Sim.filtering(config)

    scores = {
        "original": quality_scores(associated),
        "degraded": quality_scores(degraded_trial / "pose-associated"),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "quality_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    changed = [
        name for name in DEGRADED_KEYPOINTS
        if scores["degraded"][name] < scores["original"][name]
    ]
    print(f"Quality scores dropped for: {', '.join(changed) or '(none)'}")
    if len(changed) != len(DEGRADED_KEYPOINTS):
        untouched = [name for name in DEGRADED_KEYPOINTS if name not in changed]
        raise RuntimeError(f"Degradation did not lower q_m for {untouched}")
    return scores["degraded"]


if __name__ == "__main__":
    degrade()
