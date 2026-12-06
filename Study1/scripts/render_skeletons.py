"""Draw the detected skeleton on the trial videos.

The full pilot leaves save_video off. This command turns it on for one trial,
re-runs pose estimation, and then restores the previous setting.

    python Study1/scripts/render_skeletons.py
    python Study1/scripts/render_skeletons.py static1
"""

from __future__ import annotations

import sys

import rtoml

from pilot_common import SESSION, enable_cuda_dlls, trial_config


def render(trial: str = "squats1") -> None:
    enable_cuda_dlls()
    from Pose2Sim import Pose2Sim

    path = SESSION / "Config.toml"
    config = rtoml.load(path)
    previous_video = config["pose"].get("save_video", "none")
    previous_overwrite = config["pose"].get("overwrite_pose", False)
    config["pose"]["save_video"] = "to_video"
    config["pose"]["overwrite_pose"] = True
    config["pose"]["display_detection"] = False
    rtoml.dump(config, path, pretty=True)
    try:
        print(f"Rendering skeleton videos for {trial}")
        Pose2Sim.poseEstimation(str(trial_config(trial)))
    finally:
        config = rtoml.load(path)
        config["pose"]["save_video"] = previous_video
        config["pose"]["overwrite_pose"] = previous_overwrite
        rtoml.dump(config, path, pretty=True)
    print(f"Videos written to {SESSION / trial / 'pose'}")


if __name__ == "__main__":
    render(sys.argv[1] if len(sys.argv) > 1 else "squats1")
