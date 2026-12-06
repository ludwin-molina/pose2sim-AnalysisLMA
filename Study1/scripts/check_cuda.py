"""Confirm that RTMPose actually runs on the CUDA execution provider."""

from __future__ import annotations

import sys

from pilot_common import SESSION, enable_cuda_dlls

enable_cuda_dlls()

import cv2
import numpy as np
import onnxruntime as ort


def verify_cuda() -> None:
    providers = ort.get_available_providers()
    print("ONNX Runtime providers:", providers)
    if "CUDAExecutionProvider" not in providers:
        raise SystemExit(
            "CUDAExecutionProvider is not available. "
            "The pilot stops here instead of running pose estimation on CPU. "
            f"Providers: {providers}"
        )

    video = SESSION / "squats1" / "videos" / "cam0.avi"
    if not video.is_file():
        raise FileNotFoundError(f"Prepare the session before the CUDA check. Missing {video}")

    from Pose2Sim.poseEstimation import setup_backend_device, setup_model_class_mode, setup_pose_tracker

    backend, device = setup_backend_device("onnxruntime", "cuda")
    if (backend, device) != ("onnxruntime", "cuda"):
        raise SystemExit(
            "Pose2Sim did not accept the CUDA device. "
            f"It resolved backend={backend}, device={device}."
        )

    _, model_class, mode = setup_model_class_mode("Body_with_feet", "balanced", {})
    tracker = setup_pose_tracker(model_class, 1, mode, False, "onnxruntime", "cuda")
    sessions = _inference_sessions(tracker)
    if not sessions:
        raise SystemExit("RTMPose loaded, but no ONNX Runtime session was found to confirm the CUDA provider.")
    used = sorted({provider for session in sessions for provider in session.get_providers()})
    print("RTMPose session providers:", used)
    if "CUDAExecutionProvider" not in used:
        raise SystemExit(
            "The RTMPose session did not use CUDAExecutionProvider. "
            f"Providers in use: {used}"
        )

    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read a frame from {video}")

    keypoints, scores = tracker(frame)
    keypoints = np.asarray(keypoints)
    if keypoints.size == 0 or keypoints.ndim != 3 or keypoints.shape[-1] != 2:
        raise RuntimeError(f"RTMPose on CUDA returned no usable keypoints: shape {keypoints.shape}")
    print(
        f"CUDA RTMPose OK on one squats1 frame: "
        f"{keypoints.shape[0]} person(s), {keypoints.shape[1]} keypoints."
    )


def _inference_sessions(root):
    seen = set()
    found = []

    def walk(obj):
        if obj is None or id(obj) in seen:
            return
        if isinstance(obj, (str, int, float, bytes, bool)):
            return
        seen.add(id(obj))
        if obj.__class__.__name__ == "InferenceSession":
            found.append(obj)
            return
        values = []
        attrs = getattr(obj, "__dict__", None)
        if isinstance(attrs, dict):
            values.extend(attrs.values())
        if isinstance(obj, (list, tuple, set)):
            values.extend(obj)
        elif isinstance(obj, dict):
            values.extend(obj.values())
        for value in values:
            walk(value)

    walk(root)
    return found


if __name__ == "__main__":
    try:
        verify_cuda()
    except SystemExit:
        raise
    except Exception as error:
        print(f"CUDA RTMPose check failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
