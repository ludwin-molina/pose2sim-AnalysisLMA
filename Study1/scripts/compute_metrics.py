"""Compare markerless joint angles with the marker-based reference."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot_common import (
    JOINTS,
    LAI_MODEL,
    RESULTS,
    STRATEGIES,
    coordinate_range,
    flexion_is_positive,
    read_mot,
    scaled_pose2sim_model,
)


STRATEGY_LABEL = {"equal": "Equal", "fixed": "Fixed", "quality": "Quality"}
COLORS = {"equal": "#4C78A8", "fixed": "#F58518", "quality": "#54A24B", "reference": "#333333"}


def sign_flips(markerless_model, reference_model) -> dict[str, int]:
    flips = {}
    for joint in JOINTS:
        markerless_positive = flexion_is_positive(*coordinate_range(markerless_model, joint))
        reference_positive = flexion_is_positive(*coordinate_range(reference_model, joint))
        flips[joint] = -1 if markerless_positive != reference_positive else 1
    return flips


def on_markerless_time(reference: pd.DataFrame, other: pd.DataFrame, flips: dict[str, int]) -> pd.DataFrame:
    """Interpolate the reference onto the markerless clock over their overlap."""
    start = max(float(reference["time"].iloc[0]), float(other["time"].iloc[0]))
    end = min(float(reference["time"].iloc[-1]), float(other["time"].iloc[-1]))
    time = other.loc[(other["time"] >= start) & (other["time"] <= end), "time"].to_numpy()
    aligned = {"time": time}
    reference_time = reference["time"].to_numpy()
    for joint in JOINTS:
        aligned[joint] = other.loc[(other["time"] >= start) & (other["time"] <= end), joint].to_numpy() * flips[joint]
        aligned[f"reference_{joint}"] = np.interp(time, reference_time, reference[joint].to_numpy())
    return pd.DataFrame(aligned)


def errors(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    delta = estimate - reference
    return {
        "rmse_deg": float(np.sqrt(np.mean(delta ** 2))),
        "bias_deg": float(np.mean(delta)),
        "max_abs_error_deg": float(np.max(np.abs(delta))),
        "n_samples": int(delta.size),
    }


def rmsd(original: np.ndarray, degraded: np.ndarray) -> float:
    delta = degraded - original
    return float(np.sqrt(np.mean(delta ** 2)))


def compute() -> pd.DataFrame:
    reference_mot = read_mot(RESULTS / "reference" / "squats1_reference.mot")
    flips = sign_flips(scaled_pose2sim_model(), LAI_MODEL)
    motions = {
        (condition, strategy): read_mot(RESULTS / "mot" / f"{condition}_{strategy}.mot")
        for condition in ("original", "degraded")
        for strategy in STRATEGIES
    }
    aligned = {
        key: on_markerless_time(reference_mot, motion, flips)
        for key, motion in motions.items()
    }
    clock = aligned[("original", "fixed")]["time"].to_numpy()
    reference_on_time = {
        joint: aligned[("original", "fixed")][f"reference_{joint}"].to_numpy()
        for joint in JOINTS
    }

    rows = []
    for condition in ("original", "degraded"):
        for strategy in STRATEGIES:
            estimate = aligned[(condition, strategy)]
            estimate_time = estimate["time"].to_numpy()
            original = aligned[("original", strategy)]
            for joint in JOINTS:
                reference_joint = np.interp(
                    estimate_time, reference_mot["time"].to_numpy(), reference_mot[joint].to_numpy()
                )
                estimate_joint = estimate[joint].to_numpy()
                original_joint = np.interp(estimate_time, original["time"].to_numpy(), original[joint].to_numpy())
                metrics = errors(reference_joint, estimate_joint)
                metrics.update({
                    "condition": condition,
                    "strategy": strategy,
                    "joint": joint,
                    "sign_flip": flips[joint],
                    "rmsd_degradation_deg": (
                        np.nan if condition == "original"
                        else rmsd(original_joint, estimate_joint)
                    ),
                })
                rows.append(metrics)

    frame = pd.DataFrame(rows)
    delta_rows = []
    for condition in ("original", "degraded"):
        for joint in JOINTS:
            fixed = frame[(frame.condition == condition) & (frame.strategy == "fixed") & (frame.joint == joint)].iloc[0]
            quality = frame[(frame.condition == condition) & (frame.strategy == "quality") & (frame.joint == joint)].iloc[0]
            delta_rows.append({
                "condition": condition,
                "joint": joint,
                "delta_rmse_quality_minus_fixed_deg": quality["rmse_deg"] - fixed["rmse_deg"],
            })
    delta = pd.DataFrame(delta_rows)
    frame = frame.merge(delta, on=["condition", "joint"], how="left")
    frame.loc[frame["strategy"] != "quality", "delta_rmse_quality_minus_fixed_deg"] = np.nan

    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / "metrics.csv", index=False)
    delta.to_csv(RESULTS / "delta_rmse.csv", index=False)

    curves = {"time": clock}
    for joint in JOINTS:
        curves[f"reference_{joint}"] = reference_on_time[joint]
        for condition in ("original", "degraded"):
            for strategy in STRATEGIES:
                estimate = aligned[(condition, strategy)]
                curves[f"{condition}_{strategy}_{joint}"] = np.interp(
                    clock, estimate["time"].to_numpy(), estimate[joint].to_numpy()
                )
    pd.DataFrame(curves).to_csv(RESULTS / "aligned_angles.csv", index=False)

    plot_curves(clock, reference_on_time, aligned)
    plot_rmse(frame)
    plot_rmsd(frame)

    summary = {
        "sign_flips": flips,
        "mean_delta_rmse_quality_minus_fixed_deg": {
            condition: float(delta.loc[delta.condition == condition, "delta_rmse_quality_minus_fixed_deg"].mean())
            for condition in ("original", "degraded")
        },
        "joints": JOINTS,
        "note": "Negative delta RMSE means quality weights agree with the marker reference better than fixed weights.",
    }
    timing_path = RESULTS / "pose_timing.json"
    if timing_path.is_file():
        summary["pose_seconds"] = json.loads(timing_path.read_text(encoding="utf-8"))
    residual_path = RESULTS / "marker_residuals.json"
    if residual_path.is_file():
        summary["mean_marker_residual"] = json.loads(residual_path.read_text(encoding="utf-8"))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))
    print(json.dumps(summary["mean_delta_rmse_quality_minus_fixed_deg"], indent=2))
    from write_report import write_report
    write_report()
    return frame


def plot_curves(time, reference_on_time, aligned) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for axis, joint in zip(axes.ravel(), JOINTS):
        axis.plot(time, reference_on_time[joint], color=COLORS["reference"], lw=2.0, label="Marker reference")
        for strategy in STRATEGIES:
            estimate = aligned[("original", strategy)]
            axis.plot(
                time,
                np.interp(time, estimate["time"].to_numpy(), estimate[joint].to_numpy()),
                color=COLORS[strategy],
                lw=1.3,
                label=STRATEGY_LABEL[strategy],
            )
        axis.set_title(joint.replace("_", " "))
        axis.set_ylabel("Angle (deg)")
        axis.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle("Squats1 original tracking")
    figure.tight_layout()
    figure.savefig(RESULTS / "kinematics_original.png", dpi=150)
    plt.close(figure)


def plot_rmse(frame: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    x = np.arange(len(JOINTS))
    width = 0.25
    for axis, condition in zip(axes, ("original", "degraded")):
        for offset, strategy in enumerate(STRATEGIES):
            values = [
                frame[(frame.condition == condition) & (frame.strategy == strategy) & (frame.joint == joint)]["rmse_deg"].iloc[0]
                for joint in JOINTS
            ]
            axis.bar(x + (offset - 1) * width, values, width, color=COLORS[strategy], label=STRATEGY_LABEL[strategy])
        axis.set_xticks(x, [joint.replace("_", "\n") for joint in JOINTS], fontsize=8)
        axis.set_title(condition)
        axis.set_ylabel("RMSE (deg)")
        axis.grid(True, axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Agreement with marker-based inverse kinematics")
    figure.tight_layout()
    figure.savefig(RESULTS / "rmse_by_strategy.png", dpi=150)
    plt.close(figure)


def plot_rmsd(frame: pd.DataFrame) -> None:
    degraded = frame[frame.condition == "degraded"]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(JOINTS))
    width = 0.25
    for offset, strategy in enumerate(STRATEGIES):
        values = [
            degraded[(degraded.strategy == strategy) & (degraded.joint == joint)]["rmsd_degradation_deg"].iloc[0]
            for joint in JOINTS
        ]
        axis.bar(x + (offset - 1) * width, values, width, color=COLORS[strategy], label=STRATEGY_LABEL[strategy])
    axis.set_xticks(x, [joint.replace("_", "\n") for joint in JOINTS], fontsize=8)
    axis.set_ylabel("RMSD vs original tracking (deg)")
    axis.set_title("Change caused by hiding knee and ankle on two cameras")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "rmsd_degradation.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    compute()
