"""Run the three marker-weight strategies on the original and degraded squats."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as etree
from pathlib import Path

from pilot_common import (
    IK_TEMPLATE,
    RESULTS,
    SESSION,
    STRATEGIES,
    configure_opensim,
    filtered_trc,
    quality_scores,
    quality_weight,
    scaled_pose2sim_model,
    trc_time_range,
)


def conventional_weights(tree: etree.ElementTree) -> dict[str, float]:
    weights = {}
    for task in tree.findall(".//IKMarkerTask"):
        weights[task.get("name")] = float(task.findtext("weight"))
    return weights


def write_setup(
    template: etree.ElementTree,
    weights: dict[str, float],
    model: Path,
    trc: Path,
    mot: Path,
    setup_path: Path,
) -> None:
    tree = etree.ElementTree(etree.fromstring(etree.tostring(template.getroot())))
    for task in tree.findall(".//IKMarkerTask"):
        name = task.get("name")
        if name in weights:
            task.find("weight").text = f"{weights[name]:.8g}"
    tool = tree.getroot().find("InverseKinematicsTool")
    tool.find("results_directory").text = mot.parent.as_posix()
    tool.find("model_file").text = model.as_posix()
    start, end = trc_time_range(trc)
    tool.find("time_range").text = f"{start} {end}"
    tool.find("output_motion_file").text = mot.as_posix()
    tool.find("marker_file").text = trc.as_posix()
    tool.find("report_errors").text = "true"
    setup_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(setup_path, xml_declaration=True, encoding="utf-8")


def strategy_weights(conventional: dict[str, float], quality: dict[str, float], strategy: str) -> dict[str, float]:
    if strategy == "equal":
        return {name: 1.0 for name in conventional}
    if strategy == "fixed":
        return dict(conventional)
    if strategy == "quality":
        return {
            name: quality_weight(weight, quality.get(name, 1.0))
            for name, weight in conventional.items()
        }
    raise KeyError(strategy)


def mean_marker_residual(mot: Path) -> float | None:
    import numpy as np

    candidates = list(mot.parent.glob("*ik_marker_errors*"))
    candidates += list(Path.cwd().glob("*ik_marker_errors*"))
    if not candidates:
        return None
    newest = max(candidates, key=lambda path: path.stat().st_mtime)
    destination = mot.with_name(mot.stem + "_marker_errors.sto")
    if newest.resolve() != destination.resolve():
        shutil.copy2(newest, destination)
    lines = destination.read_text(encoding="utf-8", errors="replace").splitlines()
    header = next(index for index, line in enumerate(lines) if line.strip() == "endheader") + 1
    columns = lines[header].split()
    data = np.loadtxt(lines[header + 1 :])
    if data.ndim == 1:
        data = data.reshape(1, -1)
    value_columns = [index for index, name in enumerate(columns) if name.lower() != "time"]
    if not value_columns:
        return None
    return float(np.nanmean(np.abs(data[:, value_columns])))


def run_weighted() -> None:
    template = etree.parse(IK_TEMPLATE)
    conventional = conventional_weights(template)
    model = scaled_pose2sim_model()
    stable_model = RESULTS / "static_scaled_pose2sim.osim"
    RESULTS.mkdir(parents=True, exist_ok=True)
    if stable_model.resolve() != model.resolve():
        shutil.copy2(model, stable_model)

    conditions = {
        "original": SESSION / "squats1",
        "degraded": SESSION / "squats1_degraded",
    }
    quality = {
        condition: quality_scores(trial / "pose-associated")
        for condition, trial in conditions.items()
    }
    (RESULTS / "quality_scores.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    opensim = configure_opensim(RESULTS / "opensim_markerless.log")
    residuals = {}
    for condition, trial in conditions.items():
        trc = filtered_trc(trial)
        for strategy in STRATEGIES:
            weights = strategy_weights(conventional, quality[condition], strategy)
            mot = RESULTS / "mot" / f"{condition}_{strategy}.mot"
            setup = RESULTS / "ik_setup" / f"{condition}_{strategy}.xml"
            mot.parent.mkdir(parents=True, exist_ok=True)
            write_setup(template, weights, stable_model, trc, mot, setup)
            (RESULTS / "weights" / f"{condition}_{strategy}.json").parent.mkdir(parents=True, exist_ok=True)
            (RESULTS / "weights" / f"{condition}_{strategy}.json").write_text(
                json.dumps(weights, indent=2), encoding="utf-8"
            )
            print(f"Markerless IK {condition} / {strategy}")
            tool = opensim.InverseKinematicsTool(str(setup))
            if tool.run() is False or not mot.is_file():
                raise RuntimeError(f"Inverse kinematics failed for {condition} / {strategy}")
            residuals[f"{condition}_{strategy}"] = mean_marker_residual(mot)
    (RESULTS / "marker_residuals.json").write_text(json.dumps(residuals, indent=2), encoding="utf-8")
    print(f"Markerless IK finished. Residuals: {residuals}")


if __name__ == "__main__":
    run_weighted()
