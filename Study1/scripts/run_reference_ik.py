"""Scale the Lai model on static1 and run marker-based IK on squats1."""

from __future__ import annotations

import os
import xml.etree.ElementTree as etree
from pathlib import Path

from pilot_common import (
    EXCLUDED_REFERENCE_MARKERS,
    LAI_MODEL,
    MOCAP_SQUAT,
    MOCAP_STATIC,
    RESULTS,
    configure_opensim,
    trc_marker_names,
    trc_time_range,
)


MEASUREMENTS = [
    ("pelvis", [("r.ASIS", "L.ASIS"), ("r.ASIS", "r.PSIS")], ["pelvis"]),
    ("thigh_r", [("R_HJC", "r_knee")], ["femur_r", "patella_r"]),
    ("thigh_l", [("L_HJC", "L_knee")], ["femur_l", "patella_l"]),
    ("shank_r", [("r_knee", "r_ankle")], ["tibia_r"]),
    ("shank_l", [("L_knee", "L_ankle")], ["tibia_l"]),
    ("foot_r", [("r_calc", "r_toe")], ["talus_r", "calcn_r", "toes_r"]),
    ("foot_l", [("L_calc", "L_toe")], ["talus_l", "calcn_l", "toes_l"]),
    ("torso", [("C7", "R_Sternum"), ("R_Shoulder", "L_Shoulder")], ["torso"]),
    ("humerus_r", [("R_Shoulder", "R_elbow_lat")], ["humerus_r"]),
    ("humerus_l", [("L_Shoulder", "L_elbow_lat")], ["humerus_l"]),
    ("forearm_r", [("R_elbow_lat", "R_wrist_radius")], ["ulna_r", "radius_r", "hand_r"]),
    ("forearm_l", [("L_elbow_lat", "L_wrist_radius")], ["ulna_l", "radius_l", "hand_l"]),
]


def relative_to_setup(path: Path, setup_dir: Path) -> str:
    return Path(os.path.relpath(path, setup_dir)).as_posix()


def model_markers(model_path: Path) -> list[str]:
    root = etree.parse(model_path).getroot()
    return [node.get("name") for node in root.iter("Marker")]


def marker_task_xml(names: list[str], active: set[str]) -> str:
    tasks = []
    for name in names:
        apply = "true" if name in active else "false"
        tasks.append(
            f'<IKMarkerTask name="{name}"><apply>{apply}</apply><weight>1</weight></IKMarkerTask>'
        )
    return "\n".join(tasks)


def measurement_xml() -> str:
    blocks = []
    for name, pairs, bodies in MEASUREMENTS:
        pair_xml = "\n".join(
            f"<MarkerPair><markers> {left} {right}</markers></MarkerPair>"
            for left, right in pairs
        )
        body_xml = "\n".join(
            f'<BodyScale name="{body}"><axes> X Y Z</axes></BodyScale>'
            for body in bodies
        )
        blocks.append(
            f"""<Measurement name="{name}">
            <apply>true</apply>
            <MarkerPairSet><objects>{pair_xml}</objects><groups /></MarkerPairSet>
            <BodyScaleSet><objects>{body_xml}</objects><groups /></BodyScaleSet>
            </Measurement>"""
        )
    return "\n".join(blocks)


def write_scale_setup(setup_path: Path, model_out: Path, tasks: str) -> None:
    setup_dir = setup_path.parent
    start, end = trc_time_range(MOCAP_STATIC)
    model_file = relative_to_setup(LAI_MODEL, setup_dir)
    marker_file = relative_to_setup(MOCAP_STATIC, setup_dir)
    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40500">
<ScaleTool name="lai_static1">
  <mass>70</mass>
  <height>-1</height>
  <age>-1</age>
  <notes>Scaled from static1.trc. HJC markers are used only for segment lengths.</notes>
  <GenericModelMaker>
    <model_file>{model_file}</model_file>
    <marker_set_file>Unassigned</marker_set_file>
  </GenericModelMaker>
  <ModelScaler>
    <apply>true</apply>
    <scaling_order> measurements</scaling_order>
    <MeasurementSet><objects>
      {measurement_xml()}
    </objects><groups /></MeasurementSet>
    <ScaleSet><objects /><groups /></ScaleSet>
    <marker_file>{marker_file}</marker_file>
    <time_range>{start} {end}</time_range>
    <preserve_mass_distribution>true</preserve_mass_distribution>
    <output_model_file>{model_out.name}</output_model_file>
    <output_scale_file>{model_out.with_name("scale_factors.xml").name}</output_scale_file>
  </ModelScaler>
  <MarkerPlacer>
    <apply>true</apply>
    <IKTaskSet><objects>
      {tasks}
    </objects><groups /></IKTaskSet>
    <marker_file>{marker_file}</marker_file>
    <coordinate_file>Unassigned</coordinate_file>
    <time_range>{start} {end}</time_range>
    <output_motion_file>{model_out.with_name("static_marker_placement.mot").name}</output_motion_file>
    <output_model_file>{model_out.name}</output_model_file>
    <output_marker_file>{model_out.with_name("static_markers.xml").name}</output_marker_file>
    <max_marker_movement>-1</max_marker_movement>
  </MarkerPlacer>
</ScaleTool>
</OpenSimDocument>
"""
    setup_path.write_text(xml, encoding="utf-8")


def write_ik_setup(setup_path: Path, model: Path, mot: Path, tasks: str) -> None:
    setup_dir = setup_path.parent
    start, end = trc_time_range(MOCAP_SQUAT)
    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40500">
<InverseKinematicsTool name="squats1_reference">
  <results_directory>.</results_directory>
  <model_file>{relative_to_setup(model, setup_dir)}</model_file>
  <constraint_weight>Inf</constraint_weight>
  <accuracy>1e-5</accuracy>
  <time_range>{start} {end}</time_range>
  <output_motion_file>{mot.name}</output_motion_file>
  <report_errors>true</report_errors>
  <IKTaskSet><objects>
    {tasks}
  </objects><groups /></IKTaskSet>
  <marker_file>{relative_to_setup(MOCAP_SQUAT, setup_dir)}</marker_file>
  <coordinate_file>Unassigned</coordinate_file>
  <report_marker_locations>false</report_marker_locations>
</InverseKinematicsTool>
</OpenSimDocument>
"""
    setup_path.write_text(xml, encoding="utf-8")


def run_reference() -> Path:
    reference_dir = RESULTS / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    model_out = reference_dir / "lai_static_scaled.osim"
    motion = reference_dir / "squats1_reference.mot"

    markers = model_markers(LAI_MODEL)
    static_markers = set(trc_marker_names(MOCAP_STATIC))
    squat_markers = set(trc_marker_names(MOCAP_SQUAT))
    scale_active = {
        name for name in markers
        if name in static_markers and name not in {"R_HJC_reg", "L_HJC_reg"}
    }
    ik_active = {
        name for name in markers
        if name in squat_markers and name not in EXCLUDED_REFERENCE_MARKERS
    }
    missing = [name for name in ("r.ASIS", "L.ASIS", "r_knee", "L_knee", "r_ankle", "L_ankle") if name not in scale_active]
    if missing:
        raise RuntimeError(f"Static TRC is missing markers required for scaling: {missing}")

    write_scale_setup(reference_dir / "scale_setup.xml", model_out, marker_task_xml(markers, scale_active))
    write_ik_setup(reference_dir / "ik_setup.xml", model_out, motion, marker_task_xml(markers, ik_active))
    opensim = configure_opensim(reference_dir / "opensim_reference.log")
    previous = Path.cwd()
    os.chdir(reference_dir)
    try:
        print("Scaling LaiArnold on static1.trc")
        scaler = opensim.ScaleTool("scale_setup.xml")
        if scaler.run() is False or not model_out.is_file():
            raise RuntimeError("Lai model scaling failed")

        print("Reference IK on squats1.trc")
        ik = opensim.InverseKinematicsTool("ik_setup.xml")
        if ik.run() is False or not motion.is_file():
            raise RuntimeError("Reference inverse kinematics failed")
    finally:
        os.chdir(previous)
    if not motion.is_file():
        raise FileNotFoundError(motion)
    print(f"Reference motion: {motion}")
    return motion


if __name__ == "__main__":
    run_reference()
