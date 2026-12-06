"""One PDF with the squats1 tables and figures."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from pilot_common import JOINTS, RESULTS

JOINT_LABEL = {
    "hip_flexion_r": "Cadera derecha",
    "hip_flexion_l": "Cadera izquierda",
    "knee_angle_r": "Rodilla derecha",
    "knee_angle_l": "Rodilla izquierda",
}
STRATEGY_LABEL = {"equal": "Iguales", "fixed": "Fijos", "quality": "Calidad"}
CONDITION_LABEL = {"original": "Original", "degraded": "Degradada"}
FIGURES = (
    ("kinematics_original.png", "Cinemática del seguimiento original. La referencia es la cinemática inversa de los marcadores de laboratorio."),
    ("rmse_by_strategy.png", "RMSE frente a la referencia, por estrategia y condición."),
    ("rmsd_degradation.png", "Cambio al ocultar rodilla y tobillo en Cam0 y Cam2."),
)


def _cell(value) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.2f}"


def _draw_table(pdf, title: str, columns: list[str], rows: list[list[str]], note: str) -> None:
    figure = plt.figure(figsize=(11, 8.5))
    figure.suptitle(title, fontsize=14, y=0.97)
    axis = figure.add_axes([0.04, 0.12, 0.92, 0.78])
    axis.axis("off")
    table = axis.table(cellText=rows, colLabels=columns, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#1f4e79")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f4f7fb")
    figure.text(0.05, 0.05, note, fontsize=8, wrap=True)
    pdf.savefig(figure)
    plt.close(figure)


def _overview(pdf, summary: dict) -> None:
    delta = summary["mean_delta_rmse_quality_minus_fixed_deg"]
    pose = summary.get("pose_seconds", {})
    residuals = summary.get("mean_marker_residual", {})
    figure = plt.figure(figsize=(11, 8.5))
    figure.suptitle("Piloto squats1: peso por calidad de reconstrucción", fontsize=16, y=0.96)
    lines = [
        "Un participante, una prueba (squats1). static1 solo escala los modelos.",
        "El reloj no se desplaza para reducir el error. La referencia a 100 Hz se interpola",
        "a los 470 tiempos del movimiento markerless. La flexión es positiva en los dos modelos.",
        "",
        "Pregunta: ¿bajar el peso de un marcador mal visto reduce el RMSE frente a los pesos fijos?",
        f"Original: delta RMSE medio (calidad − fijos) = {delta['original']:+.3f}°.",
        f"Degradada: delta RMSE medio (calidad − fijos) = {delta['degraded']:+.2f}°.",
        "Un valor negativo favorece al peso por calidad. Un squat no generaliza el método.",
        "",
        f"Pose en GPU: static1 {pose.get('static1', float('nan')):.1f} s, squats1 {pose.get('squats1', float('nan')):.1f} s.",
        "Residuo medio de marcadores en la cinemática inversa markerless (cm):",
    ]
    for key, value in residuals.items():
        lines.append(f"    {key}: {value * 100:.2f}")
    figure.text(0.06, 0.90, "\n".join(lines), va="top", ha="left", fontsize=11, family="sans-serif")
    pdf.savefig(figure)
    plt.close(figure)


def _metric_pages(pdf, metrics: pd.DataFrame) -> None:
    columns = ["Condición", "Estrategia", "Articulación", "RMSE", "Sesgo", "Máx.", "Δ RMSE", "RMSD"]
    rows = []
    ordered = metrics.copy()
    ordered["condition"] = pd.Categorical(ordered["condition"], ["original", "degraded"])
    ordered["strategy"] = pd.Categorical(ordered["strategy"], ["equal", "fixed", "quality"])
    ordered["joint"] = pd.Categorical(ordered["joint"], JOINTS)
    ordered = ordered.sort_values(["condition", "strategy", "joint"])
    for record in ordered.itertuples(index=False):
        rows.append([
            CONDITION_LABEL[record.condition],
            STRATEGY_LABEL[record.strategy],
            JOINT_LABEL[record.joint],
            _cell(record.rmse_deg),
            _cell(record.bias_deg),
            _cell(record.max_abs_error_deg),
            _cell(record.delta_rmse_quality_minus_fixed_deg),
            _cell(record.rmsd_degradation_deg),
        ])
    _draw_table(
        pdf,
        "Error angular frente a la cinemática inversa de marcadores (grados)",
        columns,
        rows,
        "Δ RMSE = calidad − fijos, y solo se muestra en la fila de calidad. RMSD compara la trayectoria degradada con la original de la misma estrategia.",
    )


def _figures(pdf) -> None:
    for filename, caption in FIGURES:
        path = RESULTS / filename
        if not path.is_file():
            continue
        image = plt.imread(path)
        figure = plt.figure(figsize=(11, 8.5))
        figure.suptitle(caption, fontsize=11)
        axis = figure.add_axes([0.04, 0.04, 0.92, 0.86])
        axis.imshow(image)
        axis.axis("off")
        pdf.savefig(figure)
        plt.close(figure)


def write_report() -> None:
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    destination = RESULTS / "squats1_report.pdf"
    with PdfPages(destination) as pdf:
        _overview(pdf, summary)
        _metric_pages(pdf, metrics)
        _figures(pdf)
        pdf.infodict()["Title"] = "Piloto squats1: peso por calidad de reconstrucción"
    print(f"Report written to {destination}")


if __name__ == "__main__":
    write_report()
