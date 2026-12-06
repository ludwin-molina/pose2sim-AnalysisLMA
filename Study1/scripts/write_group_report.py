"""Combine the nine squats1 analyses into one table, two figures, and a PDF."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from pilot_common import (
    COMPLETED_SUBJECT,
    EXCLUDED_SUBJECTS,
    GROUP_SUBJECTS,
    JOINTS,
    RESULTS,
    STRATEGIES,
    STUDY,
    use_subject,
)

JOINT_LABEL = {
    "hip_flexion_r": "Cadera derecha",
    "hip_flexion_l": "Cadera izquierda",
    "knee_angle_r": "Rodilla derecha",
    "knee_angle_l": "Rodilla izquierda",
}
STRATEGY_LABEL = {"equal": "Iguales", "fixed": "Fijos", "quality": "Calidad"}
CONDITION_LABEL = {"original": "Original", "degraded": "Degradada"}
GROUP = STUDY / "results" / "group"


def subject_results(subject: str):
    use_subject(subject)
    return RESULTS.get()


def load_metrics() -> pd.DataFrame:
    frames = []
    for subject in GROUP_SUBJECTS:
        path = subject_results(subject) / "metrics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing metrics for {subject}: {path}")
        frame = pd.read_csv(path)
        frame.insert(0, "subject", subject)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in ("original", "degraded"):
        for strategy in STRATEGIES:
            for joint in JOINTS:
                subset = metrics[
                    (metrics.condition == condition)
                    & (metrics.strategy == strategy)
                    & (metrics.joint == joint)
                ]
                delta = subset["delta_rmse_quality_minus_fixed_deg"]
                rows.append({
                    "condition": condition,
                    "strategy": strategy,
                    "joint": joint,
                    "n_subjects": int(subset["subject"].nunique()),
                    "rmse_mean": float(subset["rmse_deg"].mean()),
                    "rmse_sd": float(subset["rmse_deg"].std(ddof=1)),
                    "bias_mean": float(subset["bias_deg"].mean()),
                    "bias_sd": float(subset["bias_deg"].std(ddof=1)),
                    "max_abs_mean": float(subset["max_abs_error_deg"].mean()),
                    "delta_rmse_mean": float(delta.mean()) if strategy == "quality" else np.nan,
                    "delta_rmse_sd": float(delta.std(ddof=1)) if strategy == "quality" else np.nan,
                    "rmsd_mean": float(subset["rmsd_degradation_deg"].mean()) if condition == "degraded" else np.nan,
                    "rmsd_sd": float(subset["rmsd_degradation_deg"].std(ddof=1)) if condition == "degraded" else np.nan,
                })
    return pd.DataFrame(rows)


def plot_delta(metrics: pd.DataFrame) -> None:
    quality = metrics[metrics.strategy == "quality"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    subjects = GROUP_SUBJECTS
    x = np.arange(len(subjects))
    width = 0.18
    for axis, condition in zip(axes, ("original", "degraded")):
        for offset, joint in enumerate(JOINTS):
            values = [
                quality[(quality.subject == subject) & (quality.condition == condition) & (quality.joint == joint)][
                    "delta_rmse_quality_minus_fixed_deg"
                ].iloc[0]
                for subject in subjects
            ]
            axis.bar(x + (offset - 1.5) * width, values, width, label=JOINT_LABEL[joint])
        axis.axhline(0, color="black", lw=0.8)
        axis.set_xticks(x, [subject.replace("subject", "") for subject in subjects])
        axis.set_xlabel("Sujeto")
        axis.set_title(CONDITION_LABEL[condition])
        axis.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Δ RMSE calidad − fijos (grados)")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Cambio de RMSE al usar el peso por calidad")
    figure.tight_layout()
    figure.savefig(GROUP / "delta_rmse_by_subject.png", dpi=150)
    plt.close(figure)


def plot_mean_rmse(summary: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    x = np.arange(len(JOINTS))
    width = 0.25
    colors = {"equal": "#4c78a8", "fixed": "#f58518", "quality": "#54a24b"}
    for axis, condition in zip(axes, ("original", "degraded")):
        for offset, strategy in enumerate(STRATEGIES):
            subset = summary[(summary.condition == condition) & (summary.strategy == strategy)]
            means = [subset[subset.joint == joint]["rmse_mean"].iloc[0] for joint in JOINTS]
            errors = [subset[subset.joint == joint]["rmse_sd"].iloc[0] for joint in JOINTS]
            axis.bar(
                x + (offset - 1) * width,
                means,
                width,
                yerr=errors,
                color=colors[strategy],
                label=STRATEGY_LABEL[strategy],
                capsize=3,
            )
        axis.set_xticks(x, [JOINT_LABEL[joint].replace(" ", "\n") for joint in JOINTS], fontsize=8)
        axis.set_title(CONDITION_LABEL[condition])
        axis.set_ylabel("RMSE medio ± DE (grados)")
        axis.grid(True, axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Acuerdo con la cinemática inversa de marcadores, 9 sujetos")
    figure.tight_layout()
    figure.savefig(GROUP / "mean_rmse_by_strategy.png", dpi=150)
    plt.close(figure)


def _table_page(pdf, title: str, columns: list[str], rows: list[list[str]], note: str) -> None:
    figure = plt.figure(figsize=(11, 8.5))
    figure.suptitle(title, fontsize=14, y=0.97)
    axis = figure.add_axes([0.03, 0.14, 0.94, 0.76])
    axis.axis("off")
    table = axis.table(cellText=rows, colLabels=columns, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.25)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#1f4e79")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f4f7fb")
    figure.text(0.04, 0.05, note, fontsize=8)
    pdf.savefig(figure)
    plt.close(figure)


def write_pdf(summary: pd.DataFrame) -> None:
    destination = GROUP / "group_report.pdf"
    with PdfPages(destination) as pdf:
        figure = plt.figure(figsize=(11, 8.5))
        figure.suptitle("Sentadillas: nueve sujetos", fontsize=16, y=0.96)
        excluded = "\n".join(f"{name}: {reason}" for name, reason in EXCLUDED_SUBJECTS.items())
        text = "\n".join([
            "Misma regla que el piloto: squats1, static1 solo para escalar, épsilon 0.25,",
            "degradación de rodilla y tobillo en Cam0 y Cam2, sin desplazar el tiempo.",
            f"{COMPLETED_SUBJECT} es el piloto ya calculado. No se reestimó su pose.",
            "",
            "Sujetos excluidos:",
            excluded,
            "",
            "Δ RMSE = calidad − fijos. Un valor negativo favorece al peso por calidad.",
            "La media y la desviación describen estos nueve squats. No se generaliza más allá.",
        ])
        figure.text(0.06, 0.88, text, va="top", fontsize=12)
        pdf.savefig(figure)
        plt.close(figure)

        columns = ["Condición", "Estrategia", "Articulación", "RMSE", "Sesgo", "Δ RMSE", "RMSD"]
        rows = []
        for record in summary.itertuples(index=False):
            delta = "" if pd.isna(record.delta_rmse_mean) else f"{record.delta_rmse_mean:.2f} ± {record.delta_rmse_sd:.2f}"
            rmsd = "" if pd.isna(record.rmsd_mean) else f"{record.rmsd_mean:.2f} ± {record.rmsd_sd:.2f}"
            rows.append([
                CONDITION_LABEL[record.condition],
                STRATEGY_LABEL[record.strategy],
                JOINT_LABEL[record.joint],
                f"{record.rmse_mean:.2f} ± {record.rmse_sd:.2f}",
                f"{record.bias_mean:.2f} ± {record.bias_sd:.2f}",
                delta,
                rmsd,
            ])
        _table_page(
            pdf,
            "Media ± desviación estándar entre sujetos (grados)",
            columns,
            rows,
            "Nueve sujetos con video. subject6 no entra en la media.",
        )
        for filename, caption in (
            ("delta_rmse_by_subject.png", "Δ RMSE por sujeto. Por debajo de cero, el peso por calidad se acerca más a la referencia que los pesos fijos."),
            ("mean_rmse_by_strategy.png", "RMSE medio de las tres estrategias. Las barras de error son la desviación entre sujetos."),
        ):
            image = plt.imread(GROUP / filename)
            figure = plt.figure(figsize=(11, 8.5))
            figure.suptitle(caption, fontsize=11)
            axis = figure.add_axes([0.04, 0.06, 0.92, 0.84])
            axis.imshow(image)
            axis.axis("off")
            pdf.savefig(figure)
            plt.close(figure)
    print(f"Group report written to {destination}")


def write_group() -> None:
    GROUP.mkdir(parents=True, exist_ok=True)
    (GROUP / "excluded_subjects.json").write_text(
        json.dumps(EXCLUDED_SUBJECTS, indent=2),
        encoding="utf-8",
    )
    metrics = load_metrics()
    summary = summarize(metrics)
    metrics.to_csv(GROUP / "metrics_by_subject.csv", index=False)
    summary.to_csv(GROUP / "summary_by_joint.csv", index=False)
    plot_delta(metrics)
    plot_mean_rmse(summary)
    write_pdf(summary)
    quality = summary[summary.strategy == "quality"]
    means = {
        condition: float(quality.loc[quality.condition == condition, "delta_rmse_mean"].mean())
        for condition in ("original", "degraded")
    }
    (GROUP / "group_summary.json").write_text(
        json.dumps({
            "subjects": GROUP_SUBJECTS,
            "excluded": EXCLUDED_SUBJECTS,
            "mean_of_joint_mean_delta_rmse_quality_minus_fixed_deg": means,
            "note": "Negative delta RMSE means quality weights agree with the marker reference better than fixed weights. These nine squats do not generalize further.",
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    write_group()
