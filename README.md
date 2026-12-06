# Peso por calidad de reconstrucción en un squat markerless

Piloto de un participante sobre [Pose2Sim](https://github.com/perfanalytics/pose2sim). Compara tres formas de pesar los marcadores en la cinemática inversa de OpenSim, en el seguimiento original y cuando se ocultan rodilla y tobillo en dos cámaras. La referencia es la cinemática inversa de los marcadores de laboratorio.

`static1` solo escala los modelos. Las métricas son de `squats1`.

El manual de la librería Pose2Sim está en [docs/Pose2Sim.md](docs/Pose2Sim.md). Su código sigue bajo la licencia BSD-3-Clause.

## Resultado de este squat

El peso por calidad no cambia el acuerdo con el mocap cuando el seguimiento está completo (delta RMSE medio +0.0001°). Con rodilla y tobillo ocultos en Cam0 y Cam2, el RMSE baja 0.31° de media frente a los pesos fijos. La cadera markerless queda unos 34° por encima de la referencia, con el mismo signo de flexión. Un solo squat no generaliza el método.

El informe con tablas y figuras está en `Study1/results/squats1/squats1_report.pdf`.

## Cómo correrlo

Abre una terminal nueva en este repositorio. El proyecto usa el Python de `Study1/.venv`, así que basta con `python`.

```powershell
python Study1/scripts/run_squats1_pilot.py
```

Eso prepara la sesión, estima la pose en la GPU, triangula, degrada el seguimiento, corre las seis cinemáticas inversas markerless, la referencia de marcadores y el PDF.

Comandos sueltos:

```powershell
python Study1/scripts/compute_metrics.py
python Study1/scripts/render_skeletons.py squats1
python Study1/scripts/write_report.py
```

`render_skeletons.py` vuelve a estimar la pose y guarda `cam0_pose.mp4` … `cam4_pose.mp4` en `Study1/pose2sim_session/squats1/pose/`.

En una ventana de PowerShell abierta fuera de Cursor:

```powershell
.\Study1\.venv\Scripts\Activate.ps1
python Study1/scripts/run_squats1_pilot.py
```

## Dónde está cada cosa

El estudio no usa `Study1/Data`. Los videos de `static1` y `squats1` están copiados en `Study1/pose2sim_session/static1/videos` y `squats1/videos` (`cam0.avi` … `cam4.avi`). La calibración está en `Study1/pose2sim_session/calibration/`. Los marcadores de laboratorio están en `Study1/mocap/` y el modelo Lai en `Study1/model/`.

| Ruta | Contenido |
|---|---|
| `Study1/scripts/` | Preparación, pose, pesos, degradación, métricas y PDF |
| `Study1/pose2sim_session/` | Videos, calibración, JSON de pose, TRC 3D y modelo markerless escalado |
| `Study1/mocap/` | `static1.trc` y `squats1.trc` |
| `Study1/model/` | Modelo Lai usado como referencia |
| `Study1/results/squats1/` | `.mot`, CSV, figuras y el PDF |
| `Study1/.venv/` | Python del estudio. No se sube a GitHub |
| `Pose2Sim/` | Código de la librería |

Los videos, los TRC y los JSON no se suben: pesan demasiado y el `.gitignore` los excluye.

## Regla de pesos

Quedó fijada antes de mirar el error contra el mocap. Épsilon = 0.25.

- Iguales: peso 1 en todos los marcadores HALPE de la cinemática inversa.
- Fijos: pesos de `Pose2Sim/OpenSim_Setup/IK_Setup_Pose2Sim_Halpe26.xml`.
- Calidad: el peso fijo se multiplica por `0.25 + 0.75 q`. `q` es la fracción de cámara-cuadros con confianza 2D de al menos 0.3.

La degradación pone confianza 0 en rodilla y tobillo de Cam0 y Cam2, en todos los cuadros, y vuelve a triangular. Los pesos iguales y fijos no cambian de número; solo cambia el TRC. El modelo escalado es el mismo en las seis soluciones.
