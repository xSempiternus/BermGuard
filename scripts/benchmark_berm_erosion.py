"""Benchmark de la alerta de erosión del pretil sobre secuencias con erosión sembrada.

El material no trae ninguna erosión conocida, así que sobre él la alerta no se puede
evaluar. Este benchmark siembra una erosión de profundidad conocida en un tramo de la
cresta, con el ruido medido en el material (jitter por columna, cobertura, oclusión por
maquinaria, cámara que cabecea), y mide:

- **Recall**: fracción de secuencias en que la alerta se dispara en el tramo erosionado.
- **Falsas alarmas por minuto**: incidentes fuera del tramo erosionado, o cualquier
  incidente en las secuencias sin erosión.
- **Latencia**: desde que la erosión llega a su profundidad final hasta el aviso.

Los parámetros de suavizado se eligieron con las semillas 100 a 109 (regla: el menor
``noise_multiple`` sin falsas alarmas en ningún nivel de ruido); este benchmark usa las
semillas 0 a ``--seeds``, que no se usaron para elegir nada (ADR 0011).

Uso:
    python scripts/benchmark_berm_erosion.py --out docs/experimentos/erosion_sintetica.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bermguard.analytics.berm_erosion import BermErosionMonitor, ErosionIncidentBuilder
from bermguard.benchmark.synthetic import ErosionSpec, crest_sequence

JITTER_PX = (0.6, 2.0, 6.0)
"""Extremos y mediana del jitter por columna medido en el material (0.6 a 5.7 px)."""
CABECEO_PX = 8.0
"""Cabeceo de la cámara. En la simulación el horizonte lo sigue, así que esto prueba que
medir la cresta desde el horizonte lo compensa; no prueba una escena sin horizonte."""
DURACION_CONTROL_S = 60.0
"""Las secuencias sin erosión son más largas: las falsas alarmas son raras y hacen falta
minutos para contarlas."""
EROSION_M = (0.0, 0.5, 0.75, 1.0)
"""0.5 m es el umbral; 0.75 y 1.0 m, una y media y dos veces el umbral."""


def correr(spec: ErosionSpec, semilla: int) -> list[dict[str, object]]:
    """Pasa una secuencia por la alerta y devuelve sus incidentes."""
    monitor = BermErosionMonitor(spec.fps)
    incidentes = ErosionIncidentBuilder(spec.fps)
    for i, cuadro in enumerate(crest_sequence(spec, semilla)):
        if cuadro.camera_height_m is not None:
            monitor.observe_camera_height(cuadro.camera_height_m)
        for obs in monitor.update(
            i, i / spec.fps, 0, cuadro.crest_y_px, cuadro.base_y_px, cuadro.horizon_y_px
        ):
            incidentes.add(obs)
    return incidentes.rows()


def en_el_tramo(fila: dict[str, object], spec: ErosionSpec) -> bool:
    """Si el incidente es de un tramo que toca columnas erosionadas."""
    desde, hasta = int(str(fila["x_from_px"])), int(str(fila["x_to_px"]))
    return desde < spec.erosion_from_px + spec.erosion_width_px and hasta > spec.erosion_from_px


def evaluar(spec: ErosionSpec, semillas: int) -> dict[str, object]:
    detectadas, falsas, latencias, caidas = 0, 0, [], []
    fin_rampa = spec.erosion_start_s + spec.erosion_ramp_s
    for semilla in range(semillas):
        filas = correr(spec, semilla)
        propias = [f for f in filas if spec.erosion_m > 0 and en_el_tramo(f, spec)]
        falsas += len(filas) - len(propias)
        if propias:
            detectadas += 1
            primera = min(float(str(f["start_s"])) for f in propias)
            latencias.append(primera - fin_rampa)
            caidas.append(max(float(str(f["max_drop_m"])) for f in propias))
    minutos = semillas * spec.duration_s / 60.0
    return {
        "recall": round(detectadas / semillas, 3) if spec.erosion_m > 0 else None,
        "falsas_alarmas_por_min": round(falsas / minutos, 2),
        "latencia_mediana_s": round(float(np.median(latencias)), 2) if latencias else None,
        "caida_medida_mediana_m": round(float(np.median(caidas)), 2) if caidas else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    filas = []
    for jitter in JITTER_PX:
        for erosion in EROSION_M:
            spec = ErosionSpec(
                jitter_px=jitter,
                camera_drift_px=CABECEO_PX,
                erosion_m=erosion,
                duration_s=DURACION_CONTROL_S if erosion == 0 else ErosionSpec().duration_s,
            )
            resultado = evaluar(spec, args.seeds)
            filas.append({"jitter_px": jitter, "erosion_m": erosion, **resultado})
            print(
                f"jitter {jitter:3.1f}  erosion {erosion:4.2f}  recall {resultado['recall']}  "
                f"falsas/min {resultado['falsas_alarmas_por_min']}  "
                f"latencia {resultado['latencia_mediana_s']}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "semillas": args.seeds,
                "px_por_metro": round(ErosionSpec().px_per_m, 2),
                "umbral_m": 0.5,
                "cabeceo_px": CABECEO_PX,
                "duracion_s": ErosionSpec().duration_s,
                "duracion_control_s": DURACION_CONTROL_S,
                "filas": filas,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
