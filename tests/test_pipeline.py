"""Test de integración: el orquestador completo sobre un video sintético.

El detector es un doble que devuelve dos CAEX fijos; el resto de las etapas son
las reales. Comprueba que el pipeline escribe todos los artefactos que promete y
que las métricas del metadata salen con valores coherentes.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import pytest

from bermguard.analytics.height import GroundPlaneHeightEstimator
from bermguard.analytics.proximity import ProximityAnalyzer
from bermguard.benchmark.synthetic import SceneSpec, make_scene
from bermguard.core.config import config_for_method
from bermguard.core.types import BBox, Detection, VehicleClass
from bermguard.pipeline.orchestrator import Orchestrator
from bermguard.vision.berm.classical import ClassicalBermSegmenter
from bermguard.vision.tracking import IouTracker

FRAMES = 24


class DetectorFijo:
    """Dos CAEX quietos, con la cresta sintética dentro de su banda de búsqueda."""

    name = "doble:fijo"

    def detect(self, frame):
        return [
            Detection(-1, VehicleClass.CAEX, BBox(100, 120, 198, 300), 0.9),
            Detection(-1, VehicleClass.CAEX, BBox(220, 120, 318, 300), 0.9),
        ]


@pytest.fixture
def video(tmp_path: Path) -> Path:
    destino = tmp_path / "sintetico.mp4"
    writer = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (640, 360))
    for i in range(FRAMES):
        writer.write(make_scene(SceneSpec(tracks=0), seed=i, phase=0.01 * i).image)
    writer.release()
    return destino


def test_pipeline_escribe_todos_los_artefactos(video: Path, tmp_path: Path):
    config = config_for_method(1, Path("configs"))
    orquestador = Orchestrator(
        config=config,
        detector=DetectorFijo(),
        device="cpu",
        tracker=IouTracker(),
        berm_segmenter=ClassicalBermSegmenter(),
        height_estimator=GroundPlaneHeightEstimator(),
        proximity=ProximityAnalyzer(),
    )
    salida = tmp_path / "out"
    metadata = orquestador.process_video(video, salida)

    esperados = {
        "sintetico_osd.mp4",
        "metadata.json",
        "berm_profile.csv",
        "proximity_events.csv",
        "berm_height.png",
        "incidents.csv",
        "incidents.html",
        "berm_incidents.csv",
    }
    assert esperados <= {p.name for p in salida.iterdir()}

    escrito = json.loads((salida / "metadata.json").read_text(encoding="utf-8"))
    assert escrito["frames_processed"] == FRAMES == metadata.frames_processed
    assert escrito["berm_coverage_mean"] > 0.5
    # La escena se mueve 0.01 rad por frame: columna a columna la cresta casi no salta.
    assert escrito["berm_crest_jitter_col_px"] < 1.0
    assert "berm" in escrito["timing"]["stage_ms"]
    assert "erosion" in escrito["timing"]["stage_ms"]


class DetectorPegado:
    """Dos CAEX quietos a unos 7 m: más cerca que el umbral crítico de 10 m."""

    name = "doble:pegado"

    def detect(self, frame):
        return [
            Detection(-1, VehicleClass.CAEX, BBox(100, 120, 198, 300), 0.9),
            Detection(-1, VehicleClass.CAEX, BBox(170, 120, 268, 300), 0.9),
        ]


def test_pipeline_resume_incidentes_criticos(video: Path, tmp_path: Path):
    """Dos CAEX quietos y pegados: un solo incidente por equipo, de punta a punta."""
    config = config_for_method(1, Path("configs"))
    orquestador = Orchestrator(
        config=config,
        detector=DetectorPegado(),
        device="cpu",
        tracker=IouTracker(),
        proximity=ProximityAnalyzer(),
    )
    salida = tmp_path / "out"
    orquestador.process_video(video, salida)

    with (salida / "proximity_events.csv").open(encoding="utf-8") as handle:
        eventos = list(csv.DictReader(handle))
    with (salida / "incidents.csv").open(encoding="utf-8") as handle:
        incidentes = list(csv.DictReader(handle))

    criticos = [e for e in eventos if e["risk"] == "critical"]
    assert criticos, "la escena de prueba debe producir alertas criticas"
    assert len(incidentes) == len({e["track_id"] for e in criticos})
    for incidente in incidentes:
        propios = [e for e in criticos if e["track_id"] == incidente["track_id"]]
        assert int(incidente["critical_frames"]) == len(propios)
        assert int(incidente["start_frame"]) == min(int(e["frame"]) for e in propios)
        assert int(incidente["end_frame"]) == max(int(e["frame"]) for e in propios)
        assert float(incidente["min_distance_m"]) < config.proximity.critical_m
        assert incidente["nearest_track_id"] != incidente["track_id"]

        # La foto del peor instante es un frame del video anotado, a resolución completa.
        foto = cv2.imread(str(salida / incidente["snapshot"]))
        assert foto is not None and foto.shape == (360, 640, 3)

    pagina = (salida / "incidents.html").read_text(encoding="utf-8")
    assert pagina.count('src="data:image/jpeg;base64,') == len(incidentes)


def test_pipeline_avisa_la_erosion_del_pretil(tmp_path: Path):
    """La cresta de un tramo baja 20 px a mitad del video: un incidente de pretil."""
    from bermguard.benchmark.synthetic import erosion_offset

    fps, cuadros = 12.0, 96
    hundimiento = erosion_offset(640, 400, 110, 1.0)
    video = tmp_path / "erosion.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(cuadros):
        profundidad = 20.0 * min(1.0, max(0.0, (i - 36) / 12))
        escena = make_scene(SceneSpec(tracks=0), seed=i, crest_offset_px=hundimiento * profundidad)
        writer.write(escena.image)
    writer.release()

    orquestador = Orchestrator(
        config=config_for_method(1, Path("configs")),
        detector=DetectorFijo(),
        device="cpu",
        tracker=IouTracker(),
        berm_segmenter=ClassicalBermSegmenter(),
        height_estimator=GroundPlaneHeightEstimator(),
        proximity=ProximityAnalyzer(),
    )
    salida = tmp_path / "out"
    orquestador.process_video(video, salida)

    with (salida / "berm_incidents.csv").open(encoding="utf-8") as handle:
        incidentes = list(csv.DictReader(handle))
    assert incidentes, "la erosion sembrada debe producir un incidente de pretil"
    for incidente in incidentes:
        # Solo tramos que tocan la zona hundida (400-510 px), y despues de que empieza.
        assert int(incidente["x_to_px"]) > 400 and int(incidente["x_from_px"]) < 510
        assert int(incidente["start_frame"]) > 36
        assert float(incidente["max_drop_m"]) >= 0.5
        foto = cv2.imread(str(salida / incidente["snapshot"]))
        assert foto is not None and foto.shape == (360, 640, 3)

    pagina = (salida / "incidents.html").read_text(encoding="utf-8")
    assert "Pretil que se erosiona" in pagina
