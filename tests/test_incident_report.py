"""Tests de la foto por incidente y de ``incidents.html``."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from bermguard.analytics.berm_erosion import (
    ErosionIncidentBuilder,
    ErosionObservation,
    erosion_key,
)
from bermguard.analytics.incident_report import (
    REPORT_NAME,
    _reloj,
    berm_snapshot_label,
    encode_snapshot,
    snapshot_label,
    write_berm_snapshots,
    write_incident_report,
)
from bermguard.analytics.incidents import (
    IncidentBuilder,
    TrackObservation,
    build_incidents,
    incident_key,
)
from bermguard.core.types import BBox, RiskLevel

FPS = 10.0
S, C, X = RiskLevel.SAFE, RiskLevel.CAUTION, RiskLevel.CRITICAL


def obs(frame, track, risk=X, dist=None, shot=0):
    return TrackObservation(
        frame=frame,
        timestamp_s=frame / FPS,
        shot=shot,
        track_id=track,
        vehicle_class="caex",
        risk=risk,
        nearest_m=dist,
        nearest_track_id=None if dist is None else 99,
    )


def escena() -> list[TrackObservation]:
    """Dos equipos que se cruzan, un hueco largo y un corte de toma."""
    datos = []
    for f in range(40):
        datos.append(obs(f, 1, X if 3 <= f <= 12 or f >= 30 else S, 12.0 - (f % 7)))
        datos.append(obs(f, 2, X if 5 <= f <= 9 else C, 8.0 + (f % 3)))
    datos += [obs(f, 1, X, 6.0, shot=1) for f in range(40, 44)]
    return datos


def test_en_linea_da_lo_mismo_que_en_lote():
    datos = escena()
    constructor = IncidentBuilder(FPS, max_gap_s=1.0)
    for o in datos:  # orden de frame, como en el bucle
        constructor.add(o)
    revuelto = datos[:]
    random.Random(7).shuffle(revuelto)
    assert constructor.rows() == build_incidents(revuelto, FPS, max_gap_s=1.0)
    assert len(constructor.rows()) == 4


def test_add_avisa_el_primer_frame_y_cada_nuevo_peor():
    constructor = IncidentBuilder(FPS)
    avisos = [
        constructor.add(obs(f, 1, r, d))
        for f, (r, d) in enumerate([(S, 3.0), (X, 9.0), (X, 7.0), (X, 8.0), (X, 5.0), (X, None)])
    ]
    clave = (0, 1, 1)
    assert avisos == [None, clave, clave, None, clave, None]
    fila = constructor.rows()[0]
    assert incident_key(fila) == clave
    assert fila["worst_frame"] == 4


def test_rechaza_observaciones_que_retroceden():
    constructor = IncidentBuilder(FPS)
    constructor.add(obs(5, 1))
    with pytest.raises(ValueError, match="orden"):
        constructor.add(obs(3, 1))


def test_rows_no_cierra_el_incidente_abierto():
    constructor = IncidentBuilder(FPS)
    constructor.add(obs(0, 1))
    assert len(constructor.rows()) == 1
    constructor.add(obs(1, 1))
    assert constructor.rows()[0]["critical_frames"] == 2


def test_reporte_escribe_fotos_html_y_columna_snapshot(tmp_path: Path):
    filas = build_incidents(escena(), FPS)
    capturas = {incident_key(f): f"jpeg-{f['incident_id']}".encode() for f in filas[:-1]}

    salida = write_incident_report(filas, capturas, tmp_path, "video<1>.mp4")

    assert [f["snapshot"] for f in salida[:-1]] == [
        f"incidents/incident_{i:03d}.jpg" for i in range(1, len(filas))
    ]
    assert salida[-1]["snapshot"] == ""
    assert (tmp_path / "incidents" / "incident_001.jpg").read_bytes() == b"jpeg-1"
    assert not (tmp_path / "incidents" / f"incident_{len(filas):03d}.jpg").exists()

    pagina = (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    # Autocontenido: las fotos van embebidas, no enlazadas.
    assert pagina.count('src="data:image/jpeg;base64,') == len(filas) - 1
    assert "incidents/incident_" not in pagina
    assert pagina.count("<article>") == len(filas)
    assert "Sin captura" in pagina
    assert "video&lt;1&gt;.mp4" in pagina and "video<1>" not in pagina
    assert f"<b>{len(filas)}</b>incidentes" in pagina


def test_reporte_sin_incidentes(tmp_path: Path):
    assert write_incident_report([], {}, tmp_path, "v.mp4") == []
    assert "Sin incidentes críticos" in (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    assert not (tmp_path / "incidents").exists()


def erosion(frame: int, tramo: int, caida: float) -> ErosionObservation:
    return ErosionObservation(
        frame=frame,
        timestamp_s=frame / FPS,
        shot=0,
        segment=tramo,
        x_from_px=tramo * 50,
        x_to_px=tramo * 50 + 50,
        drop_m=caida,
        drop_px=caida * 10,
        crest_y_px=180.0 + caida * 10,
        baseline_y_px=180.0,
    )


def test_reporte_con_seccion_del_pretil(tmp_path: Path):
    constructor = ErosionIncidentBuilder(FPS)
    for f in range(20, 30):
        constructor.add(erosion(f, 4, 0.6 + 0.01 * f))
    for f in range(40, 44):
        constructor.add(erosion(f, 7, 0.9))
    filas = constructor.rows()
    capturas = {erosion_key(filas[0]): b"jpeg-pretil"}

    pretil = write_berm_snapshots(filas, capturas, tmp_path)
    assert [f["snapshot"] for f in pretil] == ["incidents/berm_incident_001.jpg", ""]
    assert (tmp_path / "incidents" / "berm_incident_001.jpg").read_bytes() == b"jpeg-pretil"

    write_incident_report([], {}, tmp_path, "v.mp4", berm_rows=pretil)
    pagina = (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    assert "Pretil que se erosiona" in pagina
    assert pagina.count('src="data:image/jpeg;base64,') == 1  # una sola con captura
    assert "tramo 4" in pagina and "tramo 7" in pagina
    assert "−0.9 m" in pagina  # peor caida del tramo 4: 0.6 + 0.29
    assert "Sin incidentes críticos" in pagina  # la proximidad sigue con su propio vacio


def test_reporte_sin_erosion_lo_dice_y_sin_evaluar_lo_omite(tmp_path: Path):
    write_incident_report([], {}, tmp_path, "v.mp4", berm_rows=[])
    assert "Sin erosión del pretil" in (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    write_incident_report([], {}, tmp_path, "v.mp4")
    assert "Pretil que se erosiona" not in (tmp_path / REPORT_NAME).read_text(encoding="utf-8")


def test_sin_escala_metrica_lo_dice(tmp_path: Path):
    filas = build_incidents([obs(0, 1), obs(1, 1)], FPS)
    write_incident_report(filas, {}, tmp_path, "v.mp4")
    pagina = (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    assert "sin escala métrica" in pagina
    assert "<b>sin escala</b>distancia mínima" in pagina


def test_tiempo_critico_no_cuenta_dos_veces_un_acercamiento(tmp_path: Path):
    # Dos equipos críticos a la vez (frames 0-9) y uno solo después (25-29): 1.5 s.
    obs_ = [o for f in range(10) for o in (obs(f, 1), obs(f, 2))]
    obs_ += [obs(f, 1) for f in range(25, 30)]
    write_incident_report(build_incidents(obs_, FPS), {}, tmp_path, "v.mp4")
    assert "<b>1.5 s</b>en zona crítica" in (tmp_path / REPORT_NAME).read_text(encoding="utf-8")


def test_etiqueta_del_pretil():
    assert berm_snapshot_label(5, 0.74) == "PRETIL tramo 5 - 0.7 m"


def test_reloj_y_etiqueta():
    assert _reloj(0) == "00:00.0"
    assert _reloj(75.34) == "01:15.3"
    assert _reloj(59.96) == "01:00.0"
    assert snapshot_label("caex", 3, 6.84) == "CAEX #3 - 6.8 m"
    assert snapshot_label("bulldozer", 2, None) == "BULLDOZER #2"


def test_la_captura_es_un_jpeg_del_tamano_del_frame():
    cv2 = pytest.importorskip("cv2")
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    original = frame.copy()
    datos = encode_snapshot(frame, BBox(100, 120, 198, 300), "CAEX #1 - 6.8 m")
    assert np.array_equal(frame, original), "no debe dibujar sobre el frame del video"
    imagen = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    assert imagen.shape == frame.shape
    # El marco blanco rodea la caja del equipo.
    assert imagen[150:250, 95:98].mean() > 200
    assert imagen[150:250, 140].mean() < 120, "el interior de la caja queda intacto"
    # Una caja que toca el borde inferior no saca la etiqueta del cuadro.
    assert encode_snapshot(frame, BBox(500, 200, 640, 360), "CAEX #9")[:2] == b"\xff\xd8"
