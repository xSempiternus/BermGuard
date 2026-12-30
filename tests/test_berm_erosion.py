"""Tests de la alerta de erosión del pretil.

Los primeros trabajan sobre perfiles de cresta ya segmentados, sin imagen: prueban la
lógica de la alerta (referencia, modo común, escala, histéresis). El último corre el
segmentador real sobre escenas sintéticas con una erosión sembrada, de punta a punta.
"""

from __future__ import annotations

import numpy as np
import pytest

from bermguard.analytics.berm_erosion import (
    BermErosionMonitor,
    ErosionIncidentBuilder,
    ErosionObservation,
    erosion_key,
)
from bermguard.benchmark.synthetic import ErosionSpec, crest_sequence, erosion_offset

FPS = 12.0
ANCHO = 600
HORIZONTE = 60.0
ALTURA_CAMARA = 12.0
CRESTA = 170.0
BASE = CRESTA + 8.0
PX_POR_M = (BASE - HORIZONTE) / ALTURA_CAMARA


def perfil(
    descenso_px: np.ndarray | float = 0.0, ruido: float = 0.3, semilla: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(semilla)
    x = np.arange(ANCHO)
    cresta = CRESTA + 6 * np.sin(x / 90) + descenso_px + rng.normal(0, ruido, ANCHO)
    return cresta.astype(np.float32), np.full(ANCHO, BASE, dtype=np.float32)


def correr(
    descensos: list[np.ndarray | float],
    *,
    horizontes: list[float] | None = None,
    con_escala: bool = True,
    **kw: float,
) -> tuple[BermErosionMonitor, list[list[ErosionObservation]]]:
    monitor = BermErosionMonitor(FPS, **kw)
    salida = []
    for i, descenso in enumerate(descensos):
        if con_escala:
            monitor.observe_camera_height(ALTURA_CAMARA)
        cresta, base = perfil(descenso, semilla=i)
        horizonte = HORIZONTE if horizontes is None else horizontes[i]
        salida.append(monitor.update(i, i / FPS, 0, cresta, base, horizonte))
    return monitor, salida


def dip(desde: int, ancho: int, metros: float) -> np.ndarray:
    return erosion_offset(ANCHO, desde, ancho, metros * PX_POR_M)


def tramos_en_alerta(observaciones: list[list[ErosionObservation]]) -> set[int]:
    return {o.segment for frame in observaciones for o in frame}


# --- La alerta ---------------------------------------------------------------------


def test_pretil_quieto_no_avisa():
    _, obs = correr([0.0] * 120)
    assert tramos_en_alerta(obs) == set()


def test_erosion_sembrada_avisa_en_su_tramo_con_la_caida_correcta():
    # Tramos de 50 px: la erosion cubre entero el tramo 5 (250-300) y un poco a los vecinos.
    erosion = dip(240, 70, 1.0)
    _, obs = correr([0.0] * 36 + [erosion] * 60)
    assert tramos_en_alerta(obs) == {5}
    caidas = [o.drop_m for frame in obs for o in frame]
    assert max(caidas) == pytest.approx(1.0, rel=0.15)
    primera = next(i for i, frame in enumerate(obs) if frame)
    assert primera >= 36 + FPS  # exige al menos confirm_s sostenido


def test_erosion_breve_no_alcanza_a_confirmarse():
    # Medio segundo hundido: la ventana y la confirmacion la absorben.
    _, obs = correr([0.0] * 36 + [dip(240, 70, 1.0)] * 6 + [0.0] * 40)
    assert tramos_en_alerta(obs) == set()


def test_bajo_el_umbral_no_avisa():
    _, obs = correr([0.0] * 36 + [dip(240, 70, 0.3)] * 60)
    assert tramos_en_alerta(obs) == set()


def test_cabeceo_de_camara_con_horizonte_no_es_erosion():
    # La camara baja 12 px: cresta y horizonte se mueven juntos.
    desplazamiento = [min(12.0, max(0.0, (i - 30) * 0.5)) for i in range(100)]
    _, obs = correr(desplazamiento, horizontes=[HORIZONTE + d for d in desplazamiento])
    assert tramos_en_alerta(obs) == set()


def test_descenso_comun_a_todos_los_tramos_se_descarta():
    # Sin horizonte que lo explique, un descenso parejo de toda la cresta es la camara
    # (zoom, vibracion), no erosion: se resta el modo comun.
    _, obs = correr([0.0] * 36 + [10.0] * 60)
    assert tramos_en_alerta(obs) == set()


def test_sin_escala_metrica_se_abstiene():
    monitor, obs = correr([0.0] * 36 + [dip(240, 70, 1.0)] * 60, con_escala=False)
    assert tramos_en_alerta(obs) == set()
    assert not monitor.calibrated


def test_tramo_tan_ruidoso_como_el_umbral_se_abstiene():
    monitor = BermErosionMonitor(FPS)
    rng = np.random.default_rng(3)
    erosion = dip(240, 70, 1.0)
    for i in range(110):
        monitor.observe_camera_height(ALTURA_CAMARA)
        cresta, base = perfil(erosion if i >= 36 else 0.0, semilla=i)
        cresta[240:310] += rng.normal(0, 15, 70).astype(np.float32)  # ese tramo tiembla 15 px
        assert monitor.update(i, i / FPS, 0, cresta, base, HORIZONTE) == []


def test_la_alerta_se_retira_cuando_el_pretil_se_recupera():
    erosion = dip(240, 70, 1.0)
    _, obs = correr([0.0] * 36 + [erosion] * 48 + [0.0] * 72)
    activos = [bool(frame) for frame in obs]
    assert any(activos[36:84])
    assert not any(activos[-12:])


def test_reset_descarta_la_referencia():
    monitor, _ = correr([0.0] * 36)
    assert monitor.calibrated
    monitor.reset()
    assert not monitor.calibrated


def test_frames_sin_pretil_no_rompen_nada():
    monitor = BermErosionMonitor(FPS)
    assert monitor.update(0, 0.0, 0, None, None, HORIZONTE) == []


def test_columnas_tapadas_no_mueven_la_mediana_del_tramo():
    # Columnas que entran y salen de la medicion sobre una cresta inclinada: la mediana
    # del tramo cambiaria aunque el pretil este quieto (ADR 0008). Columna contra columna
    # no cambia.
    monitor = BermErosionMonitor(FPS)
    x = np.arange(ANCHO)
    for i in range(140):
        monitor.observe_camera_height(ALTURA_CAMARA)
        cresta = (CRESTA + 0.4 * x).astype(np.float32)  # 20 px de pendiente por tramo
        if i > 40 and (i // 6) % 2:
            cresta[250:285] = np.nan  # se tapa media mitad del tramo 5, la de arriba
        base = np.full(ANCHO, BASE, dtype=np.float32)
        assert monitor.update(i, i / FPS, 0, cresta, base, HORIZONTE) == []


def test_secuencia_con_ruido_del_material_detecta_y_no_inventa():
    """Un caso del benchmark (jitter 2 px, cobertura 0.6, oclusion, cabeceo)."""

    def incidentes(spec: ErosionSpec) -> list[dict[str, object]]:
        monitor = BermErosionMonitor(spec.fps)
        constructor = ErosionIncidentBuilder(spec.fps)
        for i, f in enumerate(crest_sequence(spec, seed=0)):
            if f.camera_height_m is not None:
                monitor.observe_camera_height(f.camera_height_m)
            for o in monitor.update(i, i / spec.fps, 0, f.crest_y_px, f.base_y_px, f.horizon_y_px):
                constructor.add(o)
        return constructor.rows()

    con = incidentes(ErosionSpec(jitter_px=2.0, camera_drift_px=8.0, erosion_m=1.0))
    assert con and all(300 - 60 < int(str(f["x_from_px"])) < 380 for f in con)
    assert incidentes(ErosionSpec(jitter_px=2.0, camera_drift_px=8.0, duration_s=30.0)) == []


# --- Incidentes --------------------------------------------------------------------


def obs(frame: int, tramo: int = 5, caida: float = 0.8, toma: int = 0) -> ErosionObservation:
    return ErosionObservation(
        frame=frame,
        timestamp_s=frame / FPS,
        shot=toma,
        segment=tramo,
        x_from_px=tramo * 50,
        x_to_px=tramo * 50 + 50,
        drop_m=caida,
        drop_px=caida * PX_POR_M,
        crest_y_px=CRESTA + caida * PX_POR_M,
        baseline_y_px=CRESTA,
    )


def test_incidentes_agrupan_toleran_huecos_y_no_cruzan_tomas():
    constructor = ErosionIncidentBuilder(FPS, max_gap_s=1.0)
    for f in range(10, 20):
        constructor.add(obs(f, caida=0.6 + 0.02 * f))
    for f in range(25, 30):  # hueco de 5 frames < 12: mismo incidente
        constructor.add(obs(f, caida=0.7))
    for f in range(60, 64):  # hueco largo: incidente nuevo
        constructor.add(obs(f))
    for f in range(64, 66):  # otra toma: incidente nuevo aunque sea el mismo tramo
        constructor.add(obs(f, toma=1))
    filas = constructor.rows()
    assert [(f["start_frame"], f["end_frame"]) for f in filas] == [(10, 29), (60, 63), (64, 65)]
    assert filas[0]["alert_frames"] == 15
    assert filas[0]["max_drop_m"] == pytest.approx(0.98)
    assert filas[0]["worst_frame"] == 19


def test_el_peor_instante_se_avisa_para_capturarlo():
    constructor = ErosionIncidentBuilder(FPS)
    assert constructor.add(obs(0, caida=0.6)) == (0, 5, 0)
    assert constructor.add(obs(1, caida=0.5)) is None
    assert constructor.add(obs(2, caida=0.9)) == (0, 5, 0)
    assert erosion_key(constructor.rows()[0]) == (0, 5, 0)


def test_observaciones_fuera_de_orden_fallan():
    constructor = ErosionIncidentBuilder(FPS)
    constructor.add(obs(5))
    with pytest.raises(ValueError, match="orden"):
        constructor.add(obs(3))


# --- De punta a punta, con el segmentador real ---------------------------------------


def test_segmentador_y_alerta_ven_una_erosion_sembrada_en_la_imagen():
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from bermguard.benchmark.synthetic import SceneSpec, make_scene
    from bermguard.vision.berm.classical import ClassicalBermSegmenter

    spec = SceneSpec(tracks=0)
    segmentador = ClassicalBermSegmenter()
    monitor = BermErosionMonitor(FPS)
    hundimiento = erosion_offset(spec.width, 400, 110, 1.0)
    tramos = set()
    for i in range(110):
        profundidad = 18.0 * float(np.clip((i - 40) / 12, 0.0, 1.0))  # ~1.8 m al final
        escena = make_scene(spec, seed=i, crest_offset_px=hundimiento * profundidad)
        pixeles = segmentador.segment(escena.image)
        assert pixeles is not None
        monitor.observe_camera_height(ALTURA_CAMARA)
        for o in monitor.update(i, i / FPS, 0, pixeles.crest_y_px, pixeles.base_y_px, HORIZONTE):
            tramos.add(o.segment)
    # 640 px en 12 tramos de ~53 px: la erosion (400-510) cae en los tramos 7 a 9.
    assert tramos and tramos <= {7, 8, 9}
