"""Tests del resumen de incidentes (``incidents.csv``)."""

from __future__ import annotations

import pytest

from bermguard.analytics.incidents import (
    TrackObservation,
    build_incidents,
    nearest_by_track,
    observations_from_rows,
)
from bermguard.core.types import RiskLevel

FPS = 10.0
S, C, X = RiskLevel.SAFE, RiskLevel.CAUTION, RiskLevel.CRITICAL


def serie(
    niveles: list[RiskLevel],
    track: int = 1,
    shot: int = 0,
    desde: int = 0,
    distancias: list[float | None] | None = None,
) -> list[TrackObservation]:
    distancias = distancias or [None] * len(niveles)
    return [
        TrackObservation(
            frame=desde + i,
            timestamp_s=(desde + i) / FPS,
            shot=shot,
            track_id=track,
            vehicle_class="caex",
            risk=nivel,
            nearest_m=d,
            nearest_track_id=None if d is None else 9,
        )
        for i, (nivel, d) in enumerate(zip(niveles, distancias, strict=True))
    ]


def test_un_tramo_critico_es_un_incidente_con_su_duracion():
    filas = build_incidents(serie([S, S, X, X, X, X, S]), FPS)
    assert len(filas) == 1
    fila = filas[0]
    assert (fila["start_frame"], fila["end_frame"]) == (2, 5)
    assert fila["duration_s"] == 0.4
    assert fila["critical_frames"] == 4


def test_un_hueco_corto_no_parte_el_incidente():
    # 5 frames fuera de crítico a 10 fps = 0.5 s, bajo el umbral de 1 s.
    filas = build_incidents(serie([X, X] + [C] * 5 + [X, X]), FPS, max_gap_s=1.0)
    assert len(filas) == 1
    assert filas[0]["critical_frames"] == 4
    assert filas[0]["duration_s"] == 0.9


def test_un_hueco_largo_separa_incidentes():
    filas = build_incidents(serie([X, X] + [S] * 15 + [X]), FPS, max_gap_s=1.0)
    assert [f["incident_id"] for f in filas] == [1, 2]
    assert filas[1]["start_frame"] == 17


def test_un_track_perdido_brevemente_tambien_es_hueco():
    # El track desaparece (no hay observacion) entre los frames 3 y 6.
    obs = serie([X, X, X]) + serie([X, X], desde=7)
    assert len(build_incidents(obs, FPS, max_gap_s=0.5)) == 1
    assert len(build_incidents(obs, FPS, max_gap_s=0.2)) == 2


def test_no_cruza_cortes_de_toma_ni_mezcla_equipos():
    obs = serie([X, X], shot=0) + serie([X, X], shot=1, desde=2) + serie([X, X], track=2)
    filas = build_incidents(obs, FPS)
    assert len(filas) == 3
    assert {(f["shot"], f["track_id"]) for f in filas} == {(0, 1), (1, 1), (0, 2)}


def test_el_peor_instante_es_la_distancia_minima():
    filas = build_incidents(serie([X, X, X, X], distancias=[8.0, 4.5, None, 6.0]), FPS)
    fila = filas[0]
    assert fila["worst_frame"] == 1
    assert fila["min_distance_m"] == 4.5
    assert fila["nearest_track_id"] == 9


def test_sin_distancias_el_peor_es_el_primer_frame_y_sin_metros():
    fila = build_incidents(serie([X, X]), FPS)[0]
    assert fila["worst_frame"] == 0
    assert fila["min_distance_m"] == ""


def test_nivel_precaucion_incluye_ambos_y_el_peor_es_el_critico():
    obs = serie([C, C, X, C], distancias=[3.0, 15.0, 9.0, 12.0])
    assert build_incidents(obs, FPS) != []
    fila = build_incidents(obs, FPS, level=RiskLevel.CAUTION)[0]
    assert (fila["start_frame"], fila["end_frame"]) == (0, 3)
    # Un frame en precaución con menor distancia (ruido) no desplaza al crítico.
    assert fila["worst_frame"] == 2


def test_sin_criticos_no_hay_incidentes():
    assert build_incidents(serie([S, C, C, S]), FPS) == []


def test_ids_ordenados_por_inicio():
    obs = serie([S, S, S, X], track=1) + serie([X, S, S, S], track=2)
    filas = build_incidents(obs, FPS)
    assert [(f["incident_id"], f["track_id"]) for f in filas] == [(1, 2), (2, 1)]


def test_fps_invalido():
    with pytest.raises(ValueError, match="fps"):
        build_incidents([], 0.0)


def test_vecino_mas_cercano_por_equipo():
    cercanos = nearest_by_track({(1, 2): 12.0, (1, 3): 7.0, (2, 3): 30.0})
    assert cercanos == {1: (7.0, 3), 2: (12.0, 1), 3: (7.0, 1)}


def test_reconstruye_desde_proximity_events():
    filas = [
        {
            "frame": "4",
            "timestamp_s": "0.4",
            "shot": "0",
            "track_id": "3",
            "vehicle_class": "caex",
            "risk": "critical",
            "ground_x_px": "1",
            "ground_y_px": "2",
        },
        {
            "frame": "5",
            "timestamp_s": "0.5",
            "shot": "0",
            "track_id": "3",
            "vehicle_class": "caex",
            "risk": "critical",
            "ground_x_px": "1",
            "ground_y_px": "2",
        },
    ]
    incidentes = build_incidents(observations_from_rows(filas), FPS)
    assert len(incidentes) == 1
    assert incidentes[0]["duration_s"] == 0.2
