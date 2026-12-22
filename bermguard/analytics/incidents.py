"""Resumen de incidentes: de una fila por frame a una fila por momento crítico.

``proximity_events.csv`` registra el nivel de riesgo de cada equipo en cada frame,
entre 370 y 1.075 filas por video en el material de muestra. Es la serie correcta
para rehacer un gráfico, pero no la que lee un supervisor: lo que necesita saber es
*cuántas veces* una máquina estuvo en zona crítica, *cuánto duró* cada vez y *cuál
fue el peor instante*.

Este módulo agrupa los frames en nivel crítico de cada equipo en incidentes: tramos
consecutivos que toleran huecos cortos. Los huecos existen por dos razones que no son
el fin del peligro: el tracker pierde la caja un par de frames (polvo, oclusión) o la
evaluación queda sin ancla métrica. Cortar ahí partiría un solo acercamiento en varios
incidentes y inflaría el conteo.

Un incidente nunca cruza un corte de toma: tras un corte el tracker reinicia sus
identidades (ADR 0003), así que el mismo ``track_id`` en dos tomas no es la misma
máquina.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from bermguard.core.types import RiskLevel


@dataclass(frozen=True, slots=True)
class TrackObservation:
    """Estado de un equipo en un frame, lo mínimo para armar incidentes."""

    frame: int
    timestamp_s: float
    shot: int
    track_id: int
    vehicle_class: str
    risk: RiskLevel
    nearest_m: float | None = None
    """Distancia al equipo más cercano, o ``None`` si el frame no tuvo escala métrica."""
    nearest_track_id: int | None = None


def nearest_by_track(
    distances: Mapping[tuple[int, int], float],
) -> dict[int, tuple[float, int]]:
    """Para cada equipo, la distancia a su vecino más cercano y quién es ese vecino."""
    cercanos: dict[int, tuple[float, int]] = {}
    for (a, b), distancia in distances.items():
        for propio, otro in ((a, b), (b, a)):
            actual = cercanos.get(propio)
            if actual is None or distancia < actual[0]:
                cercanos[propio] = (distancia, otro)
    return cercanos


@dataclass(slots=True)
class _Abierto:
    """Incidente en construcción para un (toma, equipo)."""

    shot: int
    track_id: int
    vehicle_class: str
    inicio: TrackObservation
    fin: TrackObservation
    peor: TrackObservation
    frames: int = 1


def build_incidents(
    observations: Iterable[TrackObservation],
    fps: float,
    max_gap_s: float = 1.0,
    level: RiskLevel = RiskLevel.CRITICAL,
) -> list[dict[str, object]]:
    """Agrupa las observaciones en nivel ``level`` o superior en incidentes.

    Args:
        observations: Observaciones por frame y equipo, en cualquier orden.
        fps: Cuadros por segundo del video, para la duración.
        max_gap_s: Hueco máximo, en segundos, que se tolera sin cerrar el incidente.
        level: Nivel mínimo que cuenta como incidente.

    Returns:
        Filas listas para CSV, ordenadas por inicio, con ``incident_id`` desde 1.
    """
    if fps <= 0:
        raise ValueError(f"fps debe ser positivo, no {fps}")

    orden = _ORDEN[level]
    max_gap_frames = max(0, round(max_gap_s * fps))
    relevantes = sorted(
        (o for o in observations if _ORDEN[o.risk] >= orden),
        key=lambda o: (o.shot, o.track_id, o.frame),
    )

    cerrados: list[_Abierto] = []
    abierto: _Abierto | None = None
    for obs in relevantes:
        continua = (
            abierto is not None
            and abierto.shot == obs.shot
            and abierto.track_id == obs.track_id
            and obs.frame - abierto.fin.frame - 1 <= max_gap_frames
        )
        if abierto is not None and continua:
            abierto.fin = obs
            abierto.frames += 1
            if _es_peor(obs, abierto.peor):
                abierto.peor = obs
            continue
        if abierto is not None:
            cerrados.append(abierto)
        abierto = _Abierto(obs.shot, obs.track_id, obs.vehicle_class, obs, obs, obs)
    if abierto is not None:
        cerrados.append(abierto)

    cerrados.sort(key=lambda i: (i.inicio.frame, i.track_id))
    return [_fila(numero, incidente, fps) for numero, incidente in enumerate(cerrados, 1)]


# --- Auxiliares -----------------------------------------------------------------

_ORDEN = {RiskLevel.SAFE: 0, RiskLevel.CAUTION: 1, RiskLevel.CRITICAL: 2}


def _es_peor(candidato: TrackObservation, actual: TrackObservation) -> bool:
    """El peor instante es el de mayor riesgo y, a igual riesgo, el de menor distancia.

    Un frame sin distancia nunca desplaza a uno con distancia: sin escala métrica no
    se puede afirmar que estuvo más cerca.
    """
    if _ORDEN[candidato.risk] != _ORDEN[actual.risk]:
        return _ORDEN[candidato.risk] > _ORDEN[actual.risk]
    if candidato.nearest_m is None:
        return False
    return actual.nearest_m is None or candidato.nearest_m < actual.nearest_m


def _fila(numero: int, incidente: _Abierto, fps: float) -> dict[str, object]:
    peor = incidente.peor
    return {
        "incident_id": numero,
        "shot": incidente.shot,
        "track_id": incidente.track_id,
        "vehicle_class": incidente.vehicle_class,
        "start_frame": incidente.inicio.frame,
        "end_frame": incidente.fin.frame,
        "start_s": round(incidente.inicio.timestamp_s, 3),
        "end_s": round(incidente.fin.timestamp_s, 3),
        # Se cuenta el último frame entero: un incidente de un solo frame dura 1/fps,
        # no cero.
        "duration_s": round((incidente.fin.frame - incidente.inicio.frame + 1) / fps, 3),
        "critical_frames": incidente.frames,
        "worst_frame": peor.frame,
        "worst_s": round(peor.timestamp_s, 3),
        "min_distance_m": round(peor.nearest_m, 2) if peor.nearest_m is not None else "",
        "nearest_track_id": peor.nearest_track_id if peor.nearest_track_id is not None else "",
    }


def observations_from_rows(rows: Sequence[Mapping[str, object]]) -> list[TrackObservation]:
    """Reconstruye observaciones desde filas de ``proximity_events.csv``.

    Sirve para recalcular incidentes de corridas ya hechas sin volver a procesar el
    video. Esas filas no traen distancias, así que el peor instante queda sin metros.
    """
    return [
        TrackObservation(
            frame=int(str(f["frame"])),
            timestamp_s=float(str(f["timestamp_s"])),
            shot=int(str(f["shot"])),
            track_id=int(str(f["track_id"])),
            vehicle_class=str(f["vehicle_class"]),
            risk=RiskLevel(str(f["risk"])),
        )
        for f in rows
    ]


__all__ = ["TrackObservation", "build_incidents", "nearest_by_track", "observations_from_rows"]
