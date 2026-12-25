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


IncidentKey = tuple[int, int, int]
"""Identidad de un incidente mientras se construye: ``(toma, equipo, frame de inicio)``.

El ``incident_id`` sólo existe al final, cuando se ordenan todos por inicio; esta clave
existe desde el primer frame y es la que permite asociarle datos durante el bucle,
como la captura del peor instante.
"""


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

    @property
    def clave(self) -> IncidentKey:
        return (self.shot, self.track_id, self.inicio.frame)


class IncidentBuilder:
    """Arma incidentes en línea, frame a frame, mientras el video se procesa.

    Es la misma agrupación que :func:`build_incidents`, pero sin esperar al final:
    :meth:`add` avisa cuándo una observación pasa a ser el peor instante de su
    incidente, que es justo el momento en que el frame anotado todavía está en
    memoria y se puede guardar. Recorrer el video una segunda vez para recuperarlo
    costaría otra decodificación completa y una imagen ya recomprimida.

    Las observaciones de cada equipo deben llegar en orden de frame, que es el orden
    natural del bucle. Entre equipos distintos el orden no importa.
    """

    def __init__(
        self,
        fps: float,
        max_gap_s: float = 1.0,
        level: RiskLevel = RiskLevel.CRITICAL,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps debe ser positivo, no {fps}")
        self._fps = fps
        self._max_gap_frames = max(0, round(max_gap_s * fps))
        self._orden = _ORDEN[level]
        self._abiertos: dict[tuple[int, int], _Abierto] = {}
        self._cerrados: list[_Abierto] = []

    def add(self, obs: TrackObservation) -> IncidentKey | None:
        """Incorpora una observación.

        Returns:
            La clave de su incidente si la observación es ahora su peor instante
            (incluye la primera de cada incidente), o ``None`` si no cambió nada que
            haya que capturar.
        """
        if _ORDEN[obs.risk] < self._orden:
            return None
        llave = (obs.shot, obs.track_id)
        abierto = self._abiertos.get(llave)
        if abierto is not None:
            if obs.frame < abierto.fin.frame:
                raise ValueError(
                    f"El equipo {obs.track_id} retrocedió del frame {abierto.fin.frame} "
                    f"al {obs.frame}: las observaciones deben llegar en orden"
                )
            if obs.frame - abierto.fin.frame - 1 <= self._max_gap_frames:
                abierto.fin = obs
                abierto.frames += 1
                if _es_peor(obs, abierto.peor):
                    abierto.peor = obs
                    return abierto.clave
                return None
            self._cerrados.append(abierto)
        nuevo = _Abierto(obs.shot, obs.track_id, obs.vehicle_class, obs, obs, obs)
        self._abiertos[llave] = nuevo
        return nuevo.clave

    def rows(self) -> list[dict[str, object]]:
        """Filas listas para CSV, ordenadas por inicio, con ``incident_id`` desde 1.

        No cierra nada: se puede llamar más de una vez.
        """
        todos = [*self._cerrados, *self._abiertos.values()]
        todos.sort(key=lambda i: (i.inicio.frame, i.track_id))
        return [_fila(numero, incidente, self._fps) for numero, incidente in enumerate(todos, 1)]


def incident_key(row: Mapping[str, object]) -> IncidentKey:
    """La clave de construcción de una fila ya numerada, para cruzarla con lo capturado."""
    return (int(str(row["shot"])), int(str(row["track_id"])), int(str(row["start_frame"])))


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
    constructor = IncidentBuilder(fps, max_gap_s, level)
    for obs in sorted(observations, key=lambda o: (o.frame, o.shot, o.track_id)):
        constructor.add(obs)
    return constructor.rows()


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


__all__ = [
    "IncidentBuilder",
    "IncidentKey",
    "TrackObservation",
    "build_incidents",
    "incident_key",
    "nearest_by_track",
    "observations_from_rows",
]
