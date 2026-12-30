"""Alerta de erosión del pretil: la cresta que baja respecto de sí misma.

BermGuard mide el pretil en cada frame, pero un supervisor no necesita la serie: necesita
saber **cuándo y dónde el pretil perdió altura**, que es el riesgo de que un CAEX caiga
por el borde. Este módulo convierte el perfil de la cresta en ese aviso.

## Por qué la señal es el descenso de la cresta y no la altura

La altura absoluta del pretil no tiene un valor verdadero contra el cual compararla
(README, «Límites»): su mediana es 0.41 m contra 1.5–2 m de la normativa. Parte de esa
brecha está en la base, que el segmentador ubica donde cae el gradiente bajo la cresta;
a escala gruesa ese punto queda a una distancia de la cresta que depende del suavizado
más que del pretil. Una alerta construida sobre la extensión base–cresta heredaría ese
sesgo y podría no ver una erosión real.

La cresta, en cambio, está bien medida (jitter por columna de 0.6 a 5.7 px en el
material), y dentro de una toma la cámara está fija y la rasante no se mueve. Entonces,
si la cresta de un tramo baja Δy píxeles respecto de su propia posición al inicio de la
toma, el pretil perdió altura en ese tramo. Es una diferencia en la misma columna de la
misma imagen: no arrastra el error de escala ni el de la base.

## De píxeles a metros

Un objeto a profundidad ``Z`` sobre el suelo proyecta a la fila ``y`` con
``y − y_h = f·h/Z``. Una pérdida de altura ``ΔH`` a esa profundidad mueve la cresta
``Δy = f·ΔH/Z``, así que ``ΔH = Δy · h / (y − y_h)``: la focal se cancela y sólo hacen
falta la altura de cámara ``h`` y el horizonte. Dentro de una toma ``h`` es una propiedad
de la cámara, constante, así que se toma la mediana de las anclas de CAEX de toda la
toma y no la de un frame. El error de escala (±30 %, ``analytics/geometry.py``) pasa al
valor en metros, pero no a si la cresta bajó.

## Lo que no es erosión

- **La cámara que se mueve.** Si la cámara cabecea, la cresta baja en todos los tramos a
  la vez. Se resta la mediana del descenso entre tramos (rechazo de modo común): la
  erosión es local, el movimiento de cámara es global. El costo declarado es que una
  erosión que abarque más de la mitad de los tramos a la vez queda absorbida.
- **El ruido de la medición.** Cada tramo se resume con la mediana de sus columnas y
  luego con la mediana de una ventana corta de frames. El aviso exige que el descenso se
  sostenga ``confirm_s`` y se retira sólo tras ``clear_s`` por debajo de la mitad del
  umbral: la misma histéresis asimétrica que la proximidad (``analytics/proximity.py``).
- **Lo que no se ve.** Un tramo tapado por una máquina o sin cresta medida no avanza ni
  retrocede su estado: sin medición no se afirma que bajó ni que se recuperó.

Ver ``docs/adr/0011-alerta-de-erosion-del-pretil.md``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bermguard.core.types import FloatArray

_Serie = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ErosionObservation:
    """Un tramo del pretil en alerta de erosión, en un frame."""

    frame: int
    timestamp_s: float
    shot: int
    segment: int
    """Índice del tramo, de 0 a ``segments - 1``, de izquierda a derecha."""
    x_from_px: int
    x_to_px: int
    """Columnas del tramo, ``x_to_px`` exclusiva."""
    drop_m: float
    """Pérdida de altura estimada respecto del inicio de la toma, en metros."""
    drop_px: float
    """El mismo descenso en píxeles, ya sin el movimiento común de la cámara."""
    crest_y_px: float
    """Fila actual de la cresta en el tramo (mediana), para marcar la captura."""
    baseline_y_px: float
    """Fila de la cresta en el tramo al inicio de la toma."""


class BermErosionMonitor:
    """Sigue la cresta por tramos dentro de cada toma y avisa cuando baja.

    El orquestador llama :meth:`update` una vez por frame, :meth:`observe_camera_height`
    cuando el frame tuvo ancla métrica y :meth:`reset` en cada corte de toma.
    """

    def __init__(
        self,
        fps: float,
        *,
        segments: int = 12,
        baseline_s: float = 2.0,
        window_s: float = 2.0,
        drop_m: float = 0.5,
        confirm_s: float = 1.0,
        clear_fraction: float = 0.5,
        clear_s: float = 2.0,
        min_valid_fraction: float = 0.3,
        min_segments: int = 4,
        noise_multiple: float = 1.5,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps debe ser positivo, no {fps}")
        if segments < min_segments:
            raise ValueError(f"segments ({segments}) no puede ser menor que {min_segments}")
        self._segmentos = segments
        self._frames_base = max(1, round(baseline_s * fps))
        self._ventana = max(1, round(window_s * fps))
        self._umbral_m = drop_m
        self._umbral_retiro_m = clear_fraction * drop_m
        self._frames_confirmar = max(1, round(confirm_s * fps))
        self._frames_retirar = max(1, round(clear_s * fps))
        self._min_validas = min_valid_fraction
        self._min_segmentos = min_segments
        self._multiplo_ruido = noise_multiple
        self.reset()

    # --- Ciclo de vida ----------------------------------------------------------

    def reset(self) -> None:
        """Descarta la referencia y las alertas. Se llama en cada corte (ADR 0003).

        Tras un corte la cámara está en otro lugar: la cresta de referencia de la toma
        anterior no describe el pretil de esta.
        """
        self._ancho = 0
        self._bordes: npt.NDArray[np.int64] | None = None
        self._muestras: _Serie = np.empty((0, 0))
        self._muestras_profundidad: _Serie = np.empty((0, 0))
        self._llenas: npt.NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._referencia: _Serie = np.empty(0)
        self._fila_profundidad: _Serie = np.empty(0)
        self._ruido_px: _Serie = np.full(self._segmentos, np.nan)
        self._profundidad_tramo: _Serie = np.full(self._segmentos, np.nan)
        self._ventana_descenso: deque[_Serie] = deque(maxlen=self._ventana)
        self._alturas_camara: list[float] = []
        self._en_alerta = np.zeros(self._segmentos, dtype=bool)
        self._confirmando = np.zeros(self._segmentos, dtype=np.int64)
        self._retirando = np.zeros(self._segmentos, dtype=np.int64)
        self.last_drop_m: _Serie = np.full(self._segmentos, np.nan)

    def observe_camera_height(self, camera_height_m: float) -> None:
        """Registra la altura de cámara que implicó el ancla métrica de este frame."""
        if np.isfinite(camera_height_m) and camera_height_m > 0:
            self._alturas_camara.append(float(camera_height_m))

    @property
    def calibrated(self) -> bool:
        """Si la toma ya tiene referencia en algún tramo y escala métrica."""
        return bool(np.isfinite(self._ruido_px).any()) and bool(self._alturas_camara)

    # --- Contrato ---------------------------------------------------------------

    def update(
        self,
        frame: int,
        timestamp_s: float,
        shot: int,
        crest_y_px: FloatArray | None,
        base_y_px: FloatArray | None,
        horizon_y_px: float,
    ) -> list[ErosionObservation]:
        """Incorpora un frame y devuelve los tramos que están en alerta.

        Args:
            frame: Índice del frame.
            timestamp_s: Instante del frame.
            shot: Toma a la que pertenece.
            crest_y_px: Cresta por columna, ``NaN`` sin medición; ``None`` si el
                segmentador no produjo pretil en este frame.
            base_y_px: Base por columna. Sólo se usa como fila de profundidad para
                pasar a metros; si falta se usa la cresta.
            horizon_y_px: Fila del horizonte en este frame.

        Returns:
            Una observación por tramo en alerta y con descenso medido en este frame.
        """
        if crest_y_px is None:
            self._ventana_descenso.append(np.full(self._segmentos, np.nan))
            return []
        self._preparar(crest_y_px.size)

        # La cresta se mide desde el horizonte: si la cámara cabecea, ambos se mueven
        # juntos y la diferencia queda quieta. Sin esto, dos columnas que fijaron su
        # referencia en momentos distintos del cabeceo discreparían sin erosión.
        cresta = np.asarray(crest_y_px, dtype=np.float64) - horizon_y_px
        base = (
            np.asarray(base_y_px, dtype=np.float64) - horizon_y_px
            if base_y_px is not None
            else np.full_like(cresta, np.nan)
        )
        self._acumular_referencia(cresta, base)

        # Columna contra columna, y recién después la mediana del tramo. La mediana de
        # la cresta del tramo se mueve cuando cambia qué columnas están medidas, aunque
        # el pretil esté quieto (la misma trampa que el jitter, ADR 0008).
        por_columna = cresta - self._referencia
        self._ventana_descenso.append(self._descenso_local(self._por_tramo(por_columna)))
        descenso_px = _mediana_con_quorum(np.stack(self._ventana_descenso), quorum=0.25)
        metros = self._a_metros(descenso_px)
        self.last_drop_m = metros
        self._avanzar_histeresis(metros, descenso_px)

        assert self._bordes is not None
        # Se informa mientras el tramo siga en alerta y su descenso no haya vuelto bajo
        # la mitad del umbral: la histéresis sostiene el estado, pero un incidente cuya
        # "peor caída" fuera negativa no le diría nada a un supervisor.
        visibles = self._en_alerta & np.isfinite(metros) & (metros >= self._umbral_retiro_m)
        observaciones = []
        for tramo in np.flatnonzero(visibles):
            desde, hasta = int(self._bordes[tramo]), int(self._bordes[tramo + 1])
            referencia = float(np.nanmedian(self._referencia[desde:hasta])) + horizon_y_px
            observaciones.append(
                ErosionObservation(
                    frame=frame,
                    timestamp_s=timestamp_s,
                    shot=shot,
                    segment=int(tramo),
                    x_from_px=desde,
                    x_to_px=hasta,
                    drop_m=float(metros[tramo]),
                    drop_px=float(descenso_px[tramo]),
                    crest_y_px=referencia + float(descenso_px[tramo]),
                    baseline_y_px=referencia,
                )
            )
        return observaciones

    # --- Etapas -----------------------------------------------------------------

    def _preparar(self, ancho: int) -> None:
        """Dimensiona el estado por columna al ancho del perfil, una vez por toma."""
        if ancho == self._ancho:
            return
        self._ancho = ancho
        self._bordes = np.linspace(0, ancho, self._segmentos + 1).round().astype(np.int64)
        self._muestras = np.full((self._frames_base, ancho), np.nan)
        self._muestras_profundidad = np.full((self._frames_base, ancho), np.nan)
        self._llenas = np.zeros(ancho, dtype=np.int64)
        self._referencia = np.full(ancho, np.nan)
        self._fila_profundidad = np.full(ancho, np.nan)

    def _por_tramo(self, por_columna: _Serie) -> _Serie:
        """Mediana de cada tramo, o ``NaN`` si tiene pocas columnas medidas."""
        assert self._bordes is not None
        salida = np.full(self._segmentos, np.nan)
        for i in range(self._segmentos):
            tramo = por_columna[self._bordes[i] : self._bordes[i + 1]]
            finitos = tramo[np.isfinite(tramo)]
            if tramo.size and finitos.size >= self._min_validas * tramo.size:
                salida[i] = float(np.median(finitos))
        return salida

    def _acumular_referencia(self, cresta: _Serie, base: _Serie) -> None:
        """Fija la referencia de cada columna con sus primeras mediciones de la toma.

        Cada columna junta sus propias ``baseline_s`` de mediciones válidas y su
        referencia es la mediana de ellas, no la primera: un frame ruidoso fijaría una
        cresta falsa para toda la toma. Que sea por columna y no una ventana común al
        inicio de la toma importa porque la cobertura es parcial (0.5 a 0.7 en el
        material): con una ventana común, una columna tapada esos segundos quedaría sin
        referencia toda la toma.
        """
        pendientes = np.isnan(self._referencia) & np.isfinite(cresta)
        if not pendientes.any():
            return
        columnas = np.flatnonzero(pendientes)
        filas = self._llenas[columnas]
        self._muestras[filas, columnas] = cresta[columnas]
        profundidad = np.where(np.isfinite(base), base, cresta)
        self._muestras_profundidad[filas, columnas] = profundidad[columnas]
        self._llenas[columnas] += 1

        completas = columnas[self._llenas[columnas] >= self._frames_base]
        if completas.size == 0:
            return
        self._referencia[completas] = np.median(self._muestras[:, completas], axis=0)
        self._fila_profundidad[completas] = np.median(
            self._muestras_profundidad[:, completas], axis=0
        )
        self._actualizar_tramos()

    def _actualizar_tramos(self) -> None:
        """Ruido y profundidad de cada tramo, con las columnas que ya tienen referencia.

        El ruido es la dispersión robusta (MAD escalada a sigma) de la propia cresta
        mientras se fijaba la referencia: lo que tiembla la medición en ese tramo.
        """
        assert self._bordes is not None
        listas = np.isfinite(self._referencia)
        desvio = 1.4826 * np.median(np.abs(self._muestras - self._referencia[None, :]), axis=0)
        for i in range(self._segmentos):
            tramo = slice(self._bordes[i], self._bordes[i + 1])
            ancho = self._bordes[i + 1] - self._bordes[i]
            if listas[tramo].sum() < self._min_validas * ancho:
                continue
            self._ruido_px[i] = float(np.median(desvio[tramo][listas[tramo]]))
            self._profundidad_tramo[i] = float(
                np.median(self._fila_profundidad[tramo][listas[tramo]])
            )

    def _descenso_local(self, descenso: _Serie) -> _Serie:
        """Resta el descenso común a todos los tramos: eso es la cámara, no el pretil."""
        medidos = np.isfinite(descenso)
        if medidos.sum() < self._min_segmentos:
            # Con pocos tramos la mediana no separa el movimiento de cámara de la
            # erosión. Abstenerse es mejor que avisar sobre un modo común mal estimado.
            return np.full_like(descenso, np.nan)
        return descenso - float(np.median(descenso[medidos]))

    def _a_metros(self, descenso_px: _Serie) -> _Serie:
        """``ΔH = Δy · h / (y − y_h)``, con ``h`` la mediana de la toma."""
        if not self._alturas_camara:
            return np.full_like(descenso_px, np.nan)
        altura = float(np.median(self._alturas_camara))
        bajo_horizonte = self._profundidad_tramo
        valido = np.isfinite(bajo_horizonte) & (bajo_horizonte > 1.0)
        return np.where(
            valido, descenso_px * altura / np.where(valido, bajo_horizonte, 1.0), np.nan
        )

    def _avanzar_histeresis(self, metros: _Serie, descenso_px: _Serie) -> None:
        """Escala tras ``confirm_s`` sobre el umbral; retira tras ``clear_s`` bajo la mitad.

        Un tramo sin medición en este frame no avanza ni reinicia sus contadores.
        """
        medido = np.isfinite(metros)
        # Ademas del umbral en metros, el descenso debe superar el ruido propio del
        # tramo: con una cresta que tiembla tanto como el umbral, un aviso no
        # distinguiria erosion de ruido, y abstenerse es lo honesto.
        piso = np.where(np.isfinite(self._ruido_px), self._multiplo_ruido * self._ruido_px, np.inf)
        supera = medido & (metros >= self._umbral_m) & (descenso_px >= piso)
        bajo = medido & (metros < self._umbral_retiro_m)

        esperando = ~self._en_alerta
        self._confirmando = np.where(
            esperando & supera,
            self._confirmando + 1,
            np.where(esperando & medido, 0, self._confirmando),
        )
        sube = esperando & (self._confirmando >= self._frames_confirmar)

        self._retirando = np.where(
            self._en_alerta & bajo,
            self._retirando + 1,
            np.where(self._en_alerta & medido, 0, self._retirando),
        )
        baja = self._en_alerta & (self._retirando >= self._frames_retirar)

        self._en_alerta = (self._en_alerta | sube) & ~baja
        self._confirmando[sube | baja] = 0
        self._retirando[sube | baja] = 0


# --- Incidentes -------------------------------------------------------------------

ErosionKey = tuple[int, int, int]
"""Identidad de un incidente de erosión en construcción: ``(toma, tramo, frame de inicio)``."""


@dataclass(slots=True)
class _Abierto:
    inicio: ErosionObservation
    fin: ErosionObservation
    peor: ErosionObservation
    frames: int = 1

    @property
    def clave(self) -> ErosionKey:
        return (self.inicio.shot, self.inicio.segment, self.inicio.frame)


class ErosionIncidentBuilder:
    """Agrupa los frames en alerta de cada tramo en incidentes, en línea.

    Igual que :class:`~bermguard.analytics.incidents.IncidentBuilder`: tolera huecos
    cortos (el tramo queda tapado por una máquina un momento), nunca cruza un corte de
    toma y avisa cuándo una observación pasa a ser el peor instante, para capturar la
    foto con el frame anotado aún en memoria. El peor instante es el de mayor descenso.
    """

    def __init__(self, fps: float, max_gap_s: float = 1.0) -> None:
        if fps <= 0:
            raise ValueError(f"fps debe ser positivo, no {fps}")
        self._fps = fps
        self._max_gap_frames = max(0, round(max_gap_s * fps))
        self._abiertos: dict[tuple[int, int], _Abierto] = {}
        self._cerrados: list[_Abierto] = []

    def add(self, obs: ErosionObservation) -> ErosionKey | None:
        """Incorpora una observación; devuelve la clave si es el nuevo peor instante."""
        llave = (obs.shot, obs.segment)
        abierto = self._abiertos.get(llave)
        if abierto is not None:
            if obs.frame < abierto.fin.frame:
                raise ValueError(
                    f"El tramo {obs.segment} retrocedió del frame {abierto.fin.frame} "
                    f"al {obs.frame}: las observaciones deben llegar en orden"
                )
            if obs.frame - abierto.fin.frame - 1 <= self._max_gap_frames:
                abierto.fin = obs
                abierto.frames += 1
                if obs.drop_m > abierto.peor.drop_m:
                    abierto.peor = obs
                    return abierto.clave
                return None
            self._cerrados.append(abierto)
        nuevo = _Abierto(obs, obs, obs)
        self._abiertos[llave] = nuevo
        return nuevo.clave

    def rows(self) -> list[dict[str, object]]:
        """Filas para ``berm_incidents.csv``, ordenadas por inicio, numeradas desde 1."""
        todos = [*self._cerrados, *self._abiertos.values()]
        todos.sort(key=lambda i: (i.inicio.frame, i.inicio.segment))
        return [_fila(n, incidente, self._fps) for n, incidente in enumerate(todos, 1)]


def erosion_key(row: Mapping[str, object]) -> ErosionKey:
    """La clave de construcción de una fila ya numerada, para cruzarla con la captura."""
    return (int(str(row["shot"])), int(str(row["segment"])), int(str(row["start_frame"])))


def _fila(numero: int, incidente: _Abierto, fps: float) -> dict[str, object]:
    inicio, fin, peor = incidente.inicio, incidente.fin, incidente.peor
    return {
        "incident_id": numero,
        "shot": inicio.shot,
        "segment": inicio.segment,
        "x_from_px": inicio.x_from_px,
        "x_to_px": inicio.x_to_px,
        "start_frame": inicio.frame,
        "end_frame": fin.frame,
        "start_s": round(inicio.timestamp_s, 3),
        "end_s": round(fin.timestamp_s, 3),
        "duration_s": round((fin.frame - inicio.frame + 1) / fps, 3),
        "alert_frames": incidente.frames,
        "worst_frame": peor.frame,
        "worst_s": round(peor.timestamp_s, 3),
        "max_drop_m": round(peor.drop_m, 2),
        "max_drop_px": round(peor.drop_px, 1),
    }


def _mediana_con_quorum(pila: _Serie, quorum: float) -> _Serie:
    """Mediana por columna de ``pila`` ignorando ``NaN``, si hay al menos ``quorum`` válidos."""
    validos = np.isfinite(pila)
    suficientes = validos.sum(axis=0) >= max(1, quorum * pila.shape[0])
    salida = np.full(pila.shape[1], np.nan)
    if suficientes.any():
        salida[suficientes] = np.nanmedian(pila[:, suficientes], axis=0)
    return salida


__all__ = [
    "BermErosionMonitor",
    "ErosionIncidentBuilder",
    "ErosionKey",
    "ErosionObservation",
    "erosion_key",
]
