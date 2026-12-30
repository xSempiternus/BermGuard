"""Coordinación del pipeline: el único módulo que conoce el orden de las etapas.

Recibe las implementaciones ya construidas —no las construye— y depende sólo de
los `Protocol` de ``core.interfaces``. Esa inversión de dependencias es lo que
permite que agregar un método nuevo se resuelva en la factory sin tocar una línea
de acá, y lo que hace que la lógica del bucle sea testeable con dobles de prueba,
sin GPU, sin modelo y sin video.

Las etapas opcionales se declaran como tales. Durante el desarrollo el pipeline
corre extremo a extremo con sólo un detector, y las etapas ausentes producen
ausencia de dato en lugar de un valor inventado.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import cv2

from bermguard.analytics.berm_erosion import (
    BermErosionMonitor,
    ErosionIncidentBuilder,
    ErosionKey,
    ErosionObservation,
)
from bermguard.analytics.geometry import estimate_horizon, world_positions
from bermguard.analytics.height import median_height
from bermguard.analytics.incident_report import (
    berm_snapshot_label,
    encode_snapshot,
    snapshot_label,
    write_berm_snapshots,
    write_incident_report,
)
from bermguard.analytics.incidents import (
    IncidentBuilder,
    IncidentKey,
    TrackObservation,
    nearest_by_track,
)
from bermguard.analytics.plots import (
    VideoSeries,
    distance_rows,
    plot_berm_height,
    plot_spatial_and_distances,
)
from bermguard.core.config import PipelineConfig
from bermguard.core.device import describe_runtime
from bermguard.core.interfaces import (
    IBermSegmenter,
    IDetector,
    IHeightEstimator,
    IPreprocessor,
    IProximityAnalyzer,
    ITracker,
)
from bermguard.core.types import (
    BBox,
    Detection,
    FloatArray,
    FrameResult,
    ImageBGR,
    LightingCondition,
    RiskLevel,
)
from bermguard.io.artifacts import (
    ResolutionInfo,
    TimingInfo,
    VideoMetadata,
    code_version,
    write_csv,
    write_json,
)
from bermguard.io.video_reader import VideoReader
from bermguard.io.video_writer import VideoWriter
from bermguard.pipeline.osd import OsdRenderer
from bermguard.vision.lighting import LightingThresholds, classify_luma
from bermguard.vision.shots import ShotDetector

logger = logging.getLogger(__name__)

_ORDEN_RIESGO: dict[RiskLevel, int] = {
    RiskLevel.SAFE: 0,
    RiskLevel.CAUTION: 1,
    RiskLevel.CRITICAL: 2,
}


class Orchestrator:
    """Ejecuta el pipeline completo sobre un video."""

    def __init__(
        self,
        config: PipelineConfig,
        detector: IDetector,
        device: str,
        preprocessor: IPreprocessor | None = None,
        tracker: ITracker | None = None,
        berm_segmenter: IBermSegmenter | None = None,
        height_estimator: IHeightEstimator | None = None,
        proximity: IProximityAnalyzer | None = None,
    ) -> None:
        self._config = config
        self._detector = detector
        self._device = device
        self._preprocessor = preprocessor
        self._tracker = tracker
        self._berm_segmenter = berm_segmenter
        self._height_estimator = height_estimator
        self._proximity = proximity

        self._osd = OsdRenderer(draw_hud=config.output.draw_hud)
        self._umbrales_luz = LightingThresholds(
            night_max=config.lighting.night_max, day_min=config.lighting.day_min
        )

    def process_video(
        self, video: Path, output_dir: Path, max_frames: int | None = None
    ) -> VideoMetadata:
        """Procesa un video y escribe sus artefactos en ``output_dir``.

        Args:
            video: Archivo de entrada.
            output_dir: Subdirectorio propio de este video y método.
            max_frames: Tope opcional de frames, para iteración rápida.

        Returns:
            Los metadatos del procesamiento, ya escritos en disco.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        detector_de_tomas = ShotDetector(
            luma_delta=self._config.shots.luma_delta,
            min_length=self._config.shots.min_length,
        )

        latencias_por_etapa: defaultdict[str, float] = defaultdict(float)
        latencias_frame: list[float] = []
        conteo_luz: Counter[LightingCondition] = Counter()
        riesgo_previo: dict[int, RiskLevel] = {}
        alertas = 0
        coberturas: list[float] = []
        frames_sin_pretil = 0
        crestas_por_toma: list[list[float]] = [[]]
        cresta_previa: FloatArray | None = None
        saltos_por_columna: list[float] = []
        filas_perfil: list[dict[str, object]] = []
        filas_eventos: list[dict[str, object]] = []
        capturas: dict[IncidentKey, bytes] = {}
        capturas_pretil: dict[ErosionKey, bytes] = {}
        erosion_evaluada = False
        avisos: list[str] = []
        series = VideoSeries()

        inicio = time.perf_counter()

        with VideoReader(video) as reader:
            info = reader.info
            incidentes = IncidentBuilder(info.fps, self._config.proximity.incident_max_gap_s)
            erosion = self._monitor_erosion(info.fps)
            incidentes_pretil = ErosionIncidentBuilder(
                info.fps, self._config.berm_erosion.incident_max_gap_s
            )
            salida = output_dir / f"{video.stem}_osd.mp4"
            with VideoWriter(
                salida, info.fps, info.resolution, self._config.output.fourcc
            ) as writer:
                for index, timestamp, frame in reader.frames(max_frames=max_frames):
                    t_frame = time.perf_counter()
                    etapas: dict[str, float] = {}

                    with _cronometro(etapas, "shot"):
                        toma_nueva = detector_de_tomas.update(frame)
                        if toma_nueva and index > 0:
                            self._reiniciar_estado()
                            if erosion is not None:
                                erosion.reset()
                            riesgo_previo.clear()
                            # El jitter se acumula por toma: un corte produce un
                            # salto enorme que no es error de medicion sino cambio
                            # de camara, y mezclarlo falsearia la metrica.
                            crestas_por_toma.append([])
                            cresta_previa = None

                    with _cronometro(etapas, "lighting"):
                        # El gris se calcula una vez y sirve a dos consumidores: la
                        # clasificacion luminica y la estimacion del horizonte. Ambos
                        # dependen de la misma senal, y compartirla evita que
                        # discrepen sobre donde empieza el terreno.
                        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        luz = classify_luma(float(gris.mean()), self._umbrales_luz)
                        horizonte = estimate_horizon(gris)
                    conteo_luz[luz] += 1

                    with _cronometro(etapas, "preprocess"):
                        analizado = (
                            self._preprocessor.apply(frame)
                            if self._preprocessor is not None
                            else frame
                        )

                    with _cronometro(etapas, "detect"):
                        detecciones = self._detector.detect(analizado)

                    with _cronometro(etapas, "track"):
                        if self._tracker is not None:
                            detecciones = self._tracker.update(detecciones, index)

                    with _cronometro(etapas, "berm"):
                        pixeles = (
                            self._berm_segmenter.segment(analizado, detecciones)
                            if self._berm_segmenter is not None
                            else None
                        )

                    with _cronometro(etapas, "height"):
                        if self._height_estimator is not None:
                            observar = getattr(self._height_estimator, "observe_frame", None)
                            if observar is not None:
                                observar(horizonte, info.width)
                        perfil = (
                            self._height_estimator.estimate(pixeles, detecciones, index)
                            if self._height_estimator is not None and pixeles is not None
                            else None
                        )

                    with _cronometro(etapas, "erosion"):
                        erosiones: list[ErosionObservation] = []
                        if erosion is not None:
                            modelo_altura = getattr(self._height_estimator, "model", None)
                            # Solo cuenta el ancla de este frame: ``perfil`` es None
                            # cuando no la hubo, aunque el modelo guarde la anterior.
                            if perfil is not None and modelo_altura is not None:
                                erosion.observe_camera_height(modelo_altura.camera_height_m)
                            erosiones = erosion.update(
                                index,
                                timestamp,
                                detector_de_tomas.shot_index,
                                pixeles.crest_y_px if pixeles is not None else None,
                                pixeles.base_y_px if pixeles is not None else None,
                                horizonte,
                            )
                            erosion_evaluada = erosion_evaluada or erosion.calibrated

                    with _cronometro(etapas, "proximity"):
                        riesgos = (
                            dict(
                                self._proximity.evaluate(detecciones, index, horizonte, info.width)
                            )
                            if self._proximity is not None
                            else {}
                        )
                        distancias = getattr(self._proximity, "last_distances", {})
                        distancia_minima = min(distancias.values()) if distancias else None

                    alertas += self._contar_escaladas(riesgos, riesgo_previo)

                    modelo = getattr(self._proximity, "model", None)
                    if modelo is not None:
                        series.record_positions(world_positions(list(detecciones), modelo), riesgos)
                    series.record_distances(distancias)
                    series.record_frame(
                        timestamp,
                        detector_de_tomas.shot_index,
                        median_height(perfil) if perfil is not None else None,
                        float(_nanmediana(perfil.height_m_lo)) if perfil is not None else None,
                        float(_nanmediana(perfil.height_m_hi)) if perfil is not None else None,
                    )

                    if self._berm_segmenter is not None:
                        if pixeles is None:
                            frames_sin_pretil += 1
                            cresta_previa = None
                        else:
                            coberturas.append(pixeles.coverage)
                            crestas_por_toma[-1].append(_nanmediana(pixeles.crest_y_px))
                            salto = _salto_por_columna(cresta_previa, pixeles.crest_y_px)
                            if salto is not None:
                                saltos_por_columna.append(salto)
                            cresta_previa = pixeles.crest_y_px

                    resultado = FrameResult(
                        index=index,
                        timestamp_s=timestamp,
                        detections=detecciones,
                        berm_pixels=pixeles,
                        berm=perfil,
                        risk_by_track=riesgos,
                        lighting=luz,
                        stage_latency_ms=etapas,
                        eroded_segments=tuple(
                            (o.x_from_px, o.x_to_px, o.drop_m) for o in erosiones
                        ),
                    )

                    with _cronometro(etapas, "render"):
                        anotado = self._osd.render(frame, resultado)
                    writer.write(anotado)

                    filas_perfil.append(
                        self._fila_perfil(resultado, detector_de_tomas.shot_index, distancia_minima)
                    )
                    filas_eventos.extend(
                        self._filas_eventos(resultado, detector_de_tomas.shot_index)
                    )
                    with _cronometro(etapas, "incidents"):
                        self._capturar_incidentes(
                            incidentes,
                            capturas,
                            resultado,
                            anotado,
                            detector_de_tomas.shot_index,
                            distancias,
                        )
                        self._capturar_erosion(
                            incidentes_pretil, capturas_pretil, erosiones, anotado
                        )

                    for etapa, ms in etapas.items():
                        latencias_por_etapa[etapa] += ms
                    latencias_frame.append((time.perf_counter() - t_frame) * 1000.0)

                frames = writer.frames_written

        transcurrido = time.perf_counter() - inicio
        if frames == 0:
            raise RuntimeError(f"No se escribio ningun frame para {video}")

        esperados = info.frame_count if max_frames is None else min(info.frame_count, max_frames)
        if esperados > 0 and frames < 0.95 * esperados:
            # El conteo del contenedor es una pista, pero quedarse muy por debajo no es
            # ruido del contenedor: es una decodificacion que se corto. Paso con poca
            # memoria: el video termino a los 2 frames y la corrida parecia valida.
            mensaje = (
                f"Se decodificaron {frames} de {esperados} frames declarados; "
                "el video pudo cortarse por un error de lectura."
            )
            logger.warning("%s: %s", video.name, mensaje)
            avisos.append(mensaje)

        if self._tracker is None:
            avisos.append(
                "Sin tracker: las detecciones no tienen identidad persistente y el "
                "conteo de alertas no es representativo."
            )
        if self._berm_segmenter is None:
            avisos.append("Sin segmentador de pretil: no hay medicion de altura.")
        elif erosion is not None and not erosion_evaluada:
            avisos.append(
                "La alerta de erosion del pretil no pudo evaluarse: ninguna toma tuvo a la "
                "vez referencia de la cresta y escala metrica."
            )

        metadatos = VideoMetadata(
            video=video.name,
            method=self._config.method,
            method_name=self._config.name,
            frames_processed=frames,
            resolution=ResolutionInfo(
                source=info.resolution,
                analyzed=(self._config.detector.image_size,) * 2,
                output=info.resolution,
            ),
            timing=TimingInfo(
                average_fps=frames / transcurrido,
                ms_per_frame=sum(latencias_frame) / frames,
                ms_per_frame_p95=_percentil(latencias_frame, 95),
                stage_ms={k: v / frames for k, v in sorted(latencias_por_etapa.items())},
                total_seconds=transcurrido,
            ),
            proximity_alerts=alertas,
            shots_detected=detector_de_tomas.shot_index + 1,
            lighting_distribution={
                condicion.value: conteo_luz[condicion] / frames for condicion in LightingCondition
            },
            berm_coverage_mean=(sum(coberturas) / len(coberturas) if coberturas else None),
            berm_dropout_rate=(
                frames_sin_pretil / frames if self._berm_segmenter is not None else None
            ),
            berm_crest_jitter_px=_jitter_por_toma(crestas_por_toma),
            berm_crest_jitter_col_px=(
                round(float(sum(saltos_por_columna) / len(saltos_por_columna)), 3)
                if saltos_por_columna
                else None
            ),
            runtime=describe_runtime(self._device),
            code_version=code_version(),
            warnings=avisos,
        )

        plot_berm_height(series, output_dir / "berm_height")
        plot_spatial_and_distances(series, output_dir / "vehicle_spatial")
        write_csv(distance_rows(series), output_dir / "distance_matrix.csv")

        write_json(metadatos, output_dir / "metadata.json")
        write_csv(filas_perfil, output_dir / "berm_profile.csv")
        write_csv(filas_eventos, output_dir / "proximity_events.csv")
        filas_pretil = (
            write_berm_snapshots(incidentes_pretil.rows(), capturas_pretil, output_dir)
            if erosion is not None
            else None
        )
        if filas_pretil is not None:
            write_csv(filas_pretil, output_dir / "berm_incidents.csv")
        write_csv(
            write_incident_report(
                incidentes.rows(), capturas, output_dir, video.name, berm_rows=filas_pretil
            ),
            output_dir / "incidents.csv",
        )

        logger.info(
            "%s: %d frames, %.1f fps, %d tomas, %d alertas",
            video.name,
            frames,
            metadatos.timing.average_fps,
            metadatos.shots_detected,
            alertas,
        )
        return metadatos

    # --- Auxiliares -----------------------------------------------------------

    def _monitor_erosion(self, fps: float) -> BermErosionMonitor | None:
        """La alerta de erosión, si hay pretil que seguir y está habilitada (ADR 0011)."""
        cfg = self._config.berm_erosion
        if self._berm_segmenter is None or not cfg.enabled:
            return None
        return BermErosionMonitor(
            fps,
            segments=cfg.segments,
            baseline_s=cfg.baseline_s,
            window_s=cfg.window_s,
            drop_m=cfg.drop_m,
            confirm_s=cfg.confirm_s,
            clear_fraction=cfg.clear_fraction,
            clear_s=cfg.clear_s,
            min_valid_fraction=cfg.min_valid_fraction,
            noise_multiple=cfg.noise_multiple,
        )

    @staticmethod
    def _capturar_erosion(
        incidentes: ErosionIncidentBuilder,
        capturas: dict[ErosionKey, bytes],
        erosiones: Sequence[ErosionObservation],
        anotado: ImageBGR,
    ) -> None:
        """Suma los tramos en alerta y guarda la foto si alguno llegó a su peor caída.

        El marco abarca el tramo a lo ancho y, en alto, desde la cresta de referencia
        hasta la actual: lo que el pretil perdió.
        """
        for obs in erosiones:
            clave = incidentes.add(obs)
            if clave is None:
                continue
            margen = max(8.0, 0.02 * anotado.shape[0])
            arriba = min(obs.baseline_y_px, obs.crest_y_px) - margen
            abajo = max(obs.baseline_y_px, obs.crest_y_px) + margen
            capturas[clave] = encode_snapshot(
                anotado,
                BBox(float(obs.x_from_px), arriba, float(obs.x_to_px - 1), abajo),
                berm_snapshot_label(obs.segment, obs.drop_m),
            )

    def _reiniciar_estado(self) -> None:
        """Descarta el estado temporal en cada corte de toma (ADR 0003)."""
        for componente in (
            self._tracker,
            self._berm_segmenter,
            self._height_estimator,
            self._proximity,
        ):
            if componente is not None:
                componente.reset()

    @staticmethod
    def _contar_escaladas(riesgos: dict[int, RiskLevel], previos: dict[int, RiskLevel]) -> int:
        """Cuenta transiciones hacia un nivel de riesgo mayor.

        Se cuentan eventos y no frames: un equipo que permanece diez segundos en
        zona crítica es una alerta, no doscientas. Contar frames haría la cifra
        proporcional a la tasa de muestreo e incomparable entre videos.
        """
        escaladas = 0
        for track_id, nivel in riesgos.items():
            anterior = previos.get(track_id, RiskLevel.SAFE)
            if _ORDEN_RIESGO[nivel] > _ORDEN_RIESGO[anterior]:
                escaladas += 1
            previos[track_id] = nivel
        return escaladas

    @staticmethod
    def _fila_perfil(
        resultado: FrameResult, toma: int, distancia_minima_m: float | None = None
    ) -> dict[str, object]:
        pixeles = resultado.berm_pixels
        perfil = resultado.berm
        # La geometria en pixeles y la interpretacion metrica se registran por
        # separado porque fallan por separado: puede haber pretil bien delineado
        # sin ninguna escala que lo convierta a metros.
        return {
            "frame": resultado.index,
            "timestamp_s": round(resultado.timestamp_s, 4),
            "shot": toma,
            "lighting": resultado.lighting.value,
            "detections": len(resultado.detections),
            "min_distance_m": round(distancia_minima_m, 2) if distancia_minima_m else "",
            "coverage": round(pixeles.coverage, 4) if pixeles else "",
            "berm_confidence": round(pixeles.confidence, 4) if pixeles else "",
            "crest_y_median": _mediana_sin_nan(pixeles.crest_y_px) if pixeles else "",
            "height_m_median": _mediana_sin_nan(perfil.height_m) if perfil else "",
            "height_ratio_median": _mediana_sin_nan(perfil.height_ratio) if perfil else "",
        }

    @staticmethod
    def _filas_eventos(resultado: FrameResult, toma: int) -> list[dict[str, object]]:
        return [
            {
                "frame": resultado.index,
                "timestamp_s": round(resultado.timestamp_s, 4),
                "shot": toma,
                "track_id": deteccion.track_id,
                "vehicle_class": deteccion.vehicle_class.value,
                "risk": resultado.risk_by_track[deteccion.track_id].value,
                "ground_x_px": round(deteccion.bbox.ground_point[0], 1),
                "ground_y_px": round(deteccion.bbox.ground_point[1], 1),
            }
            for deteccion in resultado.detections
            if deteccion.track_id in resultado.risk_by_track
        ]

    @classmethod
    def _capturar_incidentes(
        cls,
        incidentes: IncidentBuilder,
        capturas: dict[IncidentKey, bytes],
        resultado: FrameResult,
        anotado: ImageBGR,
        toma: int,
        distancias: Mapping[tuple[int, int], float],
    ) -> None:
        """Suma las observaciones del frame y guarda la foto si alguna es un nuevo peor.

        Se guarda el JPEG y no el frame: un frame 1080p pesa 6 MB en memoria y un video
        con decenas de incidentes los retendría todos hasta el final.
        """
        cajas = {d.track_id: d.bbox for d in resultado.detections}
        for obs in cls._observaciones(resultado, toma, distancias):
            clave = incidentes.add(obs)
            if clave is not None:
                capturas[clave] = encode_snapshot(
                    anotado,
                    cajas.get(obs.track_id),
                    snapshot_label(obs.vehicle_class, obs.track_id, obs.nearest_m),
                )

    @staticmethod
    def _observaciones(
        resultado: FrameResult,
        toma: int,
        distancias: Mapping[tuple[int, int], float],
    ) -> list[TrackObservation]:
        cercanos = nearest_by_track(distancias)
        return [
            TrackObservation(
                frame=resultado.index,
                timestamp_s=resultado.timestamp_s,
                shot=toma,
                track_id=deteccion.track_id,
                vehicle_class=deteccion.vehicle_class.value,
                risk=resultado.risk_by_track[deteccion.track_id],
                nearest_m=cercanos[deteccion.track_id][0]
                if deteccion.track_id in cercanos
                else None,
                nearest_track_id=cercanos[deteccion.track_id][1]
                if deteccion.track_id in cercanos
                else None,
            )
            for deteccion in resultado.detections
            if deteccion.track_id in resultado.risk_by_track
        ]


@contextmanager
def _cronometro(destino: dict[str, float], etapa: str) -> Iterator[None]:
    """Acumula en ``destino`` la duración del bloque, en milisegundos."""
    inicio = time.perf_counter()
    try:
        yield
    finally:
        destino[etapa] = destino.get(etapa, 0.0) + (time.perf_counter() - inicio) * 1000.0


def _jitter_por_toma(series_por_toma: list[list[float]]) -> float | None:
    """Jitter temporal de la cresta, agregado sobre todas las tomas.

    Se calcula por toma y se agrupan las diferencias, en lugar de calcularlo sobre la
    serie completa: un corte de escena introduce un salto de decenas de pixeles que
    no es ruido de medicion sino cambio de camara, y contarlo dominaria el resultado.
    """
    import numpy as np

    diferencias: list[float] = []
    for serie in series_por_toma:
        arreglo = np.asarray(serie, dtype=float)
        validos = arreglo[~np.isnan(arreglo)]
        if validos.size >= 2:
            diferencias.extend(np.abs(np.diff(validos)).tolist())
    return round(float(np.std(diferencias)), 3) if diferencias else None


def _salto_por_columna(previa: FloatArray | None, actual: FloatArray) -> float | None:
    """Mediana del cambio de la cresta columna a columna entre dos frames seguidos.

    Compara sólo las columnas medidas en ambos frames. La métrica anterior comparaba
    la mediana de cada frame, y esa mediana se mueve cuando cambia *qué* columnas son
    válidas aunque el pretil esté quieto: en una secuencia sintética que se mueve
    0.08 px por frame daba 2.2 px. Se exige que el 10 % de las columnas coincida para
    que la comparación describa el perfil y no un puñado de puntos.
    """
    import numpy as np

    if previa is None or previa.shape != actual.shape:
        return None
    ambas = np.isfinite(previa) & np.isfinite(actual)
    if ambas.sum() < 0.1 * actual.size:
        return None
    return float(np.median(np.abs(actual[ambas] - previa[ambas])))


def _nanmediana(serie: object) -> float:
    """Mediana ignorando NaN, o NaN si no hay ningun valor valido."""
    import numpy as np

    arreglo = np.asarray(serie, dtype=float)
    validos = arreglo[~np.isnan(arreglo)]
    return float(np.median(validos)) if validos.size else float("nan")


def _percentil(valores: Sequence[float], percentil: float) -> float:
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    indice = min(len(ordenados) - 1, int(len(ordenados) * percentil / 100.0))
    return ordenados[indice]


def _mediana_sin_nan(serie: object) -> float | str:
    import numpy as np

    arreglo = np.asarray(serie, dtype=float)
    validos = arreglo[~np.isnan(arreglo)]
    return round(float(np.median(validos)), 4) if validos.size else ""


__all__ = ["Orchestrator", "Detection"]
