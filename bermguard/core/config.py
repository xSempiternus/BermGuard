"""Configuración del pipeline, cargada desde YAML y validada.

Ningún umbral vive en el código. Todo lo que un evaluador podría querer ajustar
—confianza del detector, umbrales de proximidad, cortes de luminancia— está en
``configs/`` y llega hasta acá validado por pydantic.

La validación importa más de lo que parece en un entregable que se ejecuta sin
supervisión: un YAML con una clave mal escrita fallaría en silencio con un valor
por defecto inesperado, y el error aparecería veinte minutos después como un
resultado raro en vez de como un mensaje claro al arrancar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bermguard.core.exceptions import ConfigError


class _Base(BaseModel):
    """Base común: prohíbe claves desconocidas.

    Sin ``extra="forbid"``, un ``confidance: 0.5`` mal escrito se ignoraría y el
    pipeline correría con el valor por defecto sin avisar.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class DetectorConfig(_Base):
    weights: Path = Path("weights/yolo11s.pt")
    confidence: float = Field(0.25, ge=0.0, le=1.0)
    iou: float = Field(0.45, ge=0.0, le=1.0)
    image_size: int = Field(640, ge=32, le=4096)
    half_precision: bool = True
    class_confidence: dict[str, float] = Field(default_factory=dict)
    """Umbral propio por clase (``{"bulldozer": 0.05}``); el resto usa ``confidence``.
    Con clases desbalanceadas, la minoritaria sale con confianzas sistemáticamente más
    bajas y un umbral global la borra (ADR 0009)."""


class LightingConfig(_Base):
    night_max: float = Field(70.0, ge=0.0, le=255.0)
    day_min: float = Field(110.0, ge=0.0, le=255.0)


class ShotConfig(_Base):
    luma_delta: float = Field(20.0, gt=0.0, le=255.0)
    """Salto de luminancia media entre frames consecutivos que marca un corte.

    Calibrado sobre el material de muestra: las transiciones graduales se mueven
    unas pocas unidades por frame, mientras que los cortes duros superan 20.
    """

    min_length: int = Field(6, ge=1)
    """Frames mínimos de una toma. Evita que un destello o un frame corrupto
    generen una toma espuria y disparen un reinicio de estado innecesario."""


class TrackerConfig(_Base):
    high_confidence: float = Field(0.45, ge=0.0, le=1.0)
    min_hits: int = Field(3, ge=1)
    """Detecciones necesarias para confirmar un track.

    Es el filtro de falsos positivos: el detector tiene precision 0.297, y un falso
    positivo aislado no persiste entre frames. Exigir persistencia lo descarta sin
    tocar el umbral de confianza, que es lo unico que la clase minoritaria no puede
    permitirse (ver docs/resultados.md)."""

    max_age: int = Field(8, ge=1)
    iou_high: float = Field(0.30, ge=0.0, le=1.0)
    iou_low: float = Field(0.15, ge=0.0, le=1.0)
    duplicate_containment: float = Field(0.60, ge=0.0, le=1.0)
    """Contencion por encima de la cual una deteccion nueva se considera duplicada.

    Se mide como interseccion sobre el area menor y no como IoU: dos cajas
    desplazadas sobre el mismo camion tienen IoU moderado y contencion alta.
    Suprime las entidades fantasma que produce un detector con precision 0.297."""
    velocity_smoothing: float = Field(0.5, gt=0.0, le=1.0)


class ProximityConfig(_Base):
    caution_m: float = Field(20.0, gt=0.0)
    critical_m: float = Field(10.0, gt=0.0)
    frames_to_escalate: int = Field(3, ge=1)
    horizontal_fov_deg: float = Field(60.0, gt=10.0, lt=170.0)
    """Campo de visión horizontal asumido de la cámara, en grados.

    Es el supuesto más débil de toda la cadena métrica: no hay calibración ni
    metadatos de montaje, y de este valor depende la focal y por tanto la escala de
    profundidad. Vive en la configuración precisamente porque es una suposición y no
    una medición, y su sensibilidad se documenta en el reporte."""

    frames_to_deescalate: int = Field(10, ge=1)
    """Histéresis asimétrica: escalar rápido es seguro, desescalar lento también.
    Sin esto el color parpadea cuando la distancia oscila en torno al umbral."""

    incident_max_gap_s: float = Field(1.0, ge=0.0)
    """Hueco máximo, en segundos, que no cierra un incidente en ``incidents.csv``.
    Absorbe pérdidas breves del tracker sin partir un acercamiento en varios."""


class BermConfig(_Base):
    analysis_scale: float = Field(1.0, gt=0.0, le=1.0)
    """Resolución a la que se segmenta el pretil, como fracción del frame. Los
    parámetros en píxeles del segmentador se escalan en la misma proporción, de modo
    que 0.5 busca la misma estructura física con cuatro veces menos celdas (ADR 0010)."""


class BermErosionConfig(_Base):
    """Alerta de pretil que se erosiona (ADR 0011)."""

    enabled: bool = True
    drop_m: float = Field(0.5, gt=0.0)
    """Pérdida de altura que dispara la alerta, en metros. Fijada de antemano en un tercio
    del mínimo normativo de 1.5 m, no ajustada sobre ningún resultado."""

    segments: int = Field(12, ge=4)
    """Tramos en que se divide la cresta a lo ancho. La erosión se compara entre tramos
    para separarla del movimiento de cámara, que mueve a todos a la vez."""

    baseline_s: float = Field(2.0, gt=0.0)
    """Mediciones de cada columna, en segundos, que fijan su referencia en la toma."""

    window_s: float = Field(2.0, gt=0.0)
    """Ventana de la mediana temporal del descenso. El pretil se erosiona en segundos, no
    en un frame: suavizar dos segundos cuesta poca latencia y quita mucho ruido."""

    confirm_s: float = Field(1.0, gt=0.0)
    clear_fraction: float = Field(0.5, gt=0.0, lt=1.0)
    clear_s: float = Field(2.0, gt=0.0)
    """Histéresis asimétrica, como en la proximidad: escalar tras ``confirm_s`` sobre el
    umbral, retirar sólo tras ``clear_s`` bajo ``clear_fraction`` del umbral."""

    min_valid_fraction: float = Field(0.3, gt=0.0, le=1.0)
    noise_multiple: float = Field(1.5, ge=0.0)
    """El descenso debe superar este múltiplo del ruido propio del tramo. Elegido como
    el menor sin falsas alarmas en las semillas de ajuste (ADR 0011)."""

    incident_max_gap_s: float = Field(1.0, ge=0.0)


class OutputConfig(_Base):
    fourcc: str = Field("mp4v", min_length=4, max_length=4)
    draw_hud: bool = True


class PipelineConfig(_Base):
    """Configuración completa de un método."""

    method: int = Field(..., ge=1)
    name: str
    description: str = ""

    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    lighting: LightingConfig = LightingConfig()
    shots: ShotConfig = ShotConfig()
    proximity: ProximityConfig = ProximityConfig()
    berm: BermConfig = BermConfig()
    berm_erosion: BermErosionConfig = BermErosionConfig()
    output: OutputConfig = OutputConfig()

    def model_post_init(self, _context: Any) -> None:
        if self.lighting.night_max >= self.lighting.day_min:
            raise ValueError(
                f"lighting.night_max ({self.lighting.night_max}) debe ser menor que "
                f"lighting.day_min ({self.lighting.day_min})"
            )
        if self.tracker.iou_low > self.tracker.iou_high:
            raise ValueError(
                f"tracker.iou_low ({self.tracker.iou_low}) no puede exceder "
                f"tracker.iou_high ({self.tracker.iou_high}): la segunda ronda de "
                f"asociacion debe ser mas permisiva, no menos"
            )
        if self.proximity.critical_m >= self.proximity.caution_m:
            raise ValueError(
                f"proximity.critical_m ({self.proximity.critical_m}) debe ser menor "
                f"que proximity.caution_m ({self.proximity.caution_m})"
            )


def load_config(path: Path) -> PipelineConfig:
    """Carga y valida un archivo de configuración.

    Raises:
        ConfigError: Si el archivo no existe, no es YAML válido, o su contenido
            no satisface el esquema.
    """
    if not path.exists():
        raise ConfigError(f"No existe el archivo de configuracion: {path}")

    try:
        crudo = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML invalido en {path}: {exc}") from exc

    if not isinstance(crudo, dict):
        raise ConfigError(f"{path} debe contener un mapeo en su raiz")

    try:
        return PipelineConfig(**crudo)
    except ValidationError as exc:
        raise ConfigError(f"Configuracion invalida en {path}:\n{exc}") from exc


def config_for_method(method: int, configs_dir: Path = Path("configs")) -> PipelineConfig:
    """Resuelve la configuración de un método por convención de nombre."""
    ruta = configs_dir / f"method_{method}.yaml"
    config = load_config(ruta)
    if config.method != method:
        raise ConfigError(
            f"{ruta} declara method={config.method} pero se solicito el metodo {method}"
        )
    return config


DeviceOption = Literal["auto", "cuda", "cpu"]
