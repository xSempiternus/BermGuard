"""Escenas sintéticas con la cresta del pretil conocida.

El material no trae el perfil real del pretil, así que sobre él sólo se puede
medir estabilidad. Una escena sintética invierte el problema: la cresta se dibuja
en una fila conocida y el error de cada método se puede medir en píxeles.

La escena reproduce los tres hechos medidos en ``docs/analisis_material.md`` que
hacen difícil el problema, no una imagen realista:

1. **Contraste bajo en la cresta**: un escalón suave de brillo, de pocos niveles.
2. **Huellas de neumático en el primer plano**: tramos horizontales cortos, con
   más contraste que la cresta, a filas aleatorias bajo el pretil.
3. **Ruido de textura** sobre toda la imagen.

Con el ruido y las huellas como parámetros, el benchmark recorre la dificultad y
muestra dónde se rompe cada método. No reemplaza al ground truth del material
real: mide la formulación en condiciones controladas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bermguard.core.types import FloatArray, ImageBGR


@dataclass(frozen=True, slots=True)
class SceneSpec:
    """Parámetros de una escena sintética."""

    height: int = 360
    width: int = 640
    crest_row: float = 170.0
    """Fila media de la cresta."""
    crest_amplitude: float = 12.0
    """Amplitud de la ondulación de la cresta, en píxeles."""
    crest_contrast: float = 18.0
    """Salto de brillo en la cresta, en niveles de gris (de 255)."""
    noise_sigma: float = 8.0
    """Desviación estándar del ruido de textura."""
    tracks: int = 6
    """Cantidad de huellas de neumático en el primer plano."""
    track_contrast: float = 30.0
    """Salto de brillo de cada huella. Por encima del de la cresta, como en el material."""


@dataclass(frozen=True, slots=True)
class Scene:
    """Una escena y su verdad de terreno."""

    image: ImageBGR
    crest_y_px: FloatArray
    """Fila verdadera de la cresta por columna."""


def make_scene(
    spec: SceneSpec,
    seed: int = 0,
    phase: float = 0.0,
    crest_offset_px: FloatArray | None = None,
) -> Scene:
    """Genera una escena con la cresta en una posición conocida.

    Args:
        spec: Parámetros de la escena.
        seed: Semilla del ruido y de las huellas. La misma semilla da la misma escena.
        phase: Fase de la ondulación de la cresta. Variarla entre frames simula una
            secuencia en la que el pretil se mueve poco, para medir jitter.
        crest_offset_px: Desplazamiento de la cresta por columna, positivo hacia abajo.
            Simula un pretil que pierde altura en un tramo (ver :func:`erosion_offset`).
    """
    rng = np.random.default_rng(seed)
    alto, ancho = spec.height, spec.width
    x = np.arange(ancho, dtype=np.float32)
    cresta = (
        spec.crest_row
        + spec.crest_amplitude * np.sin(2 * np.pi * x / ancho * 1.5 + phase)
        + 0.4 * spec.crest_amplitude * np.sin(2 * np.pi * x / ancho * 4.0 + 1.3)
    ).astype(np.float32)
    if crest_offset_px is not None:
        cresta = (cresta + crest_offset_px).astype(np.float32)

    filas = np.arange(alto, dtype=np.float32)[:, None]

    # Fondo: terreno que se aclara levemente hacia el primer plano, y un escalón
    # en la cresta. El escalón es positivo hacia abajo, que es el signo que buscan
    # los segmentadores.
    imagen = 70.0 + 0.08 * filas + np.zeros((alto, ancho), dtype=np.float32)
    imagen = imagen + spec.crest_contrast * (filas > cresta[None, :])

    # Huellas: tramos cortos y horizontales bajo la cresta, más contrastados que ella.
    for _ in range(spec.tracks):
        fila = int(rng.uniform(cresta.max() + 25, alto * 0.78))
        largo = int(rng.uniform(ancho * 0.10, ancho * 0.30))
        inicio = int(rng.uniform(0, ancho - largo))
        grosor = int(rng.integers(3, 7))
        imagen[fila : fila + grosor, inicio : inicio + largo] += spec.track_contrast

    imagen = imagen + rng.normal(0.0, spec.noise_sigma, size=imagen.shape)
    gris = np.clip(imagen, 0, 255).astype(np.uint8)
    return Scene(image=np.repeat(gris[:, :, None], 3, axis=2), crest_y_px=cresta)


def crest_error_px(estimated: FloatArray, truth: FloatArray) -> dict[str, float]:
    """Error de una cresta estimada contra la verdadera, sólo en columnas medidas.

    Returns:
        ``mae`` y ``p95`` del error absoluto en píxeles, ``within_5`` (fracción de
        columnas a 5 px o menos) y ``coverage`` (fracción de columnas medidas).
    """
    medidas = np.isfinite(estimated)
    if not medidas.any():
        return {"mae": float("nan"), "p95": float("nan"), "within_5": 0.0, "coverage": 0.0}
    error = np.abs(estimated[medidas] - truth[medidas])
    return {
        "mae": float(error.mean()),
        "p95": float(np.percentile(error, 95)),
        # Las columnas sin medición cuentan como fallo: un método que se abstiene en
        # todo lo difícil no debe salir con mejor exactitud que uno que lo intenta.
        "within_5": float((error <= 5.0).sum() / truth.size),
        "coverage": float(medidas.mean()),
    }


# --- Secuencias de la cresta con erosión sembrada ------------------------------------


def erosion_offset(width: int, from_px: int, width_px: int, depth_px: float) -> FloatArray:
    """Descenso de la cresta en un tramo, con bordes suaves de coseno.

    Un pretil erosionado no baja como un escalón: el material se desmorona hacia los
    lados. Los bordes suaves evitan que la prueba dependa de un salto que el
    suavizado del perfil borraría.
    """
    x = np.arange(width, dtype=np.float64)
    borde = max(1.0, min(12.0, width_px / 4))
    subida = np.clip((x - from_px) / borde, 0.0, 1.0)
    bajada = np.clip((from_px + width_px - x) / borde, 0.0, 1.0)
    forma = 0.5 - 0.5 * np.cos(np.pi * np.minimum(subida, bajada))
    descenso: FloatArray = (depth_px * forma).astype(np.float32)
    return descenso


@dataclass(frozen=True, slots=True)
class ErosionSpec:
    """Una secuencia de perfiles de cresta, como los entrega el segmentador.

    No genera imágenes: genera la salida del segmentador con el ruido medido en el
    material (``docs/resultados.md``, sección 2.3), para probar la lógica de la alerta
    con muchas semillas en segundos. La prueba de punta a punta sobre imágenes está en
    ``tests/test_berm_erosion.py``.
    """

    width: int = 640
    fps: float = 24.0
    duration_s: float = 12.0
    crest_row: float = 170.0
    crest_amplitude: float = 12.0
    base_offset_px: float = 8.0
    """La base que reporta el segmentador, unos píxeles bajo la cresta."""
    horizon_row: float = 60.0
    camera_height_m: float = 12.0
    camera_height_noise: float = 0.10
    """Dispersión relativa de la altura de cámara que implica cada ancla."""
    anchor_rate: float = 0.7
    """Fracción de frames con un CAEX que sirva de ancla métrica."""
    jitter_px: float = 2.0
    """Jitter por columna: mediana de ``|Δy|`` entre frames seguidos, como la métrica
    ``berm_crest_jitter_col_px``. El material mide entre 0.6 y 5.7 px."""
    coverage: float = 0.6
    """Fracción de columnas medidas. El material mide entre 0.5 y 0.7."""
    camera_drift_px: float = 0.0
    """Amplitud del cabeceo de la cámara: mueve la cresta entera arriba y abajo."""
    occlusion: bool = True
    """Una máquina de 100 px que cruza la imagen y tapa la cresta a su paso."""
    erosion_m: float = 0.0
    erosion_from_px: int = 300
    erosion_width_px: int = 80
    erosion_start_s: float = 5.0
    erosion_ramp_s: float = 2.0

    @property
    def px_per_m(self) -> float:
        """Píxeles por metro de altura a la profundidad del pretil (``(y − y_h) / h``)."""
        return (self.crest_row + self.base_offset_px - self.horizon_row) / self.camera_height_m


@dataclass(frozen=True, slots=True)
class CrestFrame:
    """Un frame de la secuencia: lo que el orquestador le pasaría a la alerta."""

    crest_y_px: FloatArray
    base_y_px: FloatArray
    horizon_y_px: float
    camera_height_m: float | None
    """Altura de cámara del ancla de este frame, o ``None`` si no hubo ancla."""


def crest_sequence(spec: ErosionSpec, seed: int = 0) -> list[CrestFrame]:
    """Genera la secuencia de perfiles de una toma, con o sin erosión sembrada."""
    rng = np.random.default_rng(seed)
    cuadros = round(spec.duration_s * spec.fps)
    ancho = spec.width
    x = np.arange(ancho, dtype=np.float64)
    fase = rng.uniform(0, 2 * np.pi)
    perfil = (
        spec.crest_row
        + spec.crest_amplitude * np.sin(2 * np.pi * x / ancho * 1.5 + fase)
        + 0.4 * spec.crest_amplitude * np.sin(2 * np.pi * x / ancho * 4.0 + 1.3)
    )

    ruido = _ruido_de_cresta(rng, cuadros, ancho, spec.jitter_px)
    forma = erosion_offset(ancho, spec.erosion_from_px, spec.erosion_width_px, 1.0)
    profundidad_px = spec.erosion_m * spec.px_per_m
    mascara = _huecos(rng, ancho, spec.coverage)

    secuencia = []
    for i in range(cuadros):
        t = i / spec.fps
        avance = np.clip((t - spec.erosion_start_s) / spec.erosion_ramp_s, 0.0, 1.0)
        cabeceo = spec.camera_drift_px * np.sin(2 * np.pi * t / 8.0)
        cresta = perfil + ruido[i] + cabeceo + profundidad_px * avance * forma
        base = perfil + cabeceo + spec.base_offset_px

        if rng.random() < 0.1:  # los huecos cambian cada tanto, no en cada frame
            mascara = _huecos(rng, ancho, spec.coverage)
        tapado = mascara.copy()
        if spec.occlusion:
            centro = -100 + (ancho + 200) * t / spec.duration_s
            tapado |= np.abs(x - centro) < 50
        cresta = np.where(tapado, np.nan, cresta)
        base = np.where(tapado, np.nan, base)

        ancla = None
        if rng.random() < spec.anchor_rate:
            ancla = spec.camera_height_m * (1 + rng.normal(0, spec.camera_height_noise))
        secuencia.append(
            CrestFrame(
                crest_y_px=cresta.astype(np.float32),
                base_y_px=base.astype(np.float32),
                horizon_y_px=spec.horizon_row + cabeceo + rng.normal(0, 1.0),
                camera_height_m=ancla,
            )
        )
    return secuencia


def _ruido_de_cresta(
    rng: np.random.Generator, cuadros: int, ancho: int, jitter_px: float
) -> npt.NDArray[np.float64]:
    """Ruido con la estructura que deja el segmentador, escalado al jitter pedido.

    El segmentador suaviza el perfil a lo ancho (Savitzky-Golay de 31 columnas) y en
    el tiempo (exponencial con peso 0.3), así que su ruido no es independiente entre
    columnas vecinas ni entre frames seguidos. Ruido blanco subestimaría lo difícil
    que es promediarlo.
    """
    blanco = rng.normal(0.0, 1.0, size=(cuadros, ancho))
    nucleo = np.ones(31) / 31
    espacial = np.apply_along_axis(lambda f: np.convolve(f, nucleo, mode="same"), 1, blanco)
    temporal = np.empty_like(espacial)
    temporal[0] = espacial[0]
    for i in range(1, cuadros):
        temporal[i] = 0.3 * espacial[i] + 0.7 * temporal[i - 1]
    actual = float(np.median(np.abs(np.diff(temporal, axis=0))))
    return temporal * (jitter_px / actual) if actual > 0 else temporal


def _huecos(rng: np.random.Generator, ancho: int, cobertura: float) -> npt.NDArray[np.bool_]:
    """Columnas sin medición en bloques contiguos, hasta dejar ``cobertura`` medida."""
    mascara = np.zeros(ancho, dtype=bool)
    while mascara.mean() < 1.0 - cobertura:
        largo = int(rng.uniform(20, 120))
        inicio = int(rng.uniform(0, ancho - largo))
        mascara[inicio : inicio + largo] = True
    return mascara
