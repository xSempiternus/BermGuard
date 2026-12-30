"""Reporte visual de incidentes: una foto del peor instante y una página para el supervisor.

``incidents.csv`` dice cuándo y cuánto, pero un supervisor de turno no abre un CSV ni
recorre un video de varios minutos para encontrar el segundo que importa. Este módulo
deja, por cada incidente, la captura del video anotado en su peor instante (la menor
distancia al equipo más cercano) y un ``incidents.html`` que se abre con doble clic, sin
servidor ni conexión: las imágenes van embebidas en la misma página, así que se puede
adjuntar a un correo tal cual.

Las capturas se toman durante el bucle, con el frame anotado aún en memoria (ver
:class:`~bermguard.analytics.incidents.IncidentBuilder`). Acá sólo se codifican y se
escriben. La generación del HTML es texto puro y no depende de OpenCV.
"""

from __future__ import annotations

import base64
import html
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from bermguard.analytics.berm_erosion import ErosionKey, erosion_key
from bermguard.analytics.incidents import IncidentKey, incident_key
from bermguard.core.types import BBox, ImageBGR

logger = logging.getLogger(__name__)

SNAPSHOT_DIR = "incidents"
"""Subdirectorio de las capturas, junto a ``incidents.csv``."""

REPORT_NAME = "incidents.html"

_COLOR_MARCO = (255, 255, 255)
_COLOR_FONDO = (30, 30, 200)


def encode_snapshot(frame: ImageBGR, bbox: BBox | None, label: str, quality: int = 85) -> bytes:
    """Marca el equipo del incidente sobre el frame anotado y lo codifica como JPEG.

    El OSD ya pinta todas las cajas; en un acercamiento hay al menos dos en rojo, así
    que el marco blanco y la etiqueta dicen cuál de ellas es la de este incidente.

    Args:
        frame: Frame ya anotado por el OSD. No se modifica.
        bbox: Caja del equipo en ese frame, o ``None`` para no marcar nada.
        label: Texto corto sobre la caja, p. ej. ``"CAEX #3 · 6.8 m"``.
        quality: Calidad JPEG, 0 a 100.
    """
    import cv2

    lienzo = frame.copy()
    if bbox is not None:
        alto = lienzo.shape[0]
        grosor = max(2, round(alto / 240))
        margen = grosor * 2
        x1, y1, x2, y2 = (round(v) for v in bbox.as_tuple())
        cv2.rectangle(
            lienzo, (x1 - margen, y1 - margen), (x2 + margen, y2 + margen), _COLOR_MARCO, grosor
        )
        escala = max(0.5, alto / 720.0)
        (ancho_txt, alto_txt), base = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor
        )
        # La etiqueta va bajo la caja: arriba ya está la del OSD.
        y_txt = min(lienzo.shape[0] - base - 2, y2 + margen + alto_txt + 2 * grosor)
        x_txt = max(0, min(lienzo.shape[1] - ancho_txt - 2 * grosor, x1 - margen))
        cv2.rectangle(
            lienzo,
            (x_txt, y_txt - alto_txt - grosor),
            (x_txt + ancho_txt + 2 * grosor, y_txt + base),
            _COLOR_FONDO,
            -1,
        )
        cv2.putText(
            lienzo,
            label,
            (x_txt + grosor, y_txt),
            cv2.FONT_HERSHEY_SIMPLEX,
            escala,
            _COLOR_MARCO,
            grosor,
            cv2.LINE_AA,
        )
    ok, datos = cv2.imencode(".jpg", lienzo, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("No se pudo codificar la captura del incidente como JPEG")
    return bytes(datos.tobytes())


def snapshot_label(vehicle_class: str, track_id: int, distance_m: float | None) -> str:
    """Etiqueta de la captura: equipo y, si hubo escala métrica, la distancia."""
    texto = f"{vehicle_class.upper()} #{track_id}"
    if distance_m is not None:
        texto += f" - {distance_m:.1f} m"
    return texto


def berm_snapshot_label(segment: int, drop_m: float) -> str:
    """Etiqueta de la captura de un tramo erosionado."""
    return f"PRETIL tramo {segment} - {drop_m:.1f} m"


def write_berm_snapshots(
    rows: Sequence[Mapping[str, object]],
    snapshots: Mapping[ErosionKey, bytes],
    output_dir: Path,
) -> list[dict[str, object]]:
    """Escribe las capturas de los incidentes de erosión; devuelve las filas con su ruta.

    Las filas resultantes son las de ``berm_incidents.csv`` y las que recibe
    :func:`write_incident_report` en ``berm_rows``.
    """
    filas: list[dict[str, object]] = []
    for fila in rows:
        jpeg = snapshots.get(erosion_key(fila))
        ruta = ""
        if jpeg is not None:
            relativa = Path(SNAPSHOT_DIR) / f"berm_incident_{int(str(fila['incident_id'])):03d}.jpg"
            destino = output_dir / relativa
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_bytes(jpeg)
            ruta = relativa.as_posix()
        filas.append({**fila, "snapshot": ruta})
    return filas


def write_incident_report(
    rows: Sequence[Mapping[str, object]],
    snapshots: Mapping[IncidentKey, bytes],
    output_dir: Path,
    video_name: str,
    berm_rows: Sequence[Mapping[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Escribe las capturas y ``incidents.html``; devuelve las filas con su captura.

    Args:
        rows: Filas de incidentes, ya numeradas (las de ``incidents.csv``).
        snapshots: JPEG del peor instante por clave de incidente. Un incidente sin
            captura queda en el reporte con el aviso, no se omite.
        output_dir: Directorio del video y método.
        video_name: Nombre del video, para el encabezado.
        berm_rows: Incidentes de erosión del pretil, ya con su captura escrita (ver
            :func:`write_berm_snapshots`). ``None`` si la alerta no se evaluó: entonces
            la página no tiene sección del pretil, en vez de decir que no hubo erosión.

    Returns:
        Las mismas filas con la columna ``snapshot``: ruta relativa a ``output_dir``,
        o vacía si no hubo captura.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    filas: list[dict[str, object]] = []
    tarjetas: list[str] = []
    for fila in rows:
        jpeg = snapshots.get(incident_key(fila))
        ruta = ""
        if jpeg is not None:
            relativa = Path(SNAPSHOT_DIR) / f"incident_{int(str(fila['incident_id'])):03d}.jpg"
            destino = output_dir / relativa
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_bytes(jpeg)
            ruta = relativa.as_posix()
        filas.append({**fila, "snapshot": ruta})
        tarjetas.append(_tarjeta(fila, jpeg))

    seccion_pretil = _seccion_pretil(berm_rows, output_dir) if berm_rows is not None else ""
    (output_dir / REPORT_NAME).write_text(
        _pagina(video_name, rows, tarjetas, seccion_pretil), encoding="utf-8"
    )
    logger.debug("Reporte de %d incidentes en %s", len(rows), output_dir / REPORT_NAME)
    return filas


# --- HTML ---------------------------------------------------------------------

_ESTILO = """
:root { color-scheme: light dark; --borde: #8884; --suave: #8888; --alerta: #d33; }
* { box-sizing: border-box; }
body { font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0;
       padding: 24px; max-width: 1280px; margin-inline: auto; }
header h1 { font-size: 22px; margin: 0 0 4px; }
header p { margin: 0; color: var(--suave); }
.resumen { display: flex; gap: 24px; margin: 16px 0 24px; flex-wrap: wrap; }
.resumen div { border: 1px solid var(--borde); border-radius: 8px; padding: 10px 16px; }
.resumen b { display: block; font-size: 22px; }
.grilla { display: grid; gap: 20px; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); }
article { border: 1px solid var(--borde); border-radius: 10px; overflow: hidden; }
article img { display: block; width: 100%; height: auto; }
.sin-foto { aspect-ratio: 16 / 9; display: grid; place-items: center; color: var(--suave); }
article h2 { font-size: 17px; margin: 12px 16px 6px; }
article h2 span { color: var(--alerta); }
dl { display: grid; grid-template-columns: auto 1fr; gap: 2px 14px; margin: 0 16px 14px; }
dt { color: var(--suave); }
dd { margin: 0; }
.vacio { padding: 40px; text-align: center; border: 1px dashed var(--borde); border-radius: 10px; }
section.pretil { margin-top: 36px; }
section.pretil h1 { font-size: 22px; margin: 0 0 4px; }
section.pretil > p { margin: 0 0 16px; color: var(--suave); }
"""


def _pagina(
    video: str, filas: Sequence[Mapping[str, object]], tarjetas: list[str], pretil: str = ""
) -> str:
    total_s = _tiempo_critico(filas)
    distancias = [float(str(f["min_distance_m"])) for f in filas if f["min_distance_m"] != ""]
    minima = f"{min(distancias):.1f} m" if distancias else "sin escala"
    equipos = len({(f["shot"], f["track_id"]) for f in filas})
    cuerpo = (
        f'<section class="grilla">{"".join(tarjetas)}</section>'
        if tarjetas
        else '<p class="vacio">Sin incidentes críticos en este video.</p>'
    )
    titulo = html.escape(video)
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Incidentes · {titulo}</title>
<style>{_ESTILO}</style>
</head>
<body>
<header>
<h1>Incidentes críticos de proximidad</h1>
<p>{titulo} · cada foto es el peor instante del incidente, con el equipo marcado en blanco</p>
</header>
<div class="resumen">
<div><b>{len(filas)}</b>incidentes</div>
<div><b>{equipos}</b>equipos involucrados</div>
<div><b>{total_s:.1f} s</b>en zona crítica</div>
<div><b>{minima}</b>distancia mínima</div>
</div>
{cuerpo}
{pretil}
</body>
</html>
"""


def _tiempo_critico(filas: Sequence[Mapping[str, object]]) -> float:
    """Segundos de video con al menos un equipo en zona crítica.

    No es la suma de duraciones: un acercamiento entre dos máquinas da un incidente
    para cada una, y sumarlos contaría dos veces el mismo tiempo.
    """
    tramos = sorted(
        (float(str(f["start_s"])), float(str(f["start_s"])) + float(str(f["duration_s"])))
        for f in filas
    )
    total = 0.0
    fin_previo = float("-inf")
    for inicio, fin in tramos:
        if fin <= fin_previo:
            continue
        total += fin - max(inicio, fin_previo)
        fin_previo = fin
    return total


def _tarjeta(fila: Mapping[str, object], jpeg: bytes | None) -> str:
    clase = html.escape(str(fila["vehicle_class"]).upper())
    equipo = html.escape(str(fila["track_id"]))
    distancia = fila["min_distance_m"]
    texto_distancia = f"{float(str(distancia)):.1f} m" if distancia != "" else "sin escala métrica"
    vecino = fila.get("nearest_track_id", "")
    texto_vecino = f"#{html.escape(str(vecino))}" if vecino != "" else "—"
    if jpeg is not None:
        datos = base64.b64encode(jpeg).decode("ascii")
        imagen = (
            f'<img src="data:image/jpeg;base64,{datos}" '
            f'alt="Incidente {html.escape(str(fila["incident_id"]))}, peor instante">'
        )
    else:
        imagen = '<div class="sin-foto">Sin captura</div>'
    return f"""<article>
{imagen}
<h2>Incidente {html.escape(str(fila["incident_id"]))} · {clase} #{equipo}
<span>{texto_distancia}</span></h2>
<dl>
<dt>Duración</dt><dd>{float(str(fila["duration_s"])):.1f} s \
({html.escape(str(fila["critical_frames"]))} frames críticos)</dd>
<dt>Desde – hasta</dt><dd>{_reloj(fila["start_s"])} – {_reloj(fila["end_s"])}</dd>
<dt>Peor instante</dt><dd>{_reloj(fila["worst_s"])} \
(frame {html.escape(str(fila["worst_frame"]))})</dd>
<dt>Equipo más cercano</dt><dd>{texto_vecino}</dd>
<dt>Toma</dt><dd>{html.escape(str(fila["shot"]))}</dd>
</dl>
</article>"""


def _seccion_pretil(filas: Sequence[Mapping[str, object]], output_dir: Path) -> str:
    """Sección de la página con los tramos del pretil que perdieron altura."""
    tarjetas = []
    for fila in filas:
        ruta = str(fila.get("snapshot", ""))
        archivo = output_dir / ruta if ruta else None
        jpeg = archivo.read_bytes() if archivo is not None and archivo.is_file() else None
        tarjetas.append(_tarjeta_pretil(fila, jpeg))
    cuerpo = (
        f'<div class="grilla">{"".join(tarjetas)}</div>'
        if tarjetas
        else '<p class="vacio">Sin erosión del pretil detectada en este video.</p>'
    )
    return f"""<section class="pretil">
<h1>Pretil que se erosiona</h1>
<p>Tramos donde la cresta bajó respecto de su propia posición al inicio de la toma. \
La caída en metros arrastra el error de escala (±30 %); que la cresta bajó, no.</p>
{cuerpo}
</section>"""


def _tarjeta_pretil(fila: Mapping[str, object], jpeg: bytes | None) -> str:
    numero = html.escape(str(fila["incident_id"]))
    if jpeg is not None:
        datos = base64.b64encode(jpeg).decode("ascii")
        imagen = (
            f'<img src="data:image/jpeg;base64,{datos}" '
            f'alt="Erosión del pretil {numero}, peor instante">'
        )
    else:
        imagen = '<div class="sin-foto">Sin captura</div>'
    return f"""<article>
{imagen}
<h2>Pretil {numero} · tramo {html.escape(str(fila["segment"]))}
<span>−{float(str(fila["max_drop_m"])):.1f} m</span></h2>
<dl>
<dt>Columnas</dt><dd>{html.escape(str(fila["x_from_px"]))} – \
{html.escape(str(fila["x_to_px"]))} px</dd>
<dt>Desde – hasta</dt><dd>{_reloj(fila["start_s"])} – {_reloj(fila["end_s"])}</dd>
<dt>Peor instante</dt><dd>{_reloj(fila["worst_s"])} \
(frame {html.escape(str(fila["worst_frame"]))}, \
{float(str(fila["max_drop_px"])):.0f} px)</dd>
<dt>Toma</dt><dd>{html.escape(str(fila["shot"]))}</dd>
</dl>
</article>"""


def _reloj(segundos: object) -> str:
    """``mm:ss.s``, como se lee en un reproductor de video."""
    total = round(float(str(segundos)), 1)
    minutos, resto = divmod(total, 60.0)
    return f"{int(minutos):02d}:{resto:04.1f}"


__all__ = [
    "REPORT_NAME",
    "SNAPSHOT_DIR",
    "berm_snapshot_label",
    "encode_snapshot",
    "snapshot_label",
    "write_berm_snapshots",
    "write_incident_report",
]
