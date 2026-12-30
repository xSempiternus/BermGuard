# BermGuard AI

[![CI](https://github.com/xSempiternus/BermGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/xSempiternus/BermGuard/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-3776ab)
![mypy strict](https://img.shields.io/badge/mypy-strict-2a6fdb)

Visión por computadora para la seguridad en botaderos de minería a rajo abierto: detecta
camiones (CAEX) y bulldozers, mide la proximidad entre ellos y sigue el pretil de seguridad.

![Video anotado: un CAEX y un bulldozer en nivel crítico, y el perfil del pretil](docs/showcase/img/hero.gif)

> **Alcance.** Nació como una prueba técnica y es una propuesta para minería, no un producto
> en operación. Los videos de muestra están generados con IA (Gemini), su publicación está
> autorizada y **no hay validación en una faena real**.

## El problema

En un botadero, los camiones de extracción descargan cerca del borde mientras otros equipos
trabajan a su alrededor. Dos cosas conviene vigilar de forma continua:

- **La distancia entre equipos**, para advertir acercamientos peligrosos.
- **El pretil**, el cordón de material que impide que un camión caiga por el borde, y si su
  altura disminuye.

BermGuard procesa video y entrega el video anotado, alertas por nivel de riesgo, un reporte
de incidentes para el supervisor y las series de datos detrás de cada gráfico.

## Cómo funciona

```mermaid
flowchart LR
  V[video] --> S[cortes de toma<br/>y luz por frame]
  S --> D[detector YOLO11<br/>entrenado en el dominio]
  D --> T[tracker IoU<br/>2 rondas + confirmación]
  T --> P[proximidad en planta<br/>con histéresis]
  S --> B[pretil: camino óptimo<br/>a media resolución]
  T -. excluye maquinaria .-> B
  B --> H[altura con banda<br/>de incertidumbre]
  B --> E[erosión: la cresta<br/>baja respecto de sí misma]
  P --> O[video anotado + reportes<br/>CSV + gráficos]
  H --> O
  E --> O
```

- **Equipos:** un detector YOLO11 entrenado con frames del material, un tracker que confirma
  cada equipo y niveles de riesgo con histéresis para que no parpadeen.
- **Pretil:** la cresta se busca como un camino óptimo a lo ancho de la imagen y el método
  **se abstiene cuando no ve una cresta**. La escala métrica sale del ancho nominal del CAEX.
- **Erosión del pretil:** avisa cuando la cresta de un tramo baja 0.5 m o más respecto de su
  propia posición al inicio de la toma, sostenido 1 s, descontando lo que mueve la cámara
  ([ADR 0011](docs/adr/0011-alerta-de-erosion-del-pretil.md)).

![Comparación: el modelo COCO junta dos máquinas en una caja; el detector propio las separa](docs/showcase/img/separacion_coco_vs_propio.png)

## Resultados medidos

Las cifras llevan su fuente. Se miden en el umbral con el que opera el sistema; cuando una
medición mejor contradijo una anterior, quedó registrado por qué (ADR 0008 a 0010).

En resumen: **0.88** de recall en CAEX en el video no visto, **29** etiquetas mal
clasificadas encontradas y corregidas con una auditoría registrada, pretil **3.6–4.6×** más
rápido a media resolución y **recall 0.0 en bulldozer** con el modelo incluido.

### Detector incluido (`weights/detector_v1.pt`)

Sobre `video_04`, que no vio al entrenar, con confianza 0.25 y NMS 0.45. Entre corchetes,
intervalo de confianza del 95 % por bootstrap de bloques
([`detector_v1_val.json`](docs/experimentos/detector_v1_val.json)).

| Clase | AP@0.5 | Precisión | Recall | Objetos |
|---|---|---|---|---|
| CAEX | 0.668 [0.46–0.89] | 0.526 [0.40–0.70] | 0.882 [0.77–0.97] | 34 |
| Bulldozer | 0.586 [0.27–0.96] | sin detecciones | **0.000** | 16 |

**El bulldozer no se ve en operación:** todas sus predicciones quedan bajo 0.1, así que con
el umbral 0.25 el video anotado marca todo como `caex`. Su AP@0.5 es 0.59, y parte de la
causa estaba en las etiquetas: 24 bulldozers de entrenamiento estaban marcados como CAEX.

### Validación cruzada (dejando un video fuera)

Cuatro entrenamientos por variante, cada uno evaluado en el video que no vio, en el umbral
0.25. Media ± desviación estándar entre los 4 folds
([`resumen.md`](docs/experimentos/lovo/resumen.md)).

| Variante | Bulldozer AP@0.5 | Bulldozer recall | CAEX AP@0.5 | CAEX recall |
|---|---|---|---|---|
| `base` | 0.751 ± 0.240 | 0.750 ± 0.260 | 0.738 ± 0.232 | 0.688 ± 0.304 |
| `copypaste` | 0.767 ± 0.222 | 0.766 ± 0.209 | 0.770 ± 0.154 | 0.703 ± 0.240 |
| `pretrain` | 0.825 ± 0.168 | 0.796 ± 0.247 | 0.771 ± 0.196 | 0.744 ± 0.268 |

Según la regla fijada de antemano (ADR 0009) se elige `base`: ninguna variante la supera de
forma distinguible del ruido en bulldozer. El umbral de bulldozer sugerido fuera de fold es
0.03 (precisión 0.528 y recall 0.770, 57 de 74 objetos). **Estos modelos no son el
`detector_v1` incluido**: se entrenaron con las etiquetas corregidas, y el reentrenamiento
final y ese umbral todavía no están aplicados en `configs/`.

### Pretil

![Exactitud del pretil en escenas sintéticas según contraste y huellas de neumático](docs/showcase/img/pretil_sintetico.png)

En escenas sintéticas con la cresta conocida (20 por punto, banda: IC 95 %), el camino
óptimo supera a la línea base por argmax **hasta en 15 puntos** cuando la cresta es visible.
Cuando es más débil que las huellas, no gana ninguno.

En el material, sin perfil anotado, solo se puede medir estabilidad (jitter de la cresta por
columna, menor es mejor; [`docs/resultados.md`](docs/resultados.md), sección 2.3):

| Video | Cobertura, camino óptimo | Jitter, camino óptimo | Jitter, argmax |
|---|---|---|---|
| `video_01` (1080p, 3 tomas) | 0.69 | 5.71 px | 6.75 px |
| `video_02` | 0.52 | 0.60 px | 0.63 px |
| `video_03` | 0.49 | 0.95 px | 1.51 px |
| `video_04` | 0.56 | 2.14 px | 2.91 px |

### Erosión del pretil

Sin ninguna erosión real en el material, la alerta se mide con una erosión sembrada de
profundidad conocida sobre secuencias de la cresta con el ruido medido en el material
(20 semillas por punto, umbral 0.5 m fijado de antemano;
[`erosion_sintetica.json`](docs/experimentos/erosion_sintetica.json)):

| Jitter por columna | Falsas alarmas | Recall a 0.75 m | Recall a 1.0 m |
|---|---|---|---|
| 0.6 px | 0.00 / min | 0.90 | 0.90 |
| 2.0 px | 0.05 / min | 0.60 | 0.85 |
| 6.0 px | 0.25 / min | 0.00 | 0.00 |

Con el ruido de tres de los cuatro videos ve casi todas las erosiones del doble del umbral,
unos 1.8 s después de que ocurren. Con el de `video_01` (5.7 px) **se abstiene**: la cresta
tiembla tanto como el umbral.

### Rendimiento

Con el comando de referencia dentro del contenedor, con la imagen construida antes del
ADR 0010, en un portátil con RTX 3050 Ti (4 GB):

| Resolución | CPU (sin `--gpus`) | GPU (`--gpus all`) | Ganancia |
|---|---|---|---|
| 1280×720 | 8.1 fps | 15.0 fps | 1.8× |
| 1920×1080 | 5.2 fps | 7.3 fps | 1.4× |

La GPU solo acelera el detector. El pretil tardaba lo mismo en ambos modos (36 ms por frame a
720p, 74 ms a 1080p). Al calcularlo a media resolución (ADR 0010) la etapa es 3.6–4.6× más
rápida: en el host bajó de 110 a 29 ms a 1080p y de ~55 a ~14 ms a 720p. Falta volver a
medir la tabla dentro del contenedor. La imagen pesa 15.7 GB, casi todo por la base CUDA.

## Límites

- **El bulldozer no se detecta en operación** con el modelo incluido (recall 0.000).
- **La precisión del CAEX es 0.53:** casi la mitad de sus cajas son falsas, y eso genera
  alertas de proximidad espurias que el tracker solo mitiga en parte.
- **La exactitud del pretil está medida en escenas sintéticas, no sobre el material.** No hay
  perfil real anotado.
- **La altura absoluta no tiene un valor verdadero.** La mediana es 0.41 m contra 1.5–2 m de
  la normativa, y varía ±11 % solo por la luz. Sirve para detectar que el pretil baja
  respecto de sí mismo, porque el error de escala se cancela.
- **El pretil tiene poco contraste**, y las huellas de neumático dan más gradiente que la
  cresta. La cobertura media es de 0.5 a 0.7.
- **Sin calibración de cámara, la escala depende de la maquinaria**, así que los errores de
  la caja pasan a la medición.
- **Los umbrales se ajustaron con cuatro videos**, generados con IA. Antes de operar con una
  cámara real hay que reentrenar o, como mínimo, evaluar con metraje real
  ([`docs/analisis_material.md`](docs/analisis_material.md), sección 6).
- **Las anotaciones son de una sola persona:** no hay medida de acuerdo entre anotadores.
- **La alerta de erosión no está validada con una erosión real**, solo con erosiones
  sembradas, y con cresta muy ruidosa se abstiene en vez de avisar
  ([ADR 0011](docs/adr/0011-alerta-de-erosion-del-pretil.md)).

## Pruébalo

[`docs/showcase/demo_camino_optimo.html`](docs/showcase/demo_camino_optimo.html) (descárgalo
y ábrelo en el navegador) muestra por qué el camino óptimo resiste las huellas que engañan al
argmax, y dónde deja de hacerlo.

Para ver una salida completa sin ejecutar nada, parte por
[`video_04_osd.mp4`](output_ejemplo/video_04/method_1/video_04_osd.mp4), el único video que
el detector no vio. La comparación de métodos está en
[`reporte_benchmark.md`](reporte_benchmark.md).

## Instalación y uso

### Docker

Deja los videos en una carpeta `test/`.

```bash
docker build -t bermguard:latest .

# CPU (cualquier máquina); con GPU NVIDIA agrega --gpus all
docker run --rm \
  -v $(pwd)/test:/app/test \
  -v $(pwd)/output:/app/output \
  bermguard:latest \
  python main.py --input /app/test --output /app/output --method 1
```

Sin GPU, el sistema lo avisa en el log y usa la CPU
([ADR 0001](docs/adr/0001-cuda-como-stack-de-aceleracion.md)). Los pesos van dentro de la
imagen: no se descarga nada al ejecutar.

### Local

Python 3.10, la misma versión que usa la imagen (Ubuntu 22.04).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1

# Torch primero y desde el índice de CUDA; si se instala después de ultralytics,
# pip trae la versión de CPU.
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
pip install ruff mypy pytest pytest-cov types-PyYAML

python main.py --input ruta/a/videos --output output --method 1
```

### Argumentos

| Argumento | Valores | Descripción |
|---|---|---|
| `--input` | ruta | Carpeta con los videos. Lo que no sea video se ignora |
| `--output` | ruta | Carpeta de salida. Se crea si no existe |
| `--method` | `1`, `2`, `all` | `1` camino óptimo, `2` línea base por argmax, `all` ambos |
| `--device` | `auto`, `cuda`, `cpu` | Por defecto `auto` |
| `--max-frames` | entero | Límite de frames por video, para pruebas rápidas |
| `--log-level` | `DEBUG`…`ERROR` | Por defecto `INFO` |

### Salida

```
output/
├── run_metadata.json              argumentos, dispositivo, versiones, commit, fallos
└── <video>/method_<n>/
    ├── <video>_osd.mp4            video anotado
    ├── berm_height.{png,svg}      altura del pretil en el tiempo, con banda de incertidumbre
    ├── vehicle_spatial.{png,svg}  posiciones en planta y distancias (si hubo equipos)
    ├── berm_profile.csv           serie por frame del pretil
    ├── proximity_events.csv       posición y nivel de riesgo por equipo y frame
    ├── incidents.csv              una fila por incidente crítico de cada equipo (ver abajo)
    ├── incidents.html             reporte para el supervisor: una tarjeta con foto por incidente
    ├── incidents/incident_NNN.jpg foto del peor instante de cada incidente
    ├── berm_incidents.csv         una fila por tramo del pretil que se erosionó (ver abajo)
    ├── incidents/berm_incident_NNN.jpg  foto de la peor caída de cada uno
    ├── distance_matrix.csv        distancia mínima por par de equipos
    └── metadata.json              FPS, ms por etapa, alertas, cobertura, jitter, avisos
```

Cada gráfico va con el CSV que lo genera, para poder rehacerlo desde los datos.

<details>
<summary>Reporte de incidentes (<code>incidents.csv</code> e <code>incidents.html</code>)</summary>

#### `incidents.csv`

`proximity_events.csv` tiene una fila por equipo y frame (370 a 1.075 por video en el
material de muestra). `incidents.csv` resume esa serie en lo que lee un supervisor: cada
vez que una máquina estuvo en nivel crítico, cuánto duró y cuál fue el peor instante.
Un incidente agrupa los frames críticos de un mismo equipo y tolera huecos de hasta
`proximity.incident_max_gap_s` segundos (1 s por defecto), para que una pérdida breve
del tracker no parta un acercamiento en dos. Nunca cruza un corte de toma, porque ahí el
tracker reinicia las identidades. Un acercamiento entre dos máquinas da un incidente para
cada una.

| Columna | Significado |
|---|---|
| `incident_id` | Número correlativo, ordenado por inicio |
| `shot`, `track_id`, `vehicle_class` | Toma y equipo |
| `start_frame`, `end_frame`, `start_s`, `end_s` | Primer y último frame crítico |
| `duration_s` | Desde el primer frame hasta el final del último |
| `critical_frames` | Frames efectivamente en nivel crítico (sin contar los huecos) |
| `worst_frame`, `worst_s` | Instante de menor distancia al equipo más cercano |
| `min_distance_m` | Esa distancia; vacía si el incidente no tuvo escala métrica |
| `nearest_track_id` | Equipo más cercano en el peor instante |
| `snapshot` | Foto del peor instante, relativa al directorio del video |

Para corridas anteriores se puede reconstruir desde `proximity_events.csv` con
`bermguard.analytics.incidents.observations_from_rows`, sin distancias.

#### `incidents.html` y fotos

Un supervisor no recorre minutos de video para encontrar el segundo que importa. Por cada
incidente se guarda en `incidents/` el frame del video anotado en su peor instante, con el
equipo del incidente marcado en blanco (en un acercamiento hay al menos dos cajas rojas), y
`incidents.html` reúne una tarjeta por incidente: foto, equipo, duración, distancia mínima,
equipo más cercano y tiempos en `mm:ss.s`. El HTML lleva las fotos embebidas, así que se abre
con doble clic, sin servidor, y se puede adjuntar a un correo tal cual.

La foto se toma durante el procesamiento, cuando el frame anotado aún está en memoria
(`IncidentBuilder` arma los incidentes en línea y avisa cada vez que cambia el peor instante),
en lugar de releer el video al final: eso costaría otra decodificación y daría una imagen ya
recomprimida.

#### `berm_incidents.csv` y la sección del pretil

Cada vez que un tramo de la cresta (12 a lo ancho) estuvo en alerta de erosión: cuándo, cuánto
bajó y la foto del peor instante, con el tramo marcado. Las mismas tarjetas aparecen en
`incidents.html`, bajo «Pretil que se erosiona».

| Columna | Significado |
|---|---|
| `incident_id`, `shot` | Número correlativo y toma |
| `segment`, `x_from_px`, `x_to_px` | Tramo y sus columnas (la final, exclusiva) |
| `start_frame`, `end_frame`, `start_s`, `end_s`, `duration_s` | Tramo de tiempo en alerta |
| `alert_frames` | Frames en alerta con medición |
| `worst_frame`, `worst_s` | Instante de mayor caída |
| `max_drop_m`, `max_drop_px` | Esa caída, en metros (con el error de escala) y en píxeles |
| `snapshot` | Foto del peor instante, relativa al directorio del video |

Los parámetros viven en `berm_erosion` dentro de `configs/`; `enabled: false` la apaga.

</details>

## Estructura

```
main.py          CLI: lee los argumentos, arma el pipeline y lo ejecuta
bermguard/
├── core/        tipos del dominio, interfaces (Protocol), errores, configuración
├── io/          lectura y escritura de video, metadatos y CSV
├── vision/      detección, segmentación del pretil, condición de luz, cortes
├── analytics/   geometría, altura, proximidad, erosión del pretil e incidentes
├── pipeline/    orquestador, factory y dibujo del OSD
├── benchmark/   evaluación del detector y escenas sintéticas del pretil
└── training/    copy-paste, datasets públicos y etiquetas homogéneas
configs/         parámetros de cada método
scripts/         herramientas de anotación, entrenamiento y evaluación
tests/           pruebas sin GPU, modelo ni video
docs/            decisiones (ADR), resultados, experimentos y demo
output_ejemplo/  salida de una corrida completa
```

Tres ideas ordenan el código:

- **El orquestador solo conoce interfaces** (`Protocol` de `core/interfaces.py`). Un método
  nuevo se implementa y se registra en `pipeline/factory.py`. La media resolución del pretil
  (ADR 0010) es un envoltorio de 60 líneas que vale para los dos métodos.
- **Los tipos del dominio son inmutables y no dependen de librerías**, así que `analytics/`
  se prueba sin GPU, sin modelo y sin video.
- **Segmentar y medir están separados.** Si hay pretil pero ningún vehículo que dé la escala,
  se conserva la segmentación y la altura queda vacía.

### Calidad

Lo mismo corre la CI:

```bash
ruff check . && ruff format --check .
mypy bermguard/          # --strict
pytest                   # 134 tests, sin GPU, modelo ni video
```

<details>
<summary>Herramientas de <code>scripts/</code></summary>

| Script | Para qué |
|---|---|
| `probe_videos.py` | Mide resolución, cortes y luminancia del material |
| `probe_detector.py` | Cuenta qué clases dispara el detector COCO |
| `probe_openvocab.py` | Prueba el detector zero-shot con prompts de texto |
| `prepare_labeling_set.py` | Extrae frames para anotar, estratificados por luz |
| `split_dataset.py` | Separa entrenamiento y validación por video |
| `apply_label_audit.py` | Aplica la auditoría de etiquetas, de forma idempotente |
| `train_detector.py` | Entrena el detector |
| `eval_detector.py` | Métricas por clase según Ultralytics |
| `evaluate_detector.py` | Métricas en el punto de operación, con intervalos y desglose por luz |
| `import_universe.py` | Arma un export YOLO de un proyecto de Universe sin versión descargable (Mines) |
| `prepare_pretrain.py` | Junta datasets públicos, traduce sus clases, excluye lo revisado y repite Mines |
| `cross_validate.py` | Validación cruzada dejando un video fuera: base, copy-paste o preentrenado, y `base2x` (control de cómputo del copy-paste); reanudable por fold |
| `summarize_lovo.py` | Resume LOVO: media por variante, diferencias pareadas, variante ganadora y umbral fuera de fold |
| `gpu_session.py` | Chequeos previos, LOVO y resumen en un solo comando; entrena `base2x` si el copy-paste lo necesita ([guía](docs/entrenamiento/sesion_gpu.md)) |
| `benchmark_berm_synthetic.py` | Exactitud del pretil en escenas con la cresta conocida |
| `compare_runs.py` | Compara dos corridas completas del pipeline |
| `make_showcase.py` | Genera las figuras de `docs/showcase/` desde los datos |
| `build_portfolio.py` | Escribe `portfolio.json` para la landing del portafolio |

</details>

## Decisiones y documentación

<details>
<summary>Registros de decisión de arquitectura (ADR)</summary>

| ADR | Decisión |
|---|---|
| [0001](docs/adr/0001-cuda-como-stack-de-aceleracion.md) | CUDA como aceleración, con respaldo en CPU |
| [0002](docs/adr/0002-deteccion-de-maquinaria.md) | Entrenar un detector propio, después de medir que el zero-shot no separa las máquinas |
| [0003](docs/adr/0003-segmentacion-por-toma-y-condicion-luminica.md) | La toma es la unidad de análisis y la luz se clasifica por frame |
| [0004](docs/adr/0004-datos-de-entrenamiento-del-dominio.md) | Entrenar con frames del propio material en vez de datasets públicos |
| [0005](docs/adr/0005-el-detector-opera-sobre-frames-crudos.md) | El detector recibe el frame sin procesar; el realce de contraste es solo para el pretil |
| [0006](docs/adr/0006-segmentacion-del-pretil-por-camino-optimo.md) | La cresta del pretil se busca como camino óptimo y no con argmax por columna |
| [0007](docs/adr/0007-banda-del-pretil-anclada-a-la-maquinaria.md) | La banda de búsqueda del pretil se limita por arriba con la maquinaria, para que no se vaya al horizonte |
| [0008](docs/adr/0008-validacion-del-pretil-contra-ruido.md) | Validar el pretil contra el ruido real y medir el jitter por columna; benchmark sintético con la cresta conocida |
| [0009](docs/adr/0009-evaluacion-del-detector-en-operacion.md) | Evaluar el detector en su punto de operación, con intervalos, etiquetas auditadas y validación cruzada por video |
| [0010](docs/adr/0010-pretil-a-media-resolucion.md) | Segmentar el pretil a media resolución: 3.6–4.6× más rápido, con el camino óptimo igual de superior |
| [0011](docs/adr/0011-alerta-de-erosion-del-pretil.md) | Avisar cuando la cresta de un tramo baja respecto de sí misma, no sobre la altura absoluta |

</details>

Otros documentos:

- [`docs/analisis_material.md`](docs/analisis_material.md): mediciones del material de
  entrada, prueba de los detectores sin entrenar y por qué importa que sea generado con IA.
- [`docs/resultados.md`](docs/resultados.md): resultados por objetivo (detección y
  proximidad, altura del pretil), con sus conclusiones y lo que queda por hacer.
- [`docs/guia_anotacion.md`](docs/guia_anotacion.md): criterios que usé para anotar y lo que
  enseñó la auditoría de etiquetas.
- [`docs/experimentos/`](docs/experimentos/): el JSON de cada experimento; las tablas de los
  documentos salen de ahí.
- [`docs/showcase/`](docs/showcase/): demo interactiva y figuras, generadas con
  `scripts/make_showcase.py`.
- [`data/README.md`](data/README.md): qué datos se versionan y cómo reproducir el
  entrenamiento y el set de preentrenamiento.
- [`docs/entrenamiento/sesion_gpu.md`](docs/entrenamiento/sesion_gpu.md): cómo correr la
  validación cruzada en una ventana de GPU, cortarla, retomarla y qué hacer después.

## Próximos pasos

1. Reentrenar el detector con los cuatro videos y las etiquetas corregidas, y aplicar el
   umbral de bulldozer en `configs/`
   ([guía](docs/entrenamiento/sesion_gpu.md#pasos-siguientes)).
2. Validar con video real y el perfil del pretil anotado en unos 30 frames.
3. Exportar el detector a ONNX/TensorRT: con el pretil a media resolución, es la etapa más
   cara.

## Origen

BermGuard nació como una prueba técnica. Los videos los generó quien la planteó con un
modelo de video de Gemini: no son metraje de una faena. El método (partición por video,
evaluación en el punto de operación, camino óptimo, histéresis de las alertas y
arquitectura) se puede trasladar a video real; las cifras absolutas, no.

Una particularidad de ese origen: la especificación pedía usar GPU, pero su comando de
referencia no incluye `--gpus`. Por eso la imagen funciona en los dos modos: CUDA si está
disponible y CPU si no.
