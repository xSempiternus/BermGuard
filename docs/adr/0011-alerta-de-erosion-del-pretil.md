# ADR 0011: Avisar cuando el pretil se erosiona

- Estado: aceptada
- Fecha: 2026-12-30
- Implementación: `bermguard/analytics/berm_erosion.py`, `bermguard/pipeline/orchestrator.py`,
  `bermguard/analytics/incident_report.py`, `berm_erosion` en `configs/`,
  `scripts/benchmark_berm_erosion.py`

## Contexto

BermGuard mide el pretil en cada frame pero no avisa de nada sobre él: las alertas eran solo
de proximidad. El riesgo que el pretil cubre es que un CAEX caiga por el borde, y ese riesgo
crece cuando el pretil pierde altura (un bulldozer lo empuja, se desmorona, un camión lo pisa).

La altura absoluta no sirve para avisar: no tiene valor verdadero contra el cual comparar y
su mediana es 0.41 m contra 1.5–2 m de la normativa (README, «Límites»). Parte de esa brecha
está en la base. El segmentador la ubica donde el gradiente cae a la mitad bajo la cresta, y a
escala gruesa (sigma 6) ese punto queda a una distancia que depende más del suavizado que del
pretil. Una alerta sobre la extensión base–cresta heredaría ese sesgo y podría no ver una
erosión real.

## Decisión

**La señal es cuánto baja la cresta de cada tramo respecto de sí misma dentro de la toma.**
La cámara está fija en una toma y la rasante no se mueve, así que si la cresta baja Δy píxeles
el pretil perdió altura ahí. Es una diferencia en la misma columna de la misma imagen: no
arrastra ni el error de la base ni el de escala.

1. **Referencia por columna.** Cada columna fija su cresta de referencia con la mediana de sus
   primeros 2 s de mediciones en la toma. Es por columna, y no una ventana común al inicio,
   porque la cobertura es parcial: una columna tapada esos segundos quedaría sin referencia.
2. **Medida desde el horizonte.** Si la cámara cabecea, cresta y horizonte se mueven juntos.
   Sin esto, dos columnas que fijaron su referencia en momentos distintos del cabeceo
   discreparían sin erosión.
3. **Columna contra columna, y luego la mediana del tramo** (12 tramos). Comparar la mediana
   de la cresta del tramo cambia cuando cambia qué columnas están medidas, aunque el pretil
   esté quieto: es el defecto 3 del ADR 0008 y apareció igual acá (falsas alarmas con jitter
   de 0.6 px en la primera versión).
4. **Rechazo de modo común.** Se resta la mediana del descenso entre tramos: la erosión es
   local; el movimiento de cámara o el zoom mueven a todos. Con menos de 4 tramos medidos no
   se evalúa.
5. **Metros.** `ΔH = Δy · h / (y − y_h)`, con `h` la mediana de las alturas de cámara de las
   anclas de la toma (es una propiedad de la cámara, constante en la toma) y `y` la fila de la
   base del tramo. La focal se cancela. Sin ninguna ancla en la toma, no se evalúa.
6. **Umbral y ruido.** Avisa si la caída supera **0.5 m** (un tercio del mínimo normativo de
   1.5 m, fijado antes de medir nada) **y** 1.5 veces el ruido propio del tramo (la dispersión
   de su cresta mientras fijaba la referencia), sostenida 1 s, sobre la mediana de una ventana
   de 2 s. Se retira tras 2 s bajo la mitad del umbral. Es la histéresis asimétrica de la
   proximidad.

Los incidentes salen en `berm_incidents.csv` (uno por tramo y tramo de tiempo, con la peor
caída), en una sección de `incidents.html` con la foto del peor instante, y en el video
anotado: la cresta del tramo en rojo con su caída.

## Cómo se eligieron los parámetros

El umbral de 0.5 m se fijó de antemano. El suavizado (2 s de referencia, ventana de 2 s,
confirmación de 1 s) y el múltiplo del ruido se eligieron con las semillas 100 a 109 del
benchmark, con una regla escrita antes de mirar: **el menor múltiplo del ruido sin falsas
alarmas en ningún nivel de jitter**. Con 1.0 hubo una; con 1.5, ninguna. Los resultados de
abajo usan las semillas 0 a 19, que no se usaron para elegir nada.

## Lo que muestra el benchmark

El material no trae ninguna erosión conocida, así que la alerta se mide sobre secuencias de
la cresta con una erosión sembrada de profundidad conocida (`bermguard/benchmark/synthetic.py`,
`crest_sequence`), con el ruido medido en el material: jitter por columna, cobertura de 0.6
en huecos que cambian, una máquina que cruza y tapa la cresta, cabeceo de la cámara de 8 px y
anclas métricas en el 70 % de los frames con ±10 % de dispersión. La erosión baja un tramo de
80 px en 2 s. 20 semillas por punto; las secuencias sin erosión duran 60 s
(`docs/experimentos/erosion_sintetica.json`):

| Jitter por columna | Falsas alarmas sin erosión | Recall a 0.5 m | a 0.75 m | a 1.0 m |
|---|---|---|---|---|
| 0.6 px | 0.00 / min | 0.20 | **0.90** | **0.90** |
| 2.0 px | 0.05 / min | 0.15 | 0.60 | **0.85** |
| 6.0 px | 0.25 / min | 0.00 | 0.00 | 0.00 |

- **Con el ruido de tres de los cuatro videos (0.6 a 2.1 px) la alerta funciona**: ve 85–90 %
  de las erosiones del doble del umbral, unos 1.8 s después de que terminan de ocurrir, casi
  sin falsas alarmas.
- **En el umbral es una moneda al aire**, como debe ser: una erosión de exactamente 0.5 m cae
  sobre el corte con ruido a ambos lados.
- **Con jitter de 6 px se abstiene.** Es el ruido de `video_01` (5.7 px). La cresta tiembla
  tanto como el umbral y el piso de ruido bloquea el aviso. Es la decisión correcta: avisar
  ahí sería avisar ruido.
- Las erosiones que se pierden con poco ruido (5 de 40 a 1.0 m) son tramos que estuvieron
  tapados: o fijaron su referencia **durante** la erosión, y entonces la referencia ya la
  incluye, o no se vieron el segundo seguido que exige la confirmación.

Hay además una prueba de punta a punta sobre imágenes (`tests/test_berm_erosion.py` y
`tests/test_pipeline.py`): el segmentador real sigue una cresta que baja en una escena
sintética y la alerta se dispara en los tramos de la erosión y en ningún otro.

## Límites

- **Nada de esto está validado con una erosión real.** No hay metraje con un pretil que pierda
  altura y su medición en terreno.
- **Lo que decide es el jitter relativo al umbral.** El benchmark usa 9.8 px por metro; en el
  material la escala por video no está medida, así que el jitter en metros de cada video es
  una estimación.
- **La caída en metros arrastra el error de escala** (±30 %, `analytics/geometry.py`): que la
  cresta bajó es firme, cuánto en metros no.
- **Una erosión que abarque más de la mitad de los tramos a la vez queda absorbida** por el
  rechazo de modo común.
- **En la simulación el horizonte sigue a la cámara.** En una escena sin cielo visible
  `estimate_horizon` devuelve 0 y el cabeceo solo lo compensa el modo común.
- **Una erosión ya ocurrida antes de que empiece la toma no se ve:** la referencia es la
  propia toma.

## Alternativas descartadas

- **Altura absoluta contra el mínimo normativo.** Es lo que pediría la norma, pero la altura
  absoluta no tiene valor verdadero (ver Contexto). Queda para cuando haya calibración.
- **Extensión base–cresta relativa a sí misma.** Depende de la base, que a escala gruesa sigue
  al suavizado más que al pretil.
- **Mediana de la cresta por tramo contra su referencia.** Daba falsas alarmas con poco ruido
  porque la mediana cambia cuando cambia qué columnas están medidas (punto 3).
