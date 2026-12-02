# Prueba de concepto: posiciones en metros sobre una pista 2D

Convierte las detecciones de HockeyAI (píxeles) en posiciones sobre una pista NHL vista
desde arriba (metros), sigue a los jugadores con un `track_id`, calcula la distancia entre
dos de ellos y genera un video táctico sincronizado. No vuelve a ejecutar YOLO: parte de
`detecciones.csv`.

## 1. Lo que se reutilizó del proyecto

| Elemento | Dónde | Comprobación |
|---|---|---|
| Carga del modelo | `src/modelo.py` → `Detector` con `ultralytics.YOLO(models/HockeyAI_model_weight.pt)` | Pesos de `SimulaMet-HOST/HockeyAI`, revisión `438c4d6e…`, SHA-256 verificado contra `models/HockeyAI_model_weight.json` |
| Clases reales | `Detector.names` | `centriod, faceoff, goal, goalie, player, puck, referee` (7 clases; "centriod" viene así en el checkpoint) |
| Comando de inferencia | `python -m src.inferencia --input … --output … --device mps --imgsz 640 --conf 0.25 --stride 1` | Ya ejecutado sobre `videos/entrada/videoplayback.mp4` |
| Detecciones guardadas | `resultados/videoplayback_640/detecciones.csv` | Columnas `frame_id, timestamp_seconds, class_name, confidence, x1, y1, x2, y2, …` |
| Tracker | — | **No existía**. Se añadió uno mínimo (`src/seguimiento.py`) |
| Sistema de coordenadas de las cajas | `src/modelo.py` usa `predict(imgsz=640, rect=False)` | Ultralytics aplica *letterbox* a 640×640 y `scale_boxes` deshace padding y escala: las cajas ya están en **píxeles del video original 1920×1080** (máximos observados x=1920, y=1080). No hace falta conversión |

## 2. Archivos nuevos

| Archivo | Función |
|---|---|
| `config/pista_nhl.json` | Dimensiones de la pista con su estado (verificada / supuesta) y la regla del reglamento |
| `src/pista.py` | Plantilla en metros: marcas con nombre, líneas para dibujar, contorno con esquinas redondeadas |
| `src/homografia.py` | Estimación de H (OpenCV, RANSAC en metros), restricciones de recta, errores de referencias reservadas, movimiento de cámara, propagación y puntuación de alineación |
| `src/calibracion_pista.py` | `extraer` fotograma de referencia, `marcar` (interfaz de clics), `verificar` (residuos, errores y plantilla superpuesta) |
| `src/seguimiento.py` | Seguimiento por IoU + algoritmo húngaro con compensación del movimiento de cámara |
| `src/proyeccion_tactica.py` | Pipeline completo, prueba sintética, CSV, gráfica y MP4 |
| `calibraciones/videoplayback_0_15s.json` | Correspondencias guardadas del clip de 0 a 15 s |
| `tests/test_proyeccion_tactica.py` | 9 pruebas (geometría, RANSAC, degeneración, propagación, calibración guardada, seguimiento) |

No se modificó ningún archivo existente de `src/`, `models/` ni `tests/`.

## 3. Plantilla y ejes

Origen en el centro de la pista. **x** a lo largo, positivo hacia la zona que aparece a la
derecha de la cámara principal. **y** a lo ancho, positivo hacia la banda lejana (fondo de la
imagen). Unidades: metros.

Fuente: NHL Official Rules 2024-25, Regla 1, leída el 2026-11-25.

| Dimensión | Valor | Estado |
|---|---|---|
| Largo × ancho, radio de esquinas | 200 × 85 pies, 28 pies | verificada (1.2) |
| Línea de gol desde el fondo | 11 pies | verificada (1.5) |
| Puntos de zona: 20 pies desde la línea de gol, ±22 pies del eje | (±69, ±22) pies | verificada (1.9) |
| Radio de círculos, área de portería, marcas hash | 15 pies, 6 pies, 2 pies con separación de 5'7" | verificada (1.7, 1.9) |
| Línea azul (centro) | ±25 pies | **supuesta**: el reglamento dice "64 pies desde la línea de gol" sin indicar el borde (±0.15 m) |
| Puntos neutrales | (±20, ±22) pies | **supuesta en x**: "5 pies de la línea azul" sin indicar bordes (±0.3 m) |
| Centro del poste | ±3.1 pies | **supuesta**: la Regla 2 no se leyó (±0.05 m) |

## 4. Calibración manual

El archivo de calibración contiene fotogramas clave. Cada uno lista marcas (`marca`, `u`, `v`,
`uso`) y referencias de recta (un píxel sobre una línea con x conocida).

- `uso: "ajuste"`: entra en la homografía.
- `uso: "reserva"`: nunca entra en el ajuste y se usa para medir el error en metros.
- `rol: "validacion"`: el fotograma solo se usa para comprobar la homografía propagada por la cámara.

Cómo se ajusta:

1. `cv2.findHomography` estima la homografía. Es exacta con 4 puntos y usa RANSAC con más de 4.
   - El umbral de RANSAC está en **metros** (`umbral_ransac_m: 0.5`), porque OpenCV mide el
     error de reproyección en el sistema de destino, que aquí es la pista.
2. Antes se rechazan las configuraciones degeneradas. Se exigen al menos 4 puntos, un
   subconjunto sin tres puntos colineales y un área de envolvente de 25 m² o más.
3. Si hay restricciones de recta con uso `ajuste`, se refina por mínimos cuadrados en metros.

Solo se usan intersecciones con la banda **lejana**. Desde la altura de la cámara, la unión
entre la banda cercana y el hielo queda oculta.

## 5. Cámara en movimiento

1. **Movimiento entre fotogramas.** Se calcula la homografía imagen→imagen con optical flow
   Lucas-Kanade sobre esquinas del hielo y de la base de las bandas.
   - Se excluyen las cajas de jugadores, árbitros y puck, más 10 px de margen.
   - Se excluye la franja del gráfico de TV.
   - Se usa una comprobación ida y vuelta y RANSAC con 1.5 px.
2. **Propagación.** Para cada fotograma se propaga la calibración desde el fotograma clave
   anterior y desde el siguiente de la misma toma.
   - Se queda la candidata cuya plantilla proyectada coincide mejor con las líneas pintadas
     del hielo (puntuación de alineación).
3. **Calibración inválida.** Se marca en tres casos y esos fotogramas se excluyen de todas
   las métricas:
   - **Corte de toma:** el seguimiento de cámara tiene menos de 40 inliers o un ratio menor de 0.30.
   - **Toma sin fotograma clave.**
   - **Alineación baja:** la puntuación es menor que el 50 % de la del fotograma clave de origen.
     Así se detectan el desenfoque y los fundidos encadenados.
4. **Distinguir si se movió el jugador o la calibración:**
   - En el video original, la plantilla dibujada debe seguir pegada a las líneas del hielo. Si
     se despega, lo que se desplazó es la calibración.
   - En la pista, la zona azul es el área que ve la cámara. Cuando la cámara panea, la zona
     se mueve pero los jugadores quietos no.
   - El texto inferior muestra el fotograma clave de origen, la alineación y los px/fotograma
     de movimiento de la cámara.

## 6. Comandos (terminal de VS Code, desde la carpeta `HockeyAI`)

Repetir esta prueba (crea una carpeta nueva y nunca sobrescribe):

```bash
.venv/bin/python -m src.proyeccion_tactica --resultados resultados/videoplayback_640 \
  --calibracion calibraciones/videoplayback_0_15s.json --inicio-s 0 --fin-s 15
```

Con otros dos IDs, reutilizando cámara, calibración y trayectorias (unos 12 s):

```bash
.venv/bin/python -m src.proyeccion_tactica --resultados resultados/videoplayback_640 \
  --calibracion calibraciones/videoplayback_0_15s.json --inicio-s 0 --fin-s 15 \
  --reusar resultados/videoplayback_640/tactica_0-15s --ids 69 113
```

Los IDs disponibles están en `tracks_resumen.csv` y dibujados en `tactica.mp4`.

Con otro clip del mismo video (por ejemplo, de 120 a 135 s):

```bash
# 1. Extraer un fotograma de referencia (frame = segundo × 59.94)
.venv/bin/python -m src.calibracion_pista extraer --video videos/entrada/videoplayback.mp4 --frame 7200 --salida resultados/ref_7200.png
# 2. Marcar correspondencias (n/p cambia de marca, clic fija, r ajuste/reserva, f refina el punto rojo, s guarda)
.venv/bin/python -m src.calibracion_pista marcar --video videos/entrada/videoplayback.mp4 --frame 7200 --calibracion calibraciones/videoplayback_120_135s.json
# 3. Revisar residuos, errores de reserva y la plantilla superpuesta
.venv/bin/python -m src.calibracion_pista verificar --calibracion calibraciones/videoplayback_120_135s.json --salida resultados/verificacion_120_135s
# 4. Ejecutar
.venv/bin/python -m src.proyeccion_tactica --resultados resultados/videoplayback_640 \
  --calibracion calibraciones/videoplayback_120_135s.json --inicio-s 120 --fin-s 135
```

Marca un fotograma clave por cada toma, y otro después de cada paneo rápido.

Con otro video, primero ejecuta la inferencia (`python -m src.inferencia …`) para obtener su
`detecciones.csv`. Luego sigue los pasos anteriores.

## 7. Resultados

### 7.1 Prueba sintética (geometría conocida, no es el partido)

La cámara se simula con una proyección conocida.

| Comprobación | Resultado |
|---|---|
| Dos puntos separados 3 m en X y 4 m en Y | **5.000000 m** |
| Dirección imagen→pista | correcta (se recupera (1, 2) y (4, 6) m exactos) |
| Escala | 1 m se mantiene en 1.000000 m |
| RANSAC con una correspondencia desplazada (2, 2) m y umbral de 0.5 m | detectada como outlier |
| Propagación por 10 fotogramas de paneo y zoom | error de 1.7×10⁻⁷ m |
| Cuatro puntos colineales | rechazados |
| Ruido de 1 px en los puntos de ajuste | 0.06 m de error en la referencia reservada |

### 7.2 Partido (videoplayback, 0-15 s, 900 fotogramas, 59.94 FPS)

**Errores en referencias reservadas** (en metros; nunca entraron al ajuste):

| Fotograma | Rol | Origen | Errores de reserva |
|---|---|---|---|
| 60 | calibración (toma estable) | — | 0.075 (punto); 0.007–0.036 (rectas) |
| 150 | validación | propagado 90 fot. desde 60 | 0.185, 0.394 (puntos); 0.065 (recta) |
| 230 | calibración | — | 0.508 (punto, línea azul supuesta); 0.03–0.12 (rectas) |
| 380 | calibración | — | 0.455 (punto, línea azul supuesta); 0.014–0.15 (rectas) |
| 430 | validación (paneo rápido) | propagado 50 fot. desde 380 | 0.088, 0.268, 0.767 (puntos); 0.03–0.04 (rectas) |
| 470 | calibración | — | 0.48–0.59 (rectas, línea azul supuesta) |
| 500 | calibración | — | 0.377 (punto); 0.04–0.06 (rectas) |
| 630 | validación | propagado 130 fot. desde 500 | 0.075, 0.155, 0.513 (puntos) |
| 660 | calibración (después del corte) | — | 0.043 (punto); 0.058 (recta) |

**Consistencia entre fotogramas clave consecutivos** (la calibración de uno propagada hasta el otro):

| Tramo | Error medio |
|---|---|
| 230 → 380 | 0.23 m |
| 470 → 500 | 0.29 m |
| 380 → 470 | **5.96 m** |

El tramo 380 → 470 falla por extrapolación: una homografía calibrada en la zona neutral no
sirve 20 m más allá. Por eso se añadió el fotograma clave 470 y cada fotograma elige la
propagación que alinea mejor.

**Tomas y tramos sin calibración** (22.7 % del clip, excluidos de las métricas):

| Fotogramas | Tiempo | Motivo |
|---|---|---|
| 442–454 y 457 | 7.37–7.62 s | Alineación baja: pico del paneo, unos 26 px/fotograma con desenfoque |
| 710–883 | 11.85–14.73 s | Alineación baja: fundido encadenado hacia otra jugada; el seguimiento de cámara no lo ve como corte |
| 884–899 | 14.75–15.00 s | Corte sin fotograma clave |

Tomas detectadas: 0–220, 221–644, 645–883, 884 y 885–899. Calibración válida en el **77.3 %**
de los fotogramas.

**Seguimiento y distancia:**

| Ejecución | A | B | Cobertura de A | Cobertura de B | Fotogramas con distancia | Rango |
|---|---|---|---|---|---|---|
| `tactica_0-15s` (IDs automáticos) | 112, jugador TOR #44 | 113, portero | 20.6 % (458–644) | 20.2 % (463–644) | **20.2 %** (182/900) | 1.98–20.08 m |
| `tactica_0-15s_ids69_113` | 69, jugador LA #40 | 113, portero | 45.4 % (223–644) | 20.2 % (463–644) | **19.8 %** (178/900) | 20.5 → 2.8 m |

El porcentaje de distancia válida está limitado por el portero: solo es visible en 3 s del clip.

En la segunda ejecución la distancia cae de 20.5 a 2.8 m en unos 3 s, mientras #40 entra hacia
la portería. Equivale a unos 6 m/s, una velocidad de patinaje plausible.

**Tiempos en el MacBook Pro M5:**
- 68 s la ejecución completa:
  - 21 s para el movimiento de cámara;
  - 34 s para la alineación (dos candidatas por fotograma);
  - 12 s para el video.
- 12.5 s al reutilizar con otros IDs.

### 7.3 Puck en 2D

El puck se añadió al video 2D y a `trayectorias.csv`:

- **Una fila por fotograma.** Se usa la detección `puck` de mayor confianza; las demás se
  descartan (9 en este clip).
- **Sin tracker.** Las filas del puck llevan `track_id = -1`, `rol = puck` y `clase = puck`.
- **Punto proyectado.** Es el centro de la caja, no el centro inferior, porque el puck está
  sobre el hielo.
- **Video.** Arriba, el puck tiene un anillo magenta con su confianza. En la pista lleva un
  punto negro con anillo magenta y una estela de 0.5 s. La estela se corta si pasan más de
  6 fotogramas sin detección.
- **Exclusiones.** El puck no entra en `tracks_resumen.csv`, en la selección automática de
  IDs ni en la distancia A–B.

| Carpeta | Fotogramas con detección | Con posición 2D válida |
|---|---|---|
| `tactica_0-15s_puck` (IDs automáticos 112/113) | 171 / 900 | **146 / 900 (16.2 %)** |
| `tactica_0-15s_ids69_113_puck` (reutiliza la anterior) | 171 / 900 | 146 / 900 (16.2 %) |

Las 25 detecciones restantes caen en fotogramas sin calibración. Las posiciones de los
jugadores y las distancias son idénticas a las de `tactica_0-15s`.

**Falsos positivos de HockeyAI.** En el saque inicial (0.4–2.5 s) el puck sigue en la mano del
árbitro. Aun así, el modelo marca un "puck" junto a los patines del ID 3, con confianza de
0.25 a 0.56. Por eso aparece quieto en (4.8, −2.4) m durante unos 2 s.

La proyección es correcta: el punto cae en la pista donde está la caja. El error viene de la
detección. La confianza media del puck en el clip es 0.38, frente a 0.72 en los
jugadores.

## 8. Limitaciones y pendientes

- **Punto de contacto.** Se usa el centro inferior de la caja. Cuando la caja incluye el
  bastón o los patines están tapados, la posición se desplaza; está dibujado en el video
  para detectarlo.
- **Puck.**
  - HockeyAI lo detecta en el 19 % de los fotogramas y con falsos positivos. No hay filtro
    temporal: un Kalman, o descartar detecciones inmóviles durante un saque, podría servir.
  - Si el puck va por el aire, la proyección al plano del hielo lo sitúa más lejos de la
    cámara.
- **Identidad.** No hay re-identificación. El seguimiento reinicia los IDs en cada corte y se
  fragmenta con oclusiones (204 tracks en 15 s). No se clasifican equipos: A y B son IDs, con
  el rol de portero o jugador que da HockeyAI.
- **Fundidos.** Los fundidos encadenados no se detectan como corte. Solo los descarta la
  comprobación de alineación, cuando la plantilla deja de coincidir.
- **Toma de 884 a 899.** No tiene fotograma clave. Hay que marcarlo con
  `src.calibracion_pista marcar` si se quiere cubrirla.
- **Puntuación de alineación.** Es relativa al fotograma clave de origen. Detecta errores de
  calibración en x (unos 0.5 m o más) mejor que en y, porque la mayoría de las líneas de la
  pista son paralelas al eje y.
- **Marcas manuales.** Las marcas se ubicaron con recortes ampliados, centroides de color y
  rectas ajustadas, no con clics. La interfaz `marcar` está implementada pero no se probó de
  forma interactiva en esta sesión.
