# HockeyAI: inferencia local de hockey sobre hielo

Aplicación de consola en Python para detectar elementos de la pista, jugadores,
porteros, árbitros y puck con el checkpoint YOLOv8m de
[SimulaMet-HOST/HockeyAI](https://huggingface.co/SimulaMet-HOST/HockeyAI).
Procesa videos secuencialmente sin cargarlos completos en memoria, guarda un MP4
anotado, detecciones CSV y métricas JSON, y compara lotes en CSV y Markdown.
No implementa seguimiento, identidad individual, análisis táctico ni entrenamiento.

## Estado y etapas

La etapa A prepara entorno, pesos, código y pruebas sintéticas. Su evidencia está
en `docs/VALIDACION_ETAPA_A.md`, `docs/entorno.json` y los informes XML de pytest.
La etapa B fue autorizada y completada con los tres videos colocados manualmente
en `videos/entrada/`. Se procesaron 817 fotogramas 4K/25 FPS a `imgsz=640` usando
MPS. La comparación está en `resultados/comparativa.csv` y `comparativa.md`; la
evaluación visual y las limitaciones, en `resultados/reporte_evaluacion.md`.
Los tiempos finales son 22.85, 16.80 y 17.20 segundos, con 12.39, 16.19 y 15.23
FPS efectivos. No se han descargado videos de prueba.
Una segunda ronda a 960 o 1280 requiere autorización adicional.

## Requisitos y versiones

Equipo inspeccionado: MacBook Pro Apple M5, 10 núcleos de CPU, 16 GB de memoria
unificada, ARM64 y macOS 26.6. Python local: 3.12.15 ARM64. Se comprobaron PyTorch
2.9.1, torchvision 0.24.1, Ultralytics 8.3.233, OpenCV 4.12.0.88,
huggingface_hub 0.36.0, NumPy 2.2.6, pandas 2.3.3 y pytest 9.0.1.
`requirements.in` fija dependencias directas; `requirements.txt` contiene las
versiones completas instaladas, incluidas las transitivas. Esta combinación carga
el checkpoint original. No se requirió degradar ni modificar sus pesos.

## Estructura

```text
HockeyAI/
├── .venv/                 # dependencias locales
├── .tools/                # uv y Python ARM64 locales, ignorados en Git
├── .cache/                # descargas, configuración y fixtures sintéticos
├── models/                # checkpoint y manifiesto de procedencia
├── videos/entrada/        # videos colocados manualmente por el usuario
├── src/                   # configuración, modelo, video, inferencia, exportación y métricas
├── tests/                 # unitarias e integración real del checkpoint
├── resultados/            # salidas de videos reales, actualmente sin resultados
├── docs/                  # evidencia técnica de etapa A
├── requirements.in
├── requirements.txt
└── README.md
```

`.gitignore` excluye entornos, cachés, videos, pesos y resultados voluminosos.

## Entorno virtual e instalación

Abre `Niro/projects/HockeyAI` como carpeta en VS Code. Todos los siguientes
comandos se ejecutan desde esa carpeta; no incluyen rutas específicas de usuario.
En este equipo el entorno está creado y puedes activarlo directamente:

```bash
source .venv/bin/activate
python --version
python -c 'import platform; print(platform.machine())'
PIP_CACHE_DIR="$PWD/.cache/pip" python -m pip check
python -m pip list
```

El resultado de arquitectura debe ser `arm64`, evitando Rosetta. En otra Mac con
Python 3.12 ARM64 ya instalado, para crear el entorno sin instalaciones globales:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
PIP_CACHE_DIR="$PWD/.cache/pip" python -m pip install --only-binary=:all: -r requirements.txt
```

En este equipo `/usr/bin/python3` es un lanzador que necesita herramientas de
desarrollo ausentes. Se usó [uv oficial](https://docs.astral.sh/uv/concepts/python-versions/)
con Python independiente, manteniendo ambos dentro del proyecto. Para reconstruir
el entorno con la copia local de uv (sin cambiar el PATH global):

```bash
UV_CACHE_DIR="$PWD/.cache/uv" \
UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" \
UV_PYTHON_BIN_DIR="$PWD/.tools/bin" \
.tools/uv-aarch64-apple-darwin/uv venv --python cpython-3.12.15-macos-aarch64-none --seed .venv

UV_CACHE_DIR="$PWD/.cache/uv" \
.tools/uv-aarch64-apple-darwin/uv pip install --python .venv/bin/python --only-binary :all: -r requirements.txt
source .venv/bin/activate
```

Se instalan wheels ARM64, sin compilación local. Las descargas requieren acceso a
Internet; en Codex la política del sandbox puede solicitar permisos de red.
No es necesario instalar Xcode, Homebrew ni FFmpeg para el flujo implementado.

## GPU MPS

Se usa el [backend MPS de PyTorch](https://docs.pytorch.org/docs/stable/notes/mps.html).
El modo `auto` realiza una operación real con un tensor y prefiere MPS; si falla,
selecciona CPU y registra el motivo. `--device mps` produce un error si MPS no
funciona. No existe soporte CUDA en esta aplicación.

```bash
python -c 'import torch; print(torch.__version__); print(torch.backends.mps.is_built()); print(torch.backends.mps.is_available())'
python -c 'from src.modelo import probe_mps; print(probe_mps())'
python -m src.diagnostico
```

En este equipo MPS no es visible dentro del sandbox de Codex. Fuera del sandbox
`is_built`, `is_available` y la operación de tensor son verdaderos. Ejecuta desde
la terminal integrada de VS Code o concede la autorización específica para
pruebas de GPU. No se activó fallback de operaciones MPS, FP16 ni optimizaciones
experimentales. Si la inferencia falla en MPS, queda registrada como error; puedes
repetir en una carpeta nueva con `--device cpu`, documentando ese cambio.

## Modelo original y procedencia

Solo se descarga `HockeyAI_model_weight.pt` desde el repositorio autorizado,
mediante `huggingface_hub`, fijando esta revisión:

```text
438c4d6e430bcf0bb5eb048727fadac0cf6b1058
```

Tamaño verificado: 52 109 323 bytes. SHA-256 del archivo, coincidente con el SHA de
Hugging Face:

```text
58ac4450b4bd2545aaff43812bd05171af3383f30195aab5e010571039cf6d90
```

```bash
python -m src.modelo --download
python -m src.modelo
```

La descarga es idempotente: si los pesos existen, se verifica su manifiesto sin
sustituirlos. `models/HockeyAI_model_weight.json` registra repositorio, archivo,
revisión, tamaño y hashes. Se comprueba la integridad antes de cada carga del
detector. Nunca se carga un `.pt` arbitrario: los checkpoints serializados pueden
ejecutar código. No se descargó el dataset ni se entrenó el modelo.

Las clases **leídas de los pesos** tienen estos índices; el error ortográfico
`centriod` pertenece al checkpoint y se conserva:

| Índice | Etiqueta interna | Clase descrita por el autor |
|---|---|---|
| 0 | centriod | Center Ice |
| 1 | faceoff | Faceoff Dots |
| 2 | goal | Goal Frame |
| 3 | goalie | Goaltender |
| 4 | player | Players |
| 5 | puck | Puck |
| 6 | referee | Referee |

CSV, JSON y etiquetas del video conservan los nombres internos. La comparación
usa los nombres descriptivos de la tabla para facilitar su lectura.

## Videos: recepción y verificación

Coloca al menos tres archivos en `videos/entrada/`. Nombres sugeridos:

- `hockey_test_01.mp4`: vista panorámica, cámara lateral elevada y varios jugadores.
- `hockey_test_02.mp4`: acción cerca de la portería, portero y oclusiones.
- `hockey_test_03.mp4`: movimiento rápido, cambios de cámara y distancias.

Otros nombres funcionan. Evita dos archivos con el mismo nombre base, por
ejemplo `partido.mp4` y `partido.mov`, porque compartirían carpeta de resultados.
La búsqueda es automática, sin distinguir mayúsculas de extensión, y no recursiva.

Extensiones aceptadas: MP4, MOV, WEBM, OGV, AVI, MKV, M4V, MPG y MPEG, siempre
que OpenCV pueda decodificar su contenido. El contenedor no garantiza el códec.
Recomendación: **MP4/H.264, 1920 × 1080, 25/30/60 FPS, 30–60 segundos**, audio
opcional. Resoluciones diferentes también son válidas.

Reconocer entradas sin inferencia ni carga del modelo:

```bash
python -m src.inferencia_batch --list-only --min-videos 3
python -m src.inferencia_batch --list-only --validate-full --min-videos 3
```

El primer comando revisa metadatos y el primer fotograma; el segundo decodifica
todos los fotogramas secuencialmente. Imprimen JSON y devuelven código 1 si no
hay tres videos válidos. La carpeta está preparada aunque todavía esté vacía.
El lote también realiza validación completa antes de inferir.

Si falla la lectura, la aplicación indica el error y un comando de conversión.
Con FFmpeg ya instalado puedes crear una **copia**, sin sobrescribir archivos:

```bash
ffmpeg -n -i 'videos/entrada/entrada.mov' -c:v libx264 -pix_fmt yuv420p -r 30 -c:a aac 'videos/entrada/entrada_compatible.mp4'
```

No se instaló FFmpeg ni se convirtieron originales. La duración se estima con
fotogramas/FPS nominales. Los timestamps utilizan PTS de OpenCV cuando son
monotónicos; si no lo son, se estiman y se registra una advertencia. La salida
es de FPS constantes: material VFR puede sufrir aproximaciones temporales.

Fuentes para **seleccionar y descargar manualmente**, sin garantías de
disponibilidad, contenido ni licencia común:

- [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Videos_of_ice_hockey).
- [Pixabay](https://pixabay.com/videos/search/ice%20hockey/).
- [Pexels](https://www.pexels.com/search/videos/ice%20hockey/).
- [McGill Hockey Player Tracking Dataset](https://github.com/grant81/hockeyTrackingDataset).

Verifica licencia, condiciones de descarga, uso y atribución de cada recurso.
Una vez colocados los archivos, escribe en Codex:
**«Ya coloqué los tres videos. Autorizo iniciar la etapa B.»**

## Inferencia individual

Ejecuta estos comandos con videos reales después del punto de control de etapa A:

```bash
python -m src.inferencia \
  --input videos/entrada/hockey_test_01.mp4 \
  --output resultados/hockey_test_01 \
  --device auto --imgsz 640 --conf 0.25 --stride 1 \
  --save-video --save-csv --save-json
```

También funciona `python src/inferencia.py ...`. Si omites `--output`, se utiliza
`resultados/<nombre_base>/`. No se sobrescribe una carpeta ocupada. Para repetir,
elige otra salida. Prueba corta explícita:

```bash
python -m src.inferencia --input videos/entrada/hockey_test_01.mp4 --output resultados/prueba_corta --max-frames 30 --no-save-video
```

## Inferencia por lotes

Primera ronda común para tres o más entradas, procesadas una a una y reutilizando
el mismo detector (sin procesos simultáneos de GPU):

```bash
python -m src.inferencia_batch \
  --input videos/entrada --output resultados \
  --min-videos 3 --device auto --imgsz 640 --conf 0.25 --stride 1 \
  --save-video --save-csv --save-json
```

Si `resultados` ya contiene resultados, utiliza una carpeta nueva como
`resultados/ronda_640_02`. Un archivo inválido se registra y el lote continúa
si hay al menos tres válidos. Un error de inferencia se registra y permite
continuar con los demás. `Ctrl+C` termina todo el lote y conserva los resultados
parciales. Códigos de salida: 0 éxito, 1 error/entradas insuficientes, 130 interrupción.
Los marcadores `.gitkeep` y `.DS_Store` no cuentan como resultados existentes.

## Parámetros

| Parámetro | Inicial | Significado |
|---|---|---|
| `--input` | obligatorio individual; `videos/entrada` en lote | archivo o carpeta local |
| `--output` | `resultados/<video>` individual; `resultados` en lote | carpeta vacía de resultados |
| `--imgsz` | 640 | tamaño cuadrado, múltiplo de 32; admite 960/1280 |
| `--conf` | 0.25 | confianza mínima de 0 a 1 |
| `--device` | auto | auto, mps o cpu |
| `--stride` | 1 | inferir índices 0, stride, 2×stride… |
| `--max-frames` | sin límite | máximo de fotogramas inferidos |
| `--save-video`, `--save-csv`, `--save-json` | activados | salidas individuales |
| `--no-save-video`, `--no-save-csv`, `--no-save-json` | desactivados | omitir salidas |
| `--list-only` | desactivado, solo lote | inspección sin inferencia |
| `--validate-full` | desactivado, con list-only | decodificar toda la entrada |
| `--min-videos` | 1, solo lote | mínimo válido; usar 3 para etapa B |

Se fija `batch=1`, `half=False`, `rect=False` (entrada cuadrada reproducible).
No se cambia la configuración entre videos. El calentamiento con una imagen
sintética utiliza la misma resolución que la ronda y no se incluye en sus tiempos.

## Resultados

Cada video obtiene `video_anotado.mp4`, `detecciones.csv` y `metricas.json`, salvo
salidas desactivadas. El lote produce `comparativa.csv`, `comparativa.md` y
`ejecucion.json` con validaciones, videos completados y tiempo de carga/calentamiento.

Se excluyen cajas no finitas o sin área antes de dibujar, exportar y contar.
JSON registra `discarded_invalid_boxes` y `discarded_invalid_boxes_by_class`;
CSV comparativo incluye el total descartado. Esta regla valida geometría, sin
corregir clases equivocadas ni determinar si una detección es verdadera.

Para auditar los archivos existentes sin ejecutar inferencia:

```bash
python scripts/verificar_ronda.py --results resultados --baseline docs/entradas_etapa_b.json
```

Comprueba CSV/JSON, geometría, decodificación completa del MP4, FPS, resolución,
duración y hashes de originales. Guarda `verificacion.json` y cinco muestras JPG
por video en `revision_visual/`. Requiere una ronda completa con stride 1 y las
tres salidas. En otras rondas omite `--baseline` si no existe un manifiesto previo
de sus entradas; en ese caso registra el hash actual sin afirmar que no cambiaron.

El MP4 usa códec `mp4v`, sin audio; conserva resolución, proporción y orden. Las
clases tienen colores consistentes mediante `Results.plot` de Ultralytics, con
etiqueta y confianza. Para dimensiones impares el codificador puede truncar: se
rechaza la exportación MP4 explícitamente y se recomienda convertir una copia o
usar `--no-save-video`.

Con `stride=2` y entrada de 30 FPS se escriben índices 0, 2, 4… a 15 FPS. La
duración se conserva aproximadamente, con diferencia máxima de un intervalo de
muestreo por redondeo al último fotograma. No se duplican imágenes ni detecciones
para aparentar mayor continuidad. `max-frames` genera una salida parcial y estado
`limited`; no debe confundirse con un procesamiento completo.

CSV contiene una fila por detección y estas columnas:

```text
video,frame_id,timestamp_seconds,class_id,class_name,confidence,x1,y1,x2,y2,center_x,center_y,width,height
```

Índices de fotograma originales desde cero, coordenadas en píxeles de la
resolución original. Un fotograma sin detecciones no genera filas; aun así se
contabiliza en métricas. Un CSV sin detecciones conserva su cabecera.

JSON registra ruta original, resolución, duración estimada, FPS nominales, códec,
fotogramas declarados/decodificados/inferidos/escritos, dispositivo, parámetros,
procedencia, clases, tiempos, FPS efectivos, detecciones por clase y advertencias.
Estados: `completed`, `limited`, `failed` e `interrupted`. Si hay un error o
interrupción dentro del bucle se cierran CSV y video y se guarda JSON parcial.
Los fallos previos al bucle se muestran en consola y en el reporte del lote.

## Rendimiento e interpretación

`source_fps` es la velocidad nominal del archivo. `effective_fps` es
fotogramas **inferidos** / tiempo total del bucle, que incluye decodificación,
inferencia, copia de cajas a CPU, dibujo, CSV y cierre de recursos. Excluye carga
del modelo, calentamiento, validación previa del lote y escritura final del JSON.
`inference_seconds` mide las llamadas a `predict`, incluidos preprocesamiento,
red y posprocesamiento; se sincroniza MPS para medir trabajo terminado.
`ejecucion.json` informa por separado la carga y el calentamiento compartidos.
El campo `processing_seconds` no representa todo el tiempo del comando de lote.

La comparación normaliza detecciones por cada 100 fotogramas inferidos. Las
detecciones acumuladas **no son jugadores únicos**, una confianza mayor no
equivale a precisión y más detecciones no prueban mayor calidad. No se estiman
mAP, precision ni recall sin anotaciones de referencia o revisión manual.
Las pruebas sintéticas confirman funcionamiento técnico, no exactitud en hockey
ni velocidad real con videos Full HD. No se promete procesamiento en tiempo real.

## Pruebas automatizadas

Todas las pruebas técnicas usan imágenes y videos sintéticos temporales; no
ocupan `videos/entrada` ni simulan resultados de partidos. Las unitarias usan un
detector de prueba para verificar el flujo; la integración carga los pesos reales
y realiza inferencia sobre una imagen vacía y un video sintético pequeño.

```bash
python -m pytest -m 'not integration' --basetemp=.cache/pytest/unit-manual -q
python -m pytest -m integration --basetemp=.cache/pytest/integration-manual -q
python -m pytest --basetemp=.cache/pytest/all-manual -q
```

El directorio `--basetemp` es exclusivo de pytest y se limpia al reutilizarlo:
nunca apuntes ese argumento a entradas ni resultados. Si MPS no es visible,
su prueba específica se marca omitida con el motivo; repetir fuera del sandbox
permite validar el hardware. Las pruebas de video real son una tercera categoría
que ahora también se ha ejecutado con los tres videos reales. La suite vigente
aprobó 43 pruebas (39 unitarias y 4 de integración MPS), incluidas cinco
regresiones para las cajas inválidas encontradas en la primera ejecución real.

## Problemas frecuentes

- **Python del sistema pide Xcode:** activa `.venv`; el Python local no necesita
  esas herramientas para ejecutar los wheels instalados.
- **PyTorch/torchvision o bibliotecas no importan:** confirma `.venv`, arquitectura
  `arm64` y `pip check`; reinstala desde `requirements.txt` dentro del entorno.
- **MPS no aparece:** revisa el diagnóstico en la terminal normal; el sandbox de
  Codex puede ocultarlo. `auto` registra CPU; `mps` exige GPU disponible.
- **Error durante operaciones MPS:** revisa `metricas.json`, repite explícitamente
  con CPU en otra carpeta y conserva ambos reportes. No activar fallback opaco.
- **Ultralytics rechaza los pesos:** usa la combinación fijada, verifica SHA y
  manifiesto; no cambies a un checkpoint de otra fuente ni un modelo de ejemplo.
- **Pesos faltantes:** `python -m src.modelo --download`. Si están corruptos, la
  verificación falla sin sobreescribirlos; respáldalos manualmente antes de descargar.
- **Video no abre o está incompleto:** usa la validación completa y revisa el
  comando FFmpeg que muestra el error. El contenedor MP4 no garantiza decodificación.
- **No se puede escribir el MP4:** elige una ruta vacía con permisos, usa
  `--no-save-video` o revisa `python -c 'import cv2; print(cv2.getBuildInformation())'`.
- **Carpeta de salida ocupada:** selecciona otra; no se elimina ni sobreescribe.
- **Falta de memoria:** mantén 640, batch 1 y FP32; cierra otras aplicaciones,
  reduce duración con `--max-frames` o frecuencia con `--stride`. No cargar todo el video.
- **Descarga sin red:** autoriza únicamente la descarga requerida y repítela;
  los pesos ya descargados se verifican sin red.

## Evaluación posterior

Tras confirmar los tres videos, valida todo, ejecuta la ronda común a 640 y
revisa las salidas junto con la comparación. La revisión visual debe observar
oclusiones, puck pequeño, movimiento y diferencias de cámara. Aumentar a 960
puede mejorar la representación de objetos pequeños, pero aumenta trabajo y
memoria: se propondrá tras medir 640, solicitando autorización antes de ejecutar.
Core ML queda como posibilidad futura, sin implementación en esta fase.

## Guía rápida de comandos

Con un video propio puedes generar un clip con las detecciones dibujadas y
tablas que indican cuántos jugadores aparecen y cuándo se ve el puck. Este
recorrido usa macOS con Apple Silicon y Python 3.12.

### 1. Abrir la rama de pruebas

Si ya tienes el proyecto, cambia a la rama desde la carpeta del repositorio.

```bash
git fetch origin
git switch pruebas/guia-rapida
```

Para empezar en otra Mac con acceso SSH al repositorio, clona directamente la rama.

```bash
git clone --branch pruebas/guia-rapida git@github.com:Alejandro1848/hockey-vision-features.git
cd hockey-vision-features
```

### 2. Preparar el entorno y el modelo

En una copia nueva, crea el entorno e instala las dependencias una vez.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

Si ya tenías el entorno instalado, basta con `source .venv/bin/activate`.
El primer comando siguiente descarga los pesos oficiales (unos 52 MB) o
verifica la copia local. El segundo muestra el dispositivo disponible y el
estado del modelo.

```bash
python -m src.modelo --download
python -m src.diagnostico
```

### 3. Procesar un clip y extraer sus variables

Desde la raíz del proyecto y con el entorno activado, ejecuta el bloque completo
en una misma terminal. El ejemplo usa `videos/entrada/videoplayback.mp4`. Si
tienes otro video, cambia solo `VIDEO`. Al empezar verás la ruta de la carpeta
de esta prueba, como `./resultados/prueba-A1B2C3`. Para procesar el video
completo, quita `--max-frames 30`.

```bash
VIDEO="videos/entrada/videoplayback.mp4"
mkdir -p resultados
SALIDA=$(mktemp -d ./resultados/prueba-XXXXXX)
echo "$SALIDA"
python -m src.inferencia --input "$VIDEO" --output "$SALIDA" --device auto --max-frames 30
```

Cuando termine la inferencia, genera las tablas en esa misma terminal para
usar la carpeta que acabas de crear.

```bash
python scripts/generar_features.py --results "$SALIDA"
```

### 4. Revisar lo que detectó el modelo

En esa misma terminal, abre el clip anotado y consulta el resumen de los
fotogramas procesados.

```bash
open "$SALIDA/video_anotado.mp4"
head -n 2 "$SALIDA/features/resumen_video.csv"
```

| Para responder esta pregunta | Abre este archivo dentro de la carpeta de salida |
|---|---|
| ¿Dónde dibujó el modelo cada caja y con qué confianza? | `detecciones.csv` |
| ¿Cuántos jugadores detectó en cada fotograma y dónde apareció el puck? | `features/features_fotograma.csv` |
| ¿En qué porcentaje de los fotogramas de cada segundo detectó el puck? | `features/features_segundo.csv` |
| ¿Qué mide cada variable y en qué unidades? | `features/diccionario_features.csv` |

Para comprobar la instalación con videos sintéticos, ejecuta `python -m pytest -q`.

<a id="5-pasar-de-píxeles-a-metros-con-una-homografía"></a>

### 5. Calibrate the rink and project positions in meters

A homography maps a pixel on the ice to a position on the rink. This example
projects the first three seconds of a clip. Run the following commands from
the repository root with the virtual environment active. Keep the same
terminal open so the commands share the video, calibration and output paths.

```bash
mkdir -p resultados
TRABAJO=$(mktemp -d ./resultados/homografia-XXXXXX)
echo "$TRABAJO"
FIN=3
```

#### Use the sample clip

If you have the original 1920 × 1080 `videoplayback.mp4`, the repository
includes a calibration for its first 15 seconds. The video and detections are
stored locally.

```bash
VIDEO="videos/entrada/videoplayback.mp4"
SALIDA="resultados/videoplayback_640"
CALIB="calibraciones/videoplayback_0_15s.json"
```

If that output folder already contains `detecciones.csv` and `metricas.json`
covering the first three seconds, go to [Check the saved calibration](#check-the-saved-calibration).
If you only have the video, generate detections for those three seconds
(180 frames at 59.94 FPS).

```bash
VIDEO="videos/entrada/videoplayback.mp4"
mkdir -p resultados
SALIDA=$(mktemp -d ./resultados/detecciones-XXXXXX)
echo "$SALIDA"
python -m src.inferencia --input "$VIDEO" --output "$SALIDA" --device auto --max-frames 180 --no-save-video
```

#### Mark a frame yourself

For your own clip, use the `VIDEO` and `SALIDA` from step 3. Choose an interval
with visible rink markings and at least two skaters for the distance calculation.
If your detections cover only 30 frames, repeat step 3 in a new output folder
without `--max-frames 30` to cover the interval. Set `FOTOGRAMA` to a frame in
that interval where you can see the markings. To practice on the sample clip,
use frame 0 and save your clicks in the new calibration file below.

```bash
CALIB="$TRABAJO/calibracion.json"
FOTOGRAMA=0
python -m src.calibracion_pista extraer --video "$VIDEO" --frame "$FOTOGRAMA" --salida "$TRABAJO/referencia.png"
python -m src.calibracion_pista marcar --video "$VIDEO" --frame "$FOTOGRAMA" --calibracion "$CALIB"
```

In the **Rink calibration** window, press **n** (next) or **p** (previous) until
the bottom bar shows the landmark you want and `Use: fit`.
**Check the name before each click.** Left-click the corresponding spot on the
ice, then use **n** or **p** to select the next name. Clicking again with the
same name selected moves that landmark.

![Frame 0 of the sample clip. Four numbered rings locate the two lines at the far boards, the near edge of the center circle and the far right neutral-zone faceoff spot.](docs/images/frame-0-rink-landmarks.jpg)

| Menu | Landmark on screen | Saved JSON key (`marca`) | Where to click in the original 1920 × 1080 frame |
|---|---|---|---|
| 4 | Right blue line at far boards | `azul_der_banda_lejano` | (1358, 507) · Follow the right blue line to the bottom of the yellow strip on the far boards. |
| 8 | Near edge of center circle | `circulo_central_linea_central_cercano` | (965, 848) · Where the red center line crosses the near edge of the center circle, beside the skates of white jersey 53. |
| 19 | Center line at far boards | `linea_central_banda_lejano` | (962, 510) · Where the red center line meets the ice at the base of the far boards. |
| 29 | Far right neutral-zone faceoff spot | `punto_neutral_der_lejano` | (1369, 562) · The center of the faint red faceoff dot just to the right of the far skater in white. |

> [!IMPORTANT]
> **How many landmarks per frame?** Four clearly identifiable points are enough
> to fit the homography. Spread them across the width and depth of the visible
> ice, with no three of the four on one straight line. If you see a fifth clear
> landmark, ideally away from the first four, select its name and press **r**
> until the bar shows `Use: check`. Clicking it gives you an independent check
> of the fit. With six clear landmarks, you can use five for fitting and one
> for checking. If a mark such as 29 is hidden or blurry, choose another one.
>
> **How often should I mark a frame?** Start with one clear frame per camera
> shot. The software follows camera motion to carry the calibration to nearby
> frames within that shot. If the overlay drifts off the painted lines during
> a pan or zoom, mark another frame in that stretch. After a camera cut,
> repeat `marcar` on a clear frame in the new shot using the same `CALIB` file.
>
> **For the three-second example**, start with frame 0. Check the center circle
> and blue lines at the beginning, middle and end of `tactica.mp4`. If they
> stay aligned throughout the shot, one calibrated frame is sufficient.

Press **s** to save, look for `Guardado:` and the file path in the terminal,
then press **q** to exit.

#### Check the saved calibration

Inspect the saved names and pixel coordinates, then generate the rink overlay.

```bash
python -m json.tool "$CALIB"
python -m src.calibracion_pista verificar --calibracion "$CALIB" --salida "$TRABAJO/verificacion"
open "$TRABAJO/verificacion"
```

Open the `plantilla_frame_*.jpg` for your frame. Look along the blue lines
and around the center circle, including stretches away from your clicks.
The two overlays below use the same four pixel coordinates. In the upper panel,
the point at the far right blue line is labeled **Tip of right goal crease**,
and the projected rink cuts across center ice. In the lower panel, correcting
the four names brings the center line and blue lines
closer to the painted markings. A gap is still visible along the center circle.

![Two overlays for frame 0 with English landmark labels. Incorrect names in the upper panel put a goal crease over center ice. The corrected names in the lower panel bring the overlay closer to the painted lines.](docs/images/frame-0-rink-overlays.jpg)

With four fitting points, even the incorrect labels in this example give a
fitting error of `0.000 m`. Use the overlay and the error reported for any
reserved mark to judge alignment. If the clicks look right but the names are
wrong, copy the JSON, correct the affected `marca` entries, and keep their
`u` and `v` coordinates. For example, change the label at (1369, 562) from
`punto_zona_der_lejano` to `punto_neutral_der_lejano`.
Set `CALIB` to the corrected copy and run `verificar` again.
If a click itself is misplaced, reopen `marcar` on that frame, select the
landmark by name, click its position again and save.

#### Project the trajectories

```bash
python -m src.proyeccion_tactica --resultados "$SALIDA" --calibracion "$CALIB" \
  --video "$VIDEO" --inicio-s 0 --fin-s "$FIN" --salida "$TRABAJO/tactica"
open "$TRABAJO/tactica/tactica.mp4"
```

In `tactica/trayectorias.csv`, use `x_m` and `y_m` for rows with
`calibration_valid = 1` and `dentro_pista = 1` to locate detections on the
ice. In `tactica/distancia_A_B.csv`, rows with `estado = ok` give the distance
in meters between the two selected skaters. [Calibration, tracking and player selection details (Spanish)](docs/proyeccion_tactica.md).
