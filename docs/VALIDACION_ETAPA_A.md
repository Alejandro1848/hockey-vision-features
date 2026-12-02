# Validación de la etapa A

Fecha de preparación: 14 de octubre de 2026. **Etapa A terminada. Etapa B pendiente
de confirmación del usuario.** No se ha evaluado el detector con videos reales.

## Entorno comprobado

- MacBook Pro, identificador Mac17,2, Apple M5, 10 núcleos (4 rendimiento y 6 eficiencia).
- Memoria unificada: 16 GB, confirmada mediante `system_profiler`.
- macOS 26.6 (build 25G72), arquitectura del sistema e intérprete ARM64.
- Python 3.12.15 local en `.tools/python`, entorno aislado `.venv`.
- uv 0.13.1 ARM64, descargado de su repositorio oficial y conservado en `.tools`.
- Espacio disponible al diagnóstico final: aproximadamente 856 GiB.
- PyTorch 2.9.1, torchvision 0.24.1, Ultralytics 8.3.233, OpenCV 4.12.0.88,
  huggingface_hub 0.36.0, NumPy 2.2.6, pandas 2.3.3, pytest 9.0.1.
- Dependencias transitivas fijadas en `requirements.txt` (46 paquetes contando pip).
- `pip check`: **No broken requirements found**.

La comprobación general se conserva en [entorno.json](entorno.json).
El inventario no incluye identificadores privados del hardware.

## GPU y modelo

Fuera del sandbox: PyTorch reconoce MPS (`is_built=True`, `is_available=True`)
y una operación real con un tensor obtiene el valor esperado (`tensor_ok=True`).
La suite final registra `device=mps` en las pruebas de inferencia sintética.
Dentro del sandbox no se ve MPS: se comprobó también la alternativa CPU y se
documenta esa restricción. No se utilizó CUDA, FP16 ni fallback experimental.

Pesos oficiales de `SimulaMet-HOST/HockeyAI`, archivo
`HockeyAI_model_weight.pt`, descargados mediante `huggingface_hub`:

```text
Revisión: 438c4d6e430bcf0bb5eb048727fadac0cf6b1058
Tamaño: 52 109 323 bytes
SHA-256: 58ac4450b4bd2545aaff43812bd05171af3383f30195aab5e010571039cf6d90
```

El hash coincide con el publicado por Hugging Face. Se guarda el manifiesto junto
a los pesos y se verifica antes de cargar. La descarga se fija a esa revisión;
no se descargó el dataset. Ultralytics carga el checkpoint sin modificarlo.

Se inspeccionó un `DetectionModel` con siete clases, `depth_multiple=0.67` y
`width_multiple=0.75`, consistente con YOLOv8m. Los índices leídos son:

| Índice | Nombre exacto del checkpoint | Descripción |
|---|---|---|
| 0 | centriod | Center Ice |
| 1 | faceoff | Faceoff Dots |
| 2 | goal | Goal Frame |
| 3 | goalie | Goaltender |
| 4 | player | Players |
| 5 | puck | Puck |
| 6 | referee | Referee |

La inspección se conserva en [modelo_verificado.json](modelo_verificado.json).
El código mantiene las etiquetas originales en las detecciones y utiliza la
correspondencia descriptiva solo para el reporte comparativo.

## Pruebas ejecutadas y resultados

La suite final **aprobó sus 38 pruebas**, sin omisiones ni fallos, usando MPS
para las pruebas reales del detector y datos sintéticos temporales:

```bash
.venv/bin/python -m pytest --basetemp=.cache/pytest/all-final --junitxml=docs/pruebas_completas.xml -q
# 38 passed in 1.61s
```

Este comando se ejecutó fuera del sandbox con autorización para acceder a MPS.
El informe verificable está en [pruebas_completas.xml](pruebas_completas.xml),
incluidas propiedades que identifican el dispositivo empleado.

| Categoría | Resultado | Cobertura |
|---|---|---|
| Unitarias y flujo con detector simulado | 34 aprobadas | imports, configuración, dispositivos y fallback, rutas, códecs/metadatos, CSV/JSON, ausencia de detecciones, índices originales y timestamps, stride, límite de fotogramas, no sobrescritura, descarga de un único archivo, integridad, lotes, entradas corruptas y Ctrl+C |
| Integración con pesos y hardware reales | 4 aprobadas | existencia/revisión/hash oficiales, tensor MPS, carga/arquitectura/clases e inferencia sobre imagen sintética, video sintético real con MP4/CSV/JSON |
| Integración alternativa CPU en sandbox | 3 aprobadas; 1 omitida con motivo | MPS oculto por sandbox; modelo, imagen y video sintéticos funcionan en CPU |
| Inferencia y evaluación con hockey real | No ejecutadas | requiere tres videos colocados manualmente y confirmación |

También se ejecutaron suites separadas: unitarias (34 aprobadas) e integración
MPS (4 aprobadas). Los informes respectivos están en `pruebas_unitarias.xml`,
`pruebas_integracion.xml` y `pruebas_integracion_cpu.xml`. El informe completo es
la validación final posterior a las correcciones.

Se comprobó la ayuda CLI, el arranque directo de scripts, la compilación de
`src`/`tests`, la consistencia de dependencias y el listado de entrada vacía.
La inspección sin inferencia devuelve correctamente cero videos válidos y código
1 cuando se exige un mínimo de tres. Esto es lo esperado antes de incorporarlos.

## Problemas encontrados y correcciones

1. **No había Python utilizable:** `/usr/bin/python3` requería herramientas de
   desarrollo ausentes. Se creó Python ARM64 independiente dentro del proyecto,
   sin instalaciones globales ni cambios fuera del workspace.
2. **Red bloqueada por sandbox:** descargas de uv, Python, dependencias y pesos
   se completaron mediante ejecuciones autorizadas fuera del sandbox.
3. **MPS oculto dentro del sandbox:** se verificó hardware y detector fuera de él;
   se mantuvo el modo CPU como alternativa explícita o automática documentada.
4. **Etiquetas internas diferentes de las descriptivas:** la primera validación
   rechazaba los nombres del checkpoint. Se inspeccionaron y se añadió la
   correspondencia sin alterar pesos ni inventar índices.
5. **Configuración de Ultralytics:** inicialmente su directorio padre no existía
   y usó temporalmente `/tmp`; el proyecto ahora crea sus cachés antes de importar
   librerías y mantiene la configuración en `.cache/ultralytics`.
6. **Fixtures de pytest:** un primer ensayo falló porque no existía el padre de
   `--basetemp`. Se crea dentro del proyecto antes de las pruebas; las suites
   posteriores aprobaron completamente.
7. **Marcador de salida:** se verificó que `.gitkeep` no bloquee la primera ronda,
   manteniendo el rechazo de carpetas que contienen resultados existentes.

## Componentes y archivos preparados

- `src/configuracion.py`: valores iniciales, validación y argumentos compartidos.
- `src/modelo.py`: descarga oficial fijada, integridad, etiquetas, MPS y detector.
- `src/procesamiento_video.py`: descubrimiento, apertura, metadatos, validación
  completa y escritor MP4, con comandos FFmpeg concretos para copias compatibles.
- `src/exportacion.py`: CSV incremental y JSON estricto.
- `src/metricas.py`: FPS operativos y comparación CSV/Markdown normalizada.
- `src/inferencia.py`: streaming secuencial, progreso, salidas, métricas y cierre.
- `src/inferencia_batch.py`: validación previa, detector compartido, lotes
  secuenciales, continuidad ante errores y parada ante interrupciones.
- `src/diagnostico.py`: comprobación reproducible del entorno y pesos.
- `src/__init__.py`: configuración de cachés locales.
- `tests/`: fixtures sintéticas, 34 pruebas unitarias y 4 de integración.
- `requirements.in`, `requirements.txt`, `pytest.ini`, `.gitignore`, `README.md`.
- `models/`: checkpoint y manifiesto verificados.
- `videos/entrada/` y `resultados/`: preparados, sin videos ni resultados reales.

## Recepción de los tres videos y próximos pasos

Desde la carpeta del proyecto, coloca las entradas en `videos/entrada/`. Se
sugieren `hockey_test_01.mp4`, `hockey_test_02.mp4` y `hockey_test_03.mp4`.
MP4, MOV, WEBM, OGV, AVI, MKV, M4V, MPG y MPEG se admiten cuando OpenCV los
pueda decodificar. Recomendación: MP4/H.264, 1920×1080, 25/30/60 FPS y 30–60 s.

```bash
source .venv/bin/activate
python -m src.inferencia_batch --list-only --validate-full --min-videos 3
```

Después escribe: **«Ya coloqué los tres videos. Autorizo iniciar la etapa B.»**

La ronda autorizada utilizará 640, conf 0.25, stride 1, batch 1 y half False,
secuencialmente, con MPS si está disponible. El README incluye comandos completos
para inferencia individual y por lotes. Los FPS reales, las detecciones de
partidos y la evaluación comparativa están pendientes: la velocidad de la suite
y el funcionamiento sintético no constituyen una evaluación del modelo en hockey.
