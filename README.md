# Hockey Vision Features

Detect players, goalies, referees, the puck and rink markings in ice hockey footage with the HockeyAI YOLOv8m checkpoint. The Python commands stream local video one frame at a time, export detections and compute features per frame, per second and per video. A separate workflow uses rink landmarks to map skates and puck detections into meters, track skaters within a shot and measure the distance between two selected tracks. [Model repository](https://huggingface.co/SimulaMet-HOST/HockeyAI) · [Quickstart](#quickstart)

## Requirements and installation

The reference system is an ARM64 MacBook Pro with an Apple M5, 10 CPU cores, 16 GB of unified memory, macOS 26.6 and Python 3.12.15. The tested direct dependencies are PyTorch 2.9.1, torchvision 0.24.1, Ultralytics 8.3.233, OpenCV 4.12.0.88, huggingface_hub 0.36.0, NumPy 2.2.6, pandas 2.3.3 and pytest 9.0.1. The direct pins are in `requirements.in`. The full environment is pinned in `requirements.txt`.

Run commands from the repository root. With ARM64 Python 3.12 on your path, create a virtual environment and install binary wheels.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python --version
python -c 'import platform; print(platform.machine())'
```

On Apple Silicon, the architecture should read `arm64`. For an existing installation, activate its environment with `source .venv/bin/activate`. The reference machine also has a project-local Python and uv installation. If those tools are present, the equivalent setup is:

```bash
UV_CACHE_DIR="$PWD/.cache/uv" \
UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" \
UV_PYTHON_BIN_DIR="$PWD/.tools/bin" \
.tools/uv-aarch64-apple-darwin/uv venv --python cpython-3.12.15-macos-aarch64-none --seed .venv

UV_CACHE_DIR="$PWD/.cache/uv" \
.tools/uv-aarch64-apple-darwin/uv pip install --python .venv/bin/python --only-binary :all: -r requirements.txt
source .venv/bin/activate
```

The initial downloads require network access. The detection and projection workflows run locally once the environment and weights are ready. [uv Python installations](https://docs.astral.sh/uv/concepts/python-versions/)

## Project layout

| Location | Contents |
|---|---|
| `src/` | Inference, video I/O, diagnostics, tracking, calibration and tactical projection |
| `scripts/` | Feature extraction, verification and example-frame exports |
| `tests/` | Synthetic unit tests and integration tests using the official weights |
| `config/nhl_rink.json` | Rink dimensions, units, sources and calibration assumptions |
| `calibrations/` | Example keyframes and landmark observations for the reference clip |
| `models/` | Locally downloaded checkpoint and provenance manifest |
| `videos/input/` | User-supplied video files |
| `results/` | Per-run video, tables, reports and overlays |
| `docs/` | Illustrated examples, technical evidence and historical reports |
| `.venv/`, `.tools/`, `.cache/` | Local dependencies, tools and caches |

Git ignores video files, weights, results and local environments. Existing input videos under `videos/entrada/` and runs under `resultados/` can stay where they are. Set the input and results paths to those locations when using earlier runs. The English commands read the former detection filenames and Spanish calibration fields. New exports use English names. Historical reports retain their original artifact paths.

## Device and model

`--device auto` tests a tensor operation on Apple's Metal Performance Shaders (MPS) backend. If the test succeeds, inference runs on the GPU. Otherwise, automatic selection uses CPU and records the reason. Use `--device mps` to require a working GPU or `--device cpu` to select CPU explicitly. MPS can be hidden inside a sandbox. Check from a normal macOS terminal to verify hardware availability. [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)

```bash
python -m src.model --download
python -m src.model
python -c 'from src.model import probe_mps; print(probe_mps())'
python -m src.diagnostics
```

The download command fetches `HockeyAI_model_weight.pt` from `SimulaMet-HOST/HockeyAI` at revision `438c4d6e430bcf0bb5eb048727fadac0cf6b1058`. The reference file is 52,109,323 bytes and has SHA-256 `58ac4450b4bd2545aaff43812bd05171af3383f30195aab5e010571039cf6d90`. The adjacent JSON manifest records the source, revision, size and hashes. Rerunning the command verifies the local copy. The detector checks integrity before loading the weights. The pipeline uses the published checkpoint for inference.

| Index | Checkpoint label | Meaning |
|---|---|---|
| 0 | `centriod` | Center ice |
| 1 | `faceoff` | Faceoff dot |
| 2 | `goal` | Goal frame |
| 3 | `goalie` | Goaltender |
| 4 | `player` | Player |
| 5 | `puck` | Puck |
| 6 | `referee` | Referee |

The spelling `centriod` comes from the checkpoint. Detections and annotated frames preserve its class names. The batch comparison uses their descriptive labels.

## Input videos and batch validation

Place footage in `videos/input/`. A 30–60 second MP4/H.264 clip at 1920 × 1080 and 25, 30 or 60 FPS is a practical starting point. The pipeline also accepts MOV, WEBM, OGV, AVI, MKV, M4V, MPG and MPEG if the local OpenCV build can decode them. Audio is optional. Batch discovery scans the immediate directory and ignores extension case. Give each video a distinct filename stem.

For a comparison, include a wide side view with several skaters, a goalmouth sequence with occlusions and a faster sequence with camera changes. Footage sources include [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Videos_of_ice_hockey), [Pixabay](https://pixabay.com/videos/search/ice%20hockey/), [Pexels](https://www.pexels.com/search/videos/ice%20hockey/) and the [McGill Hockey Player Tracking Dataset](https://github.com/grant81/hockeyTrackingDataset). Check the terms and attribution for the footage you select.

```bash
python -m src.batch_inference --list-only --min-videos 3
python -m src.batch_inference --list-only --validate-full --min-videos 3
```

The first command checks metadata and decodes the first frame. The second decodes every frame. Both print JSON and exit with status 1 if fewer than three inputs are valid. Inference batches fully validate inputs before loading the detector. For a file OpenCV cannot decode, the error includes an FFmpeg command to create a compatible copy. If FFmpeg is installed, an example is:

```bash
ffmpeg -n -i 'videos/input/source.mov' -c:v libx264 -pix_fmt yuv420p -r 30 -c:a aac 'videos/input/compatible.mp4'
```

## Single and batch inference

```bash
python -m src.inference \
  --input videos/input/hockey_test_01.mp4 --output results/hockey_test_01 \
  --device auto --imgsz 640 --conf 0.25 --stride 1 \
  --save-video --save-csv --save-json
```

The output directory must be new or empty. For a shorter run use `--max-frames 30`. Use `--no-save-video` when only the tables are needed. The equivalent script entry point is `python src/inference.py`.

```bash
python -m src.batch_inference \
  --input videos/input --output results/batch_640 \
  --min-videos 3 --device auto --imgsz 640 --conf 0.25 --stride 1 \
  --save-video --save-csv --save-json
```

A batch loads and warms up the detector once, then processes inputs sequentially. Invalid videos and per-video inference errors are recorded. Processing can continue for the other videos when enough inputs pass validation. Ctrl+C interrupts the batch and saves available partial results. Exit codes are 0 for success, 1 for a failure and 130 for interruption. Use a fresh output folder for each run.

| Option | Default | Meaning |
|---|---|---|
| `--input` | Required for single video, `videos/input` for batches | Source file or batch directory |
| `--output` | `results/<stem>` for a single video, `results` for batches | Empty output directory |
| `--imgsz` | 640 | Square inference size, a positive multiple of 32 |
| `--conf` | 0.25 | Minimum confidence from 0 to 1 |
| `--device` | auto | auto, mps or cpu |
| `--stride` | 1 | Infer every nth original frame starting at index 0 |
| `--max-frames` | Unlimited | Maximum number of inferred frames |
| `--[no-]save-video`, `--[no-]save-csv`, `--[no-]save-json` | Enabled | Toggle each export |
| `--list-only`, `--validate-full` | Off | Inspect a batch or decode it fully during inspection |
| `--min-videos` | 1 | Minimum valid videos required for a batch |

The detector uses batch size 1, FP32 and square inputs (`half=False`, `rect=False`). Warmup uses a synthetic image of the requested size.

## Outputs and interpretation

- **annotated_video.mp4** is a silent, constant-rate `mp4v` video with boxes, labels and confidence. The original frame size, aspect ratio and order are preserved. With stride 2 and a 30 FPS source, frames 0, 2, 4 and so on are written at 15 FPS. Odd frame dimensions require conversion or `--no-save-video`.
- **detections.csv** contains one row per detection. Positions are pixels in the original frame. Zero-based frame IDs refer to the source video. A frame with no detections contributes to the metrics and feature table. A run with zero detections still produces the CSV header.
- **metrics.json** includes the input path, dimensions, codec, nominal FPS, frame counts, settings, device, model provenance, class totals, timings and warnings. Run states are `completed`, `limited`, `failed` and `interrupted`. The last two can include partial exports. The renderer, counters and CSV exclude nonfinite and zero-area boxes. Rejections are recorded in `discarded_invalid_boxes` and `discarded_invalid_boxes_by_class`.
- **comparison.csv**, **comparison.md** and **run.json** summarize a batch, including validation and shared model setup time. Comparison rates use detections per 100 inferred frames.

```text
video,frame_id,timestamp_seconds,class_id,class_name,confidence,x1,y1,x2,y2,center_x,center_y,width,height
```

OpenCV presentation timestamps are used when monotonic. Missing or nonmonotonic timestamps fall back to nominal frame timing with a warning. Variable-frame-rate footage is approximated in the constant-rate annotated export. Source FPS describes playback. Effective FPS is the number of inferred frames divided by time spent decoding, inferring, drawing, exporting and closing resources. Model loading, warmup, batch input validation and final JSON writing are timed separately or excluded. Inference timing includes preprocessing and postprocessing and synchronizes MPS.

Feature tables count visible detections. A player can be counted in many frames. Pixel distances and apparent speeds depend on zoom, camera motion and occlusion. Accuracy metrics such as precision, recall and mAP require labeled reference observations. The tactical workflow adds rink-plane coordinates and per-shot track IDs. The puck projection assumes the puck lies on the ice.

## Verification and reference runs

```bash
python scripts/verify_batch.py --results results/batch_640 --baseline docs/entradas_etapa_b.json
python -m pytest -m 'not integration' -q
python -m pytest -m integration -q
python -m pytest -q
```

The batch audit expects completed, stride-one videos with MP4, CSV and JSON exports. It checks geometry, timestamps, class counts, full video decoding, FPS, duration, output resolution and input hashes. It writes `verification.json` and five visual samples per video under `visual_review/`. Omit `--baseline` for different videos unless you have their original hash manifest. Unit tests use temporary fixtures. Integration tests load the real checkpoint on synthetic images and video. The MPS-specific test can be skipped when hardware is unavailable.

The original three-video benchmark processed 817 frames of 4K, 25 FPS footage at `imgsz=640` on MPS. The measured processing times were 22.85, 16.80 and 17.20 seconds, at 12.39, 16.19 and 15.23 effective FPS. The historical comparison and evaluation live under `resultados/` on the reference machine. Higher resolutions such as 960 and 1280 require separate measurement. Core ML was outside that benchmark. [Original environment validation (Spanish)](docs/VALIDACION_ETAPA_A.md)

## Troubleshooting

- **Installation or import fails.** Activate the ARM64 Python 3.12 environment and run `python -m pip check`. Use the pinned requirements inside that environment. The project-local Python is available on the reference machine.
- **MPS is unavailable or a GPU operation fails.** Run `python -m src.diagnostics` in a normal macOS terminal. Inspect `metrics.json` and choose a fresh output directory for a CPU comparison.
- **Weights are missing or fail verification.** Run `python -m src.model --download`. A corrupt local checkpoint fails verification. Back up the old checkpoint and manifest before downloading a new copy.
- **Video decoding or writing fails.** Validate the full input, check the codec and select a writable, empty output directory. To inspect the codecs in OpenCV, run `python -c 'import cv2; print(cv2.getBuildInformation())'`.
- **An output path is empty or points to the filesystem root.** Run the variable assignments and their commands in the same terminal. The quickstart creates a new directory inside the repository for each trial.
- **Memory is limited.** Start at 640 with batch size 1. Limit the number of inferred frames or increase the stride as needed.
- **Only three seconds appear in the tactical video.** The quickstart sets `END=3`. For a longer interval, increase the end time, generate detections covering that interval and mark any additional camera shots. The sample calibration covers only the first 15 seconds of its original video.

## Quickstart

Run these steps in one terminal from the repository root. You will need ARM64 Python 3.12 and a local hockey video. The example commands for opening a video or folder use macOS.

### 1. Open the testing branch

For an existing checkout:

```bash
git fetch origin
git switch pruebas/guia-rapida
```

For a new checkout on a machine with SSH access to the repository:

```bash
git clone --branch pruebas/guia-rapida git@github.com:Alejandro1848/hockey-vision-features.git
cd hockey-vision-features
```

### 2. Prepare the environment and model

In a fresh checkout, create the local environment and install the pinned dependencies. If you use the project-local Python on the reference Mac, add its executable directory to your shell with `export PATH="$PWD/.tools/python/cpython-3.12-macos-aarch64-none/bin:$PATH"` first.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

If your environment is already installed, activate it with `source .venv/bin/activate`. The first command below downloads the official weights (about 52 MB) or verifies the existing copy. The second reports the available device and model status.

```bash
python -m src.model --download
python -m src.diagnostics
```

### 3. Process a clip and extract features

Set `VIDEO` to your file. The example looks for the reference clip in the current input folder and also accepts its former location. Run the whole block in one terminal. Each run gets a fresh directory, and `echo` shows where to find it. Remove `--max-frames 30` for a full run.

```bash
VIDEO="videos/input/videoplayback.mp4"
if [ ! -f "$VIDEO" ] && [ -f "videos/entrada/videoplayback.mp4" ]; then
  VIDEO="videos/entrada/videoplayback.mp4"
fi
mkdir -p results
RUN=$(mktemp -d ./results/trial-XXXXXX)
echo "$RUN"
python -m src.inference --input "$VIDEO" --output "$RUN" --device auto --max-frames 30
```

Generate the feature tables from the detections you just saved.

```bash
python scripts/generate_features.py --results "$RUN"
```

### 4. Review the detections

```bash
open "$RUN/annotated_video.mp4"
head -n 2 "$RUN/features/video_summary.csv"
```

| Question | File inside the run directory |
|---|---|
| Where is each box and how confident was the detector? | `detections.csv` |
| How many players were detected per frame and where did the puck appear? | `features/frame_features.csv` |
| In what percentage of each second's frames was the puck detected? | `features/second_features.csv` |
| What does each feature measure and in which units? | `features/feature_dictionary.csv` |

To check the installation on synthetic clips and run the regression tests:

```bash
python -m pytest -x -q
```

### 5. Calibrate the rink and project positions in meters

A homography maps a pixel on the ice to a position on the rink. This example
projects the first three seconds of a clip. Run the following commands from
the repository root with the virtual environment active. Keep the same
terminal open so the commands share the video, calibration and output paths.

```bash
mkdir -p results
WORK=$(mktemp -d ./results/homography-XXXXXX)
echo "$WORK"
END=3
```

#### Use the sample clip

Keep `VIDEO` set as in step 3. The repository includes a calibration for the first 15 seconds of the original 1920 × 1080 `videoplayback.mp4`. The video and detections are
stored locally.

```bash
RUN="results/videoplayback_640"
if [ ! -d "$RUN" ] && [ -d "resultados/videoplayback_640" ]; then
  RUN="resultados/videoplayback_640"
fi
CALIBRATION="calibrations/videoplayback_0_15s.json"
```

If that output folder already contains `detections.csv` and `metrics.json` (or their earlier names `detecciones.csv` and `metricas.json`)
covering the first three seconds, go to [Check the saved calibration](#check-the-saved-calibration).
If you only have the video, generate detections for those three seconds
(180 frames at 59.94 FPS).

```bash
mkdir -p results
RUN=$(mktemp -d ./results/detections-XXXXXX)
echo "$RUN"
python -m src.inference --input "$VIDEO" --output "$RUN" --device auto --max-frames 180 --no-save-video
```

#### Mark a frame yourself

For your own clip, use the `VIDEO` and `RUN` from step 3 and skip the sample-specific assignments above. Choose an interval
with visible rink markings and at least two skaters for the distance calculation.
If your detections cover only 30 frames, repeat step 3 in a new output folder
without `--max-frames 30` to cover the interval. Set `FRAME` to a frame in
that interval where you can see the markings. To practice on the sample clip,
use frame 0 and save your clicks in the new calibration file below.

```bash
CALIBRATION="$WORK/calibration.json"
FRAME=0
python -m src.rink_calibration extract --video "$VIDEO" --frame "$FRAME" --output "$WORK/reference.png"
python -m src.rink_calibration mark --video "$VIDEO" --frame "$FRAME" --calibration "$CALIBRATION"
```

In the **Rink calibration** window, press **n** (next) or **p** (previous) until
the bottom bar shows the landmark you want and `Use: fit`.
**Check the name before each click.** Left-click the corresponding spot on the
ice, then use **n** or **p** to select the next name. Clicking again with the
same name selected moves that landmark.

![Frame 0 of the sample clip. Four numbered rings locate the two lines at the far boards, the near edge of the center circle and the far right neutral-zone faceoff spot.](docs/images/frame-0-rink-landmarks.jpg)

| Menu | Landmark on screen | Saved JSON key (`landmark`) | Where to click in the original 1920 × 1080 frame |
|---|---|---|---|
| 4 | Right blue line at far boards | `blue_line_right_boards_far` | (1358, 507) · Follow the right blue line to the bottom of the yellow strip on the far boards. |
| 8 | Near edge of center circle | `center_circle_edge_near` | (965, 848) · Where the red center line crosses the near edge of the center circle, beside the skates of white jersey 53. |
| 19 | Center line at far boards | `center_line_boards_far` | (962, 510) · Where the red center line meets the ice at the base of the far boards. |
| 29 | Far right neutral-zone faceoff spot | `neutral_spot_right_far` | (1369, 562) · The center of the faint red faceoff dot just to the right of the far skater in white. |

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
> repeat `mark` on a clear frame in the new shot using the same `CALIBRATION` file.
>
> **For the three-second example**, start with frame 0. Check the center circle
> and blue lines at the beginning, middle and end of `tactical.mp4`. If they
> stay aligned throughout the shot, one calibrated frame is sufficient.

Press **s** to save, look for `Saved:` and the file path in the terminal,
then press **q** to exit.

#### Check the saved calibration

Inspect the saved names and pixel coordinates, then generate the rink overlay.

```bash
python -m json.tool "$CALIBRATION"
python -m src.rink_calibration verify --calibration "$CALIBRATION" --output "$WORK/verification"
open "$WORK/verification"
```

Open the `overlay_frame_*.jpg` for your frame. Look along the blue lines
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
wrong, copy the JSON, correct the affected `landmark` entries, and keep their
`u` and `v` coordinates. For example, change the label at (1369, 562) from
`zone_spot_right_far` to `neutral_spot_right_far`.
Set `CALIBRATION` to the corrected copy and run `verify` again.
If a click itself is misplaced, reopen `mark` on that frame, select the
landmark by name, click its position again and save.

#### Project the trajectories

```bash
python -m src.tactical_projection --results "$RUN" --calibration "$CALIBRATION" \
  --video "$VIDEO" --start-s 0 --end-s "$END" --output "$WORK/tactical"
open "$WORK/tactical/tactical.mp4"
```

In `tactical/trajectories.csv`, use `x_m` and `y_m` for rows with
`calibration_valid = 1` and `inside_rink = 1` to locate detections on the
ice. The example ends at `END=3`. To project a longer interval, extend the detection run and calibration coverage before increasing `END`. In `tactical/distance_A_B.csv`, rows with `state = ok` give the distance
in meters between the two selected skaters. [Calibration, tracking and player selection details (Spanish)](docs/proyeccion_tactica.md).
