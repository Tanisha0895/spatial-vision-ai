# Spatial Vision AI

Real-time assistive navigation from a single webcam: detects objects (YOLOv8), estimates how close
they are (MiDaS monocular depth), places them on a 3x3 grid, tells which way people are facing
and their apparent gender, and speaks a warning when something is very close.

## Setup (once)

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

The first run needs internet: it downloads YOLOv8n (~6 MB), YOLOv8n-pose (~7 MB) and MiDaS Small (~80 MB).

## Run

| Command | What starts |
| --- | --- |
| `python run.py` | **Everything on this laptop**: AI server + browser dashboard + webcam window + voice alerts. Use this for the demo. |
| `python run.py --standalone` | One program, no server: detection window + depth heatmap window + voice. Fallback if anything network-related misbehaves. |
| `python run.py --server-only` | Cloud / second laptop: AI server + dashboard only. Prints the address for the client. |
| `python run.py --client-only --server http://<IP>:8000` | Camera device: sends frames to that server and speaks the alerts. |

Options for any mode: `--camera 1` (other webcam or a video file), `--tts offline` (voice without internet),
`--model yolov8s.pt` (bigger detector), `--no-face-dir` (higher FPS),
`--gender-model googlenet` or `--gender-model none`.
Keys in the video window: **q** quits (`run.py` stops the server for you), **s** saves a screenshot
to the `screenshots/` folder.

Dashboard: http://127.0.0.1:8000 (opens automatically).

## Presentation mode: any phone, any network

```
python run.py --phone --backend onnx
```

Starts the AI server and a free public https link (Cloudflare quick tunnel, no account) with a QR code,
shown in the terminal and on http://127.0.0.1:8000/phone. Any phone - Android or iPhone, on any
network - scans it and the phone app opens in the browser. Nothing to install on the phone; no Wi-Fi,
firewall or certificate setup. The link changes every start. (`cloudflared` is downloaded once into tools/.)

## Distances in metres (Depth Anything V2 Metric)

Default depth model: Depth Anything V2 Metric Indoor Small (2024). It gives real metres for every pixel,
so the system warns about ANY obstacle in the walking path - walls, doors, cupboards - not only the
80 things YOLO can name ("Warning! obstacle ahead, 80 centimeters. Move left."). YOLO still names known
objects ("chair ahead, 1.1 meters"). Limits: VERY CLOSE < 1.2 m, MID RANGE < 2.5 m.
The model (~100 MB) downloads on the first run. The original MiDaS system: `--depth midas`.

Accuracy test with a tape measure (table + graph for the report, optional camera calibration):
```
python eval/eval_distance.py --webcam --save-scale
python eval/eval_distance.py --photos my_phone_photos      (file names like door_1.5m.jpg)
```

## End-Sem features

### C. Faster models (ONNX Runtime)

```
python export_onnx.py                 (once - writes yolov8n.onnx, yolov8n-pose.onnx, models/midas_small.onnx)
python run.py --backend onnx          (any mode accepts --backend onnx)
```

`export_onnx.py` also checks that the ONNX models give the same answers as PyTorch (it prints the agreement).

### B. WebSocket instead of HTTP POST

`python run.py --ws` - the client keeps one WebSocket open (`/ws`) instead of a new HTTP request per frame.
The phone apps always use the WebSocket. Measure both: `python eval/benchmark_transport.py`.

### A1. Phone app in the browser (no install)

1. Laptop: `python server.py --https --backend onnx` - it prints `PHONE APP  https://<laptop-ip>:8443/app`
2. Phone and laptop on the **same Wi-Fi** (a mobile hotspot from the phone also works).
3. Open that address in **Chrome** (Android) or **Safari** (iPhone).
   The certificate warning appears because the laptop made its own certificate:
   Chrome → *Advanced* → *Proceed to …*; Safari → *Show Details* → *visit this website*.
4. Press **START**, allow camera and microphone.

Use: tap anywhere = "where am I"; buttons PAUSE / VOICE; voice commands "where am I", "pause",
"resume", "repeat", "help". The phone speaks with its own voice and vibrates for VERY CLOSE objects.
HTTPS is needed only because browsers allow the camera only on secure pages.

### A2. Native Flutter app

See `flutter_app/README.md`. The laptop runs the normal server: `python server.py --backend onnx`
(plain `ws://`, port 8000, no certificate needed).

**Windows firewall:** the first time `server.py` starts, Windows asks whether Python may use the network -
tick **Private networks** and press *Allow*. If the phone cannot connect, this is the usual reason.

## How it works

```
webcam ─► client.py ──JPEG over HTTP POST──► server.py (FastAPI)
              ▲                                  │  spatial_core.py:
              │                                  │    YOLOv8n  -> boxes + labels
              │      detections + alert text     │    MiDaS    -> depth map
              └──────────────────────────────────┤    centre depth -> VERY CLOSE / MID / FAR
   alerts.py: gTTS + pygame voice,               │    3x3 grid cell, LEFT / AHEAD / RIGHT
   4 repeats, 5 s gap, 30 s cooldown             │  face_direction.py: FRONT/LEFT/RIGHT/BACK, UP/DOWN
                                                 │  gender.py: MALE / FEMALE (InsightFace)
                                                 └─► dashboard.html (live streams + telemetry)
```

| File | Role |
| --- | --- |
| `run.py` | One-command launcher (all modes above) |
| `spatial_core.py` | The AI pipeline - shared by server and standalone, so results are identical |
| `face_direction.py` | Face/body direction from YOLOv8n-pose keypoints + head tilt from YuNet |
| `gender.py` | Male/female from the face: InsightFace genderage (default) or GoogLeNet |
| `server.py` | FastAPI backend: `/process_frame`, dashboard, MJPEG streams, `/api/telemetry` |
| `client.py` | Webcam + on-screen overlay + voice; works with a remote (cloud) server |
| `alerts.py` | Alert sentence ("2 people on your left, ...") + throttling + gTTS/pygame/pyttsx3 voice |
| `drawing.py` | Boxes, grid and heatmap drawing (OpenCV only, so the client needs no AI libraries) |
| `main.py` | Standalone app (used by `run.py --standalone`) |
| `dashboard.html` | Browser dashboard (live feeds, sector radar, object list) |
| `eval/` | Benchmark scripts + measured results (see the metrics document) |
| `eval/evidence/` | Labelled example images ("screenshots") of every model's output |

## What replaced the old files

| Old file | Now |
| --- | --- |
| `spatial_pilot.py` | `main.py` / `run.py --standalone` |
| `server.py`, `server.2.py` | `server.py` (same dashboard, no longer freezes while processing) |
| `client.py`, `client.2.py`, `client..1.py` | `client.py` (one JSON format shared with the server) |

The old clients and servers each expected a different JSON format, so mixed pairs crashed or showed
nothing. Now one file (`spatial_core.py`) defines the format for everything.

## Reproduce the metrics

Download and extract (browser): [VOC 2007 test](https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip)
→ `data/voc_test/`, [VOC 2007 trainval](https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtrainval_06-Nov-2007.zip)
→ `data/voc_trainval/`. Then, from this folder:

```
pip install --no-deps facenet-pytorch
python eval/eval_yolo_voc.py --voc data/voc_test/VOCdevkit/VOC2007 --n 1000 --models yolov8n.pt yolov8s.pt yolov8m.pt yolov8l.pt --out eval/results_yolo_voc.json
python eval/eval_face_direction.py --voc data/voc_trainval/VOCdevkit/VOC2007 --split trainval --tune
python eval/eval_face_direction.py --voc data/voc_test/VOCdevkit/VOC2007 --split test
python eval/benchmark_speed.py --voc data/voc_test/VOCdevkit/VOC2007 --n 100
python eval/eval_faces_laptop.py all
python eval/eval_gender_lfw.py
python eval/make_evidence.py --voc data/voc_test/VOCdevkit/VOC2007
```

`eval_gender_lfw.py` downloads LFW (~270 MB) and its gender labels by itself the first time.
`eval_faces_laptop.py aflw` also prints the angle-wise table (15-degree steps of yaw).

Accuracy numbers come out the same (fixed seed, same data, same weights; tiny 3rd-decimal differences
are possible with other library versions or a GPU). Speed numbers depend on your hardware.

## Troubleshooting

- **Camera does not open** → `python run.py --camera 1`
- **No voice** → check internet for the Google voice, or use `--tts offline`
- **"Server did not start"** → read the error printed above it; first run needs internet for model downloads
- **Port 8000 busy** → `python run.py --port 8010`
- **Slow** → `--no-face-dir`, or run the server on a laptop with an NVIDIA GPU (`--server-only`)
