
# AI Safety Monitoring
### Computer Vision for Industrial Workplace Safety

An AI-powered computer vision system designed to identify potentially unsafe activities in industrial environments through automated CCTV video analysis.

The project focuses on detecting smoking-related safety violations using deep learning and object tracking, helping industrial safety teams identify potential incidents and reduce reliance on manual video inspection.

## Overview

Industrial environments often contain restricted or high-risk areas where smoking can introduce serious safety hazards. Monitoring CCTV footage manually is time-consuming and difficult to scale.

**AI Safety Monitoring** explores how computer vision can automate this process through object detection, temporal tracking, and optional human-context filtering.

## Key Capabilities

- **AI-Based Detection:** Custom-trained YOLO26s model for detecting small objects in CCTV footage.
- **Small-Object Optimization:** Utilizes YOLO26's STAL (Small-Target-Aware Label Assignment) training approach.
- **Multi-Object Tracking:** ByteTrack associates detections across video frames to reduce duplicate counting.
- **Human Context Filtering:** Optional MediaPipe Pose integration to filter detections based on proximity to a person's mouth or hands.
- **Video Processing:** Processes uploaded images and videos, generates annotated outputs, and provides detection summaries.
- **Containerized Deployment:** Separates the web application and AI inference worker into independent Docker services.

## System Architecture

The deployment implementation separates application handling from AI inference, allowing each service to operate independently.

![AI Safety Monitoring - Docker Deployment Architecture](Assets/Linux%20Docker%20Compose%20AI%20Architecture.png)

## Why These Technologies

| Technology | Role |
|---|---|
| **[YOLO26s](https://docs.ultralytics.com/models/yolo26/)** | Cigarettes are tiny in CCTV footage (many bounding boxes below 70px) and easily hidden by hands or smoke. YOLO26's **STAL** (Small-Target-Aware Label Assignment) maintains small-object supervision during training. |
| **[ByteTrack](https://github.com/FoundationVision/ByteTrack)** | Tracks detected objects across frames to maintain consistent identities and reduce duplicate counting. |
| **MediaPipe Pose** | Optional human-context filtering gate, keeping detections near a tracked person's mouth or hands. `hand_landmarker.task` ships with the project but is currently unused. |
| **Flask / FastAPI** | Flask handles the web UI, while FastAPI provides the internal inference API in the deployment implementation. |
| **OpenCV** | Frame and video input/output, annotation, and image processing. |
| **PyTorch & Ultralytics** | Model training and inference runtime, with FP16 inference on CUDA. |
| **FFmpeg** | Re-encodes processed video output into browser-compatible `.mp4` format. |
| **Docker Compose** | Separates the web interface and AI inference into independent services (Deployment only). |

![Ultralytics YOLO26 COCO benchmark](Assets/mAP%20comparison%20%28yolo%20models%29.jpg)

*Ultralytics' official COCO benchmark — context for the YOLO26s model selection.*

## Model Training & Evaluation

Fine-tuned `yolo26s.pt` using the [training notebook](Yolo26s%20Training%20%28kaggle%29.ipynb) on Kaggle with two GPUs.

![Dataset overview](Assets/Dataset_overview.png)

| Configuration | Details |
|---|---|
| Dataset | [Cigarette Detection](https://platform.ultralytics.com/ahmed-aboubakr/datasets/cigarette-detection1) — 14,309 images: 12,259 train / 1,152 validation / 898 test |
| Resolution | 640×640 training, 1280×1280 inference |
| Epochs | 60 maximum, early-stopped at **37** |
| Model | YOLO26s — ~9.5M parameters, 20.8 GFLOPs |

## Repository Structure

```text
.
├── Assets/
├── Smoking_Detection_Prototype/     # Single-process Flask application
├── Smoking_detection_Deployment/    # Flask UI + AI Worker (Docker Compose)
├── Testing_Samples/                 # Sample images and videos
├── Yolo26s Training (kaggle).ipynb
└── .gitignore
```

## Quick Start

### Prototype

```bash
cd Smoking_Detection_Prototype/Flask_UI

pip install -r requirements.txt

python app.py
```

### Docker Deployment

**Prerequisites:**
- Docker and Docker Compose
- NVIDIA GPU with compatible drivers
- NVIDIA Container Toolkit (for GPU inference)

```bash
cd Smoking_detection_Deployment

docker compose up --build
```

## Project Scope

The current implementation focuses on smoking-related safety monitoring through cigarette detection and optional human-context filtering.

Its modular architecture provides a foundation for exploring broader industrial safety applications and additional computer vision-based hazard detection capabilities.
