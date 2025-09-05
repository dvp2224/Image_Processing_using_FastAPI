# Image Classification & Object Detection API

This project provides two FastAPI-based APIs for image classification and object detection using state-of-the-art deep learning models. It is ideal for rapid prototyping, research, and building intelligent image-based applications.

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [File Structure](#file-structure)
- [Supported Models](#supported-models)
- [Model Comparison](#model-comparison)
- [Image Formats Supported](#image-formats-supported)
- [API Endpoints](#api-endpoints)
- [How to Run](#how-to-run)
- [Testing with cURL](#testing-with-curl)
- [Use Cases & Model Selection Guide](#use-cases--model-selection-guide)
- [Contributing](#contributing)
- [License](#license)

---

## Project Overview
This repository contains two API implementations:
- **main.py**: Basic image classification using ResNet50.
- **main1.py**: Advanced API supporting multiple classification models (ResNet50, MobileNetV2) and object detection using YOLOv8.

## Features
- Classify images using pre-trained models (ResNet50, MobileNetV2)
- Detect objects in images using YOLOv8
- Easy-to-use FastAPI endpoints
- Supports JPEG and PNG image formats

## File Structure
```
main.py      # Basic API: ResNet50 image classification
main1.py     # Advanced API: ResNet50, MobileNetV2, YOLOv8
yolov8n.pt   # YOLOv8 nano model weights
```

## Supported Models
| Model         | Type            | Description                  |
|--------------|-----------------|------------------------------|
| ResNet50      | Classification  | Deep CNN, high accuracy      |
| MobileNetV2   | Classification  | Lightweight, fast, mobile    |
| YOLOv8n       | Object Detection| Real-time, small, fast       |

## Model Comparison (Classification)
| Model        | Accuracy | Speed | Size   | Best Use Cases                |
|--------------|---------|-------|--------|-------------------------------|
| ResNet50     | High    | Medium| Large  | General images, high accuracy |
| MobileNetV2  | Medium  | Fast  | Small  | Mobile/web, speed, low power  |

## Image Formats Supported
- JPEG (.jpg, .jpeg)
- PNG (.png)

## API Endpoints

### Basic Version (`main.py`)
- `GET /` : Health check
- `POST /predict/` : Classify image using ResNet50

### Advanced Version (`main1.py`)
- `GET /` : Health check
- `POST /classify/` : Classify image (choose model)
- `POST /detect/` : Object detection with YOLOv8

## How to Run

### 1. Install Dependencies
```bash
pip install fastapi uvicorn tensorflow pillow ultralytics
```

### 2. Download YOLOv8 Weights
Place `yolov8n.pt` in the project directory (already included).

### 3. Start the API
#### Basic Version
```bash
python3 main.py
```
#### Advanced Version
```bash
python3 main1.py
```

## Testing with cURL

### Basic Classification (`main.py`)
```bash
curl -X POST "http://127.0.0.1:8000/predict/" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.jpg"
```

### Advanced Classification (`main1.py`)
```bash
curl -X POST "http://127.0.0.1:8000/classify/?model_name=resnet50" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.jpg"

curl -X POST "http://127.0.0.1:8000/classify/?model_name=mobilenet" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.png"
```

### Object Detection (`main1.py`)
```bash
curl -X POST "http://127.0.0.1:8000/detect/" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.jpg"
```

## Use Cases & Model Selection Guide
- **ResNet50**: Choose for high accuracy on diverse images, research, and when speed is not the primary concern.
- **MobileNetV2**: Choose for mobile/web apps, real-time inference, or when resources are limited.
- **YOLOv8n**: Use for fast, real-time object detection in images.

## Contributing
Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## License
This project is licensed under the MIT License.
