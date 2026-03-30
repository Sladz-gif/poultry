# 🐔🥚 Poultry Detection System

A unified YOLOv8-based computer vision model to detect, count and monitor
poultry birds and eggs in real time.

## Features
- Detects and counts **chickens, layers and eggs** in a single model
- Identifies **15 poultry conditions** including sick, dead, bleeding, stressed birds
- Real-time **ByteTrack tracking** with persistent bird IDs
- Live **health dashboard** overlay on video feed
- Built on **ChickMate** + custom egg detection dataset

## Classes (16 total)
| ID | Class | Category |
|----|-------|----------|
| 0 | --Sick Chicken | Sick |
| 1 | 500 gm | Healthy |
| 2 | Bad cover | Other |
| 3 | Bleeding | Sick |
| 4 | Chicken | Healthy |
| 5 | Dead chicken | Dead |
| 6 | Dirty collector | Other |
| 7 | Healthy Broiler | Healthy |
| 8 | Pendulous Crop | Sick |
| 9 | Poop chicken | Sick |
| 10 | Stressed chicken | Sick |
| 11 | Unhealthy eye | Sick |
| 12 | lethargic chicken | Sick |
| 13 | sick leg | Sick |
| 14 | slipped tendons | Sick |
| 15 | egg | Egg |

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```python
from ultralytics import YOLO
model = YOLO('weights/best.pt')
results = model('your_farm_video.mp4')
```

## Training
- Base model: YOLOv8s
- Chicken dataset: Poultry Detection for Counter (Roboflow)
- Egg dataset: EggDetection (Roboflow)
- Epochs: 100 | Image size: 640 | Batch: 16

## Built With
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ChickMate](https://github.com/Yashvin186/ChickMate)
- [Roboflow](https://roboflow.com)
