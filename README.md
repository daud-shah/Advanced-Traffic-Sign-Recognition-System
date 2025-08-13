# 🚦 Advanced Traffic Sign Recognition System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3.x-lightgrey)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8.x-orange)](https://opencv.org/)
[![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-green)](https://ultralytics.com/yolo)

A production-ready Flask web application for real-time traffic sign detection with analytics, designed to work with YOLO models (fallback to mock detector included).

![Dashboard Preview](assets/dashboard-preview.png) *Example: Live dashboard with detection overlay*

## 🔍 Features

### Core Functionality
- **Real-time processing** (webcam or uploaded videos)
- **Interactive dashboard** with live video feed
- **SQLite database** for detection logging
- **Export detections** as CSV

### Advanced Modules
- 🎯 Sign tracking across frames
- 🚨 Speed limit violation alerts
- 🌧️ Environmental condition analysis (lighting/visibility)
- 📊 Performance monitoring (FPS/processing time)

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- Windows/macOS/Linux

### Quick Start
```bash
# 1. Clone repo
git clone https://github.com/yourusername/traffic-sign-recognition.git
cd traffic-sign-recognition

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) For YOLO support:
pip install ultralytics torch torchvision

# 5. Run!
python traffic_sign_system.py
```
Access the dashboard at: `http://localhost:5000`

## 🖥️ Usage

### Video Sources
- **Upload**: Process pre-recorded videos (saves annotated output)
- **Camera**: Live detection from webcam

### Dashboard Controls
- Adjust detection confidence threshold
- Start/Pause/Stop processing
- Export detection logs
- Download processed videos

## 🛠️ Project Structure
```
traffic_sign_system/
├── main.py                # Flask application entry point
├── requirements.txt       # Core dependencies
├── traffic_signs.db       # SQLite database (auto-created)
│
├── assets/                # Sample images/videos
├── utils/                 # Helper modules
│   ├── database.py        # Database handler
│   ├── tracker.py         # Sign tracking logic
│   └── analyzer.py        # Environmental analysis
│
└── outputs/               # Processed videos (auto-created)
```

## 🚧 Current Limitations
- Mock detector has low accuracy (replace with your `best.pt` YOLO model)
- Web streaming may lag on low-end devices
- Limited to common traffic sign types

## 📈 Future Improvements
- [ ] Add TensorRT optimization for YOLO
- [ ] Implement proper video buffering
- [ ] Expand supported sign classes
- [ ] Dockerize application

## 🤝 Contributing
Pull requests are welcome! For major changes, please open an issue first.

## 📜 License
MIT License - See [LICENSE](LICENSE) for details.

---
```

### Key Features:
1. **Visual Appeal**: Shields badges and clean structure
2. **Transparency**: Dedicated "Limitations" section
3. **Actionable**: Clear installation/usage instructions
4. **Growth-Oriented**: Future improvements list
5. **Professional**: Consistent formatting and emoji use

Would you like me to:
- Add a "Troubleshooting" section?
- Include sample detection videos/GIFs?
- Customize the tech stack badges further?
