## Advanced Traffic Sign Recognition System

Production-ready Flask web app for traffic sign detection, live processing preview, analytics, and export. Works with your `best.pt` Ultralytics YOLO model if available, otherwise falls back to a lightweight mock detector for demo/testing.

### Key Features
- Real-time processing preview on the web dashboard (upload or live camera)
- Saves a processed output video when upload processing completes
- Detection history stored in SQLite (`traffic_signs.db`) with analytics
- Speed monitoring simulation and environmental analysis
- Adjustable detection confidence from the UI
- Export latest detection logs as CSV

### Requirements
- Python 3.10+ (project tested on 3.13)
- Windows, macOS, or Linux

Install minimal dependencies (mock model, fast to set up):
```bash
pip install -r requirements.txt
```

Optional: Install full YOLO support (heavy; requires PyTorch):
```bash
pip install ultralytics torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
Adjust the CUDA index URL per your system/GPU.

### Quick Start (Windows, Git Bash)
```bash
# 1) Create and activate venv
python -m venv venv
source venv/Scripts/activate

# 2) Install minimal deps
pip install -r requirements.txt

# 3) Place your YOLO model file (optional)
#   - Put best.pt in the project root (already present here)

# 4) Run the app
python traffic_sign_system.py

# 5) Open the dashboard
#    http://localhost:5000
```

### Using the App
- Video Source
  - Upload: choose a video to process. The page streams processed frames live and, once complete, enables “Download Processed Video”.
  - Camera: choose “Live Camera” to view live capture and processing. No output file is saved for camera sessions.
- Detection Confidence
  - Defaults to 0.25 to improve sensitivity with real models. Adjust from the slider.
- Export Data
  - Click “Export Data” to download latest detection rows from SQLite.

### Output Files
- Processed video: `output_processed_<timestamp>.mp4` (for uploaded videos only)
- Database: `traffic_signs.db` (detections table)
- Logs: `server.log`

### API Reference
- GET `/` — Dashboard
- GET `/video_feed?source=upload|camera` — MJPEG stream
- POST `/upload_video` — multipart/form-data `video=@file.mp4`
- POST `/start_detection` — resumes processing
- POST `/pause_detection` — pauses processing
- POST `/stop_detection` — stops processing and closes writers
- POST `/update_confidence` — body: `{ "confidence": 0.25 }`
- GET `/api/status` — live status JSON
- GET `/api/export_data` — CSV of recent detections
- GET `/download_output` — download last processed output video (after upload processing finished)

### Model Loading
- If `best.pt` exists and `ultralytics` is installed, the app uses YOLO from Ultralytics.
- Otherwise it falls back to a built-in mock model (periodic fake detections) so the pipeline/UI remain testable.

### Configuration Tips
- Change default model path: in `traffic_sign_system.py`, class `AdvancedTrafficSignSystem(model_path="best.pt")`.
- Adjust initial confidence: global `confidence_threshold` near the top.

### Troubleshooting
- “Object of type bytes is not JSON serializable”
  - Handled by robust JSON sanitization. If you still see this, refresh the page or restart the server.
- Camera not opening
  - Ensure another app isn’t using the camera; try `source venv/Scripts/activate && python traffic_sign_system.py` in a fresh shell.
- No detections with your model
  - Lower confidence via the UI (try 0.25).
  - Confirm `best.pt` is compatible with Ultralytics and the installed PyTorch build.
  - Check `server.log` for model load errors.

### Development Notes
- App starts at `main()` in `traffic_sign_system.py`.
- Frontend is an inline HTML template; no extra static files required.
- Database schema is created automatically on first run.

### License
This project is provided as-is for educational and research purposes.


