# Advanced Traffic Sign Recognition System - FIXED VERSION
# Complete implementation with proper video handling and processing

import os
import cv2
import numpy as np
import pandas as pd
import sqlite3
import threading
import time
import json
from datetime import datetime
from flask import Flask, render_template_string, jsonify, request, Response, send_file
import pyttsx3
from collections import defaultdict, deque
import queue
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _bytes_to_text(value):
    try:
        return value.decode('utf-8', errors='ignore')
    except Exception:
        return str(value)

def safe_jsonify(data):
    """Return a JSON Response that safely handles numpy and bytes types."""
    def make_json_safe(obj):
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        if isinstance(obj, (bytes, bytearray)):
            return _bytes_to_text(obj)
        if isinstance(obj, (list, tuple, set)):
            return [make_json_safe(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): make_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        try:
            return float(obj)
        except Exception:
            try:
                return str(obj)
            except Exception:
                return None
    try:
        return jsonify(make_json_safe(data))
    except Exception:
        # Fallback to manual Response
        return Response(json.dumps(make_json_safe(data)), mimetype='application/json')

class TrafficSignDatabase:
    """Database handler for traffic sign detections and analytics"""
    
    def __init__(self, db_path="traffic_signs.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Detection logs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                sign_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
                frame_number INTEGER,
                vehicle_speed REAL,
                environmental_condition TEXT,
                priority_level TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def log_detection(self, sign_type, confidence, bbox, frame_number, vehicle_speed, env_condition, priority):
        """Log a single detection to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO detections 
            (sign_type, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, frame_number, vehicle_speed, environmental_condition, priority_level)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (sign_type, confidence, bbox[0], bbox[1], bbox[2], bbox[3], frame_number, vehicle_speed, env_condition, priority))
        
        conn.commit()
        conn.close()
    
    def get_detection_stats(self):
        """Get comprehensive detection statistics"""
        conn = sqlite3.connect(self.db_path)
        
        # Sign type counts
        sign_counts = pd.read_sql_query('''
            SELECT sign_type, COUNT(*) as count, AVG(confidence) as avg_confidence
            FROM detections 
            GROUP BY sign_type 
            ORDER BY count DESC
        ''', conn)
        
        # Recent detections
        recent = pd.read_sql_query('''
            SELECT * FROM detections 
            ORDER BY timestamp DESC 
            LIMIT 100
        ''', conn)
        
        conn.close()
        return {
            'sign_counts': sign_counts.to_dict('records'),
            'recent_detections': recent.to_dict('records')
        }

class MockYOLOModel:
    """Mock YOLO model for demonstration when no real model is available"""
    
    def __init__(self):
        self.names = {
            0: 'stop',
            1: 'yield', 
            2: 'speed_limit_25',
            3: 'speed_limit_50',
            4: 'no_entry',
            5: 'warning',
            6: 'pedestrian_crossing'
        }
        self.frame_count = 0
    
    def __call__(self, frame, conf=0.5, verbose=False):
        """Simulate YOLO detection with mock results"""
        self.frame_count += 1
        
        # Create mock detections occasionally
        detections = []
        
        if self.frame_count % 30 == 0:  # Detection every 30 frames
            # Create a mock detection
            h, w = frame.shape[:2]
            
            # Random mock detection
            mock_detection = MockDetection(
                bbox=[w//4, h//4, 3*w//4, 3*h//4],
                confidence=np.random.uniform(0.6, 0.9),
                class_id=np.random.randint(0, len(self.names))
            )
            detections.append(MockResult([mock_detection]))
        else:
            detections.append(MockResult([]))
        
        return detections

class MockResult:
    """Mock result object for YOLO-like interface"""
    
    def __init__(self, boxes):
        self.boxes = MockBoxes(boxes) if boxes else None

class MockBoxes:
    """Mock boxes object"""
    
    def __init__(self, detections):
        self.detections = detections
    
    def __iter__(self):
        return iter(self.detections)

class MockDetection:
    """Mock detection object"""
    
    def __init__(self, bbox, confidence, class_id):
        self.xyxy = [np.array(bbox)]
        self.conf = [confidence]
        self.cls = [class_id]

class SignTracker:
    """Advanced sign tracking system"""
    
    def __init__(self, max_tracks=100, max_age=30):
        self.max_tracks = max_tracks
        self.max_age = max_age
        self.tracks = {}
        self.next_id = 1
        self.frame_count = 0
    
    def update(self, detections):
        """Update tracking with new detections"""
        self.frame_count += 1
        
        updated_detections = []
        
        for detection in detections:
            best_match = None
            best_distance = float('inf')
            
            bbox = detection['bbox']
            center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            
            # Find closest existing track
            for track_id, track in self.tracks.items():
                if track['sign_type'] == detection['sign_type']:
                    track_center = track['center']
                    distance = np.sqrt(
                        (center[0] - track_center[0])**2 + 
                        (center[1] - track_center[1])**2
                    )
                    
                    if distance < best_distance and distance < 100:
                        best_distance = distance
                        best_match = track_id
            
            if best_match:
                # Update existing track
                track = self.tracks[best_match]
                track['center'] = center
                track['last_seen'] = self.frame_count
                detection['track_id'] = best_match
            else:
                # Create new track
                track_id = self.next_id
                self.next_id += 1
                
                self.tracks[track_id] = {
                    'sign_type': detection['sign_type'],
                    'center': center,
                    'first_seen': self.frame_count,
                    'last_seen': self.frame_count
                }
                detection['track_id'] = track_id
            
            updated_detections.append(detection)
        
        # Remove old tracks
        self.tracks = {
            tid: track for tid, track in self.tracks.items()
            if self.frame_count - track['last_seen'] < self.max_age
        }
        
        return updated_detections

class EnvironmentalAnalyzer:
    """Analyze environmental conditions"""
    
    def __init__(self):
        self.conditions = {
            'lighting': 'day',
            'visibility': 'good',
            'weather': 'clear'
        }
    
    def analyze_frame(self, frame):
        """Analyze environmental conditions from frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Lighting analysis
        mean_brightness = np.mean(gray)
        if mean_brightness < 50:
            lighting = 'night'
        elif mean_brightness < 120:
            lighting = 'twilight'  
        else:
            lighting = 'day'
        
        # Visibility analysis
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 100:
            visibility = 'poor'
        elif laplacian_var < 500:
            visibility = 'fair'
        else:
            visibility = 'good'
        
        self.conditions = {
            'lighting': lighting,
            'visibility': visibility,
            'weather': 'clear'
        }
        
        return self.conditions

class SpeedAlertSystem:
    """Speed monitoring system"""
    
    def __init__(self):
        self.current_speed_limit = 50  # Default speed limit
        self.vehicle_speed = 45  # Simulated speed
        self.speed_history = deque(maxlen=10)
    
    def update_speed_limit(self, sign_type):
        """Extract speed limit from detected sign"""
        speed_mapping = {
            'speed_limit_20': 20,
            'speed_limit_25': 25,
            'speed_limit_50': 50,
            'speed_limit_80': 80
        }
        
        if sign_type in speed_mapping:
            self.current_speed_limit = speed_mapping[sign_type]
            return True
        return False
    
    def simulate_vehicle_speed(self):
        """Simulate vehicle speed changes"""
        change = np.random.normal(0, 2)
        self.vehicle_speed = max(0, min(120, self.vehicle_speed + change))
        self.speed_history.append(self.vehicle_speed)
        return self.vehicle_speed
    
    def check_speed_violation(self):
        """Check for speed violations"""
        current_speed = self.simulate_vehicle_speed()
        tolerance = 5
        
        violation = current_speed > self.current_speed_limit + tolerance
        
        return {
            'violation': violation,
            'current_speed': current_speed,
            'speed_limit': self.current_speed_limit,
            'violation_amount': max(0, current_speed - self.current_speed_limit),
            'severity': 'high' if violation and (current_speed - self.current_speed_limit) > 20 else 'medium' if violation else 'none'
        }

class AdvancedTrafficSignSystem:
    """Main traffic sign recognition system"""
    
    def __init__(self, model_path="best.pt"):
        self.model_path = model_path
        self.confidence_threshold = 0.5
        self.model = None
        self.is_model_loaded = False
        
        # Initialize subsystems
        self.database = TrafficSignDatabase()
        self.sign_tracker = SignTracker()
        self.env_analyzer = EnvironmentalAnalyzer()
        self.speed_system = SpeedAlertSystem()
        
        # Load model
        self.load_model(model_path)
        
        # Priority configuration
        self.priority_config = {
            'high': ['stop', 'yield', 'no_entry'],
            'medium': ['speed_limit_25', 'speed_limit_50', 'warning'],
            'low': ['pedestrian_crossing', 'information']
        }
        
        # Statistics
        self.frame_count = 0
        self.detection_count = 0
        self.start_time = time.time()
    
    def load_model(self, model_path):
        """Load YOLO model with fallback to mock model"""
        try:
            if os.path.exists(model_path):
                # Try to load real YOLO model
                try:
                    from ultralytics import YOLO
                    self.model = YOLO(model_path)
                    print(f"✅ Loaded YOLO model: {model_path}")
                    self.is_model_loaded = True
                    return True
                except ImportError:
                    print("⚠️ Ultralytics not available, using mock model")
                except Exception as e:
                    print(f"⚠️ Failed to load YOLO model: {e}, using mock model")
            else:
                print(f"⚠️ Model file not found: {model_path}, using mock model")
            
            # Fallback to mock model
            self.model = MockYOLOModel()
            print("✅ Using mock YOLO model for demonstration")
            self.is_model_loaded = True
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = MockYOLOModel()
            self.is_model_loaded = True
            return False
    
    def get_sign_priority(self, sign_type):
        """Determine priority level of detected sign"""
        for priority, signs in self.priority_config.items():
            if any(sign in sign_type.lower() for sign in signs):
                return priority
        return 'low'
    
    def process_frame(self, frame):
        """Process a single frame"""
        if not self.is_model_loaded or self.model is None:
            return self._get_empty_results()
        
        start_time = time.time()
        self.frame_count += 1
        
        # Environmental analysis
        env_conditions = self.env_analyzer.analyze_frame(frame)
        
        # Run detection
        try:
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            detections = []
            
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    for box in result.boxes:
                        # Extract detection data
                        if hasattr(box, 'xyxy'):
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], 'cpu') else box.xyxy[0]
                        else:
                            x1, y1, x2, y2 = box.xyxy[0]
                        
                        if hasattr(box, 'conf'):
                            confidence = float(box.conf[0].cpu().numpy() if hasattr(box.conf[0], 'cpu') else box.conf[0])
                        else:
                            confidence = float(box.conf[0])
                        
                        if hasattr(box, 'cls'):
                            class_id = int(box.cls[0].cpu().numpy() if hasattr(box.cls[0], 'cpu') else box.cls[0])
                        else:
                            class_id = int(box.cls[0])
                        
                        # Get class name
                        sign_type = self.model.names.get(class_id, f"sign_{class_id}")
                        
                        # Determine priority
                        priority = self.get_sign_priority(sign_type)
                        
                        detection = {
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'sign_type': str(sign_type),
                            'confidence': float(confidence),
                            'priority': str(priority)
                        }
                        
                        detections.append(detection)
                        
                        # Log to database
                        self.database.log_detection(
                            sign_type, confidence, [x1, y1, x2, y2],
                            self.frame_count, self.speed_system.vehicle_speed,
                            env_conditions['lighting'], priority
                        )
                        
                        self.detection_count += 1
                        
                        # Update speed limit if detected
                        if 'speed_limit' in sign_type.lower():
                            self.speed_system.update_speed_limit(sign_type)
            
        except Exception as e:
            print(f"Detection error: {e}")
            detections = []
        
        # Update tracking
        tracked_detections = self.sign_tracker.update(detections)
        
        # Speed system update
        speed_info = self.speed_system.check_speed_violation()
        
        # Calculate performance metrics
        processing_time = (time.time() - start_time) * 1000
        fps = 1 / (time.time() - start_time + 0.001)
        
        return {
            'detections': tracked_detections,
            'speed_info': speed_info,
            'environmental': env_conditions,
            'performance': {
                'fps': fps,
                'processing_time_ms': processing_time
            },
            'frame_number': self.frame_count
        }
    
    def _get_empty_results(self):
        """Return empty results when model is not loaded"""
        return {
            'detections': [],
            'speed_info': {
                'violation': False,
                'current_speed': 0,
                'speed_limit': 50,
                'violation_amount': 0,
                'severity': 'none'
            },
            'environmental': self.env_analyzer.conditions,
            'performance': {
                'fps': 0,
                'processing_time_ms': 0
            },
            'frame_number': self.frame_count
        }

# Flask Web Application
app = Flask(__name__)
traffic_system = None

# Global variables
uploaded_video_path = None
current_video_source = 'upload'
is_detection_active = True
confidence_threshold = 0.25
current_frame_data = None
output_video_writer = None
output_video_path = None
processing_complete = False

# HTML Template - Fixed to properly render without JavaScript code showing
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🚗 Advanced Traffic Sign Recognition System</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        
        .header {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            padding: 30px;
            border-radius: 20px;
            margin-bottom: 30px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            text-align: center;
        }
        
        .header h1 {
            color: #2c3e50;
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .controls-section {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            padding: 25px;
            border-radius: 20px;
            margin-bottom: 30px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        }
        
        .video-controls {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .control-group {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        
        .control-group label {
            font-weight: 600;
            color: #2c3e50;
        }
        
        .control-group select, .control-group input {
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 14px;
        }
        
        .btn {
            padding: 12px 24px;
            border: none;
            border-radius: 10px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            margin: 5px;
        }
        
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .btn-success {
            background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
            color: white;
        }
        
        .btn-warning {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }
        
        .btn-danger {
            background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
            color: white;
        }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 25px;
            margin-bottom: 30px;
        }
        
        .card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            padding: 25px;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        }
        
        .card h3 {
            color: #2c3e50;
            margin-bottom: 15px;
            font-size: 1.3em;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .video-container {
            text-align: center;
            position: relative;
        }
        
        #video-feed {
            max-width: 100%;
            border-radius: 15px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
            min-height: 300px;
            background: #f0f0f0;
        }
        
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            background: rgba(102, 126, 234, 0.05);
            transition: all 0.3s ease;
            cursor: pointer;
        }
        
        .upload-area:hover {
            background: rgba(102, 126, 234, 0.1);
            border-color: #764ba2;
        }
        
        .alert {
            padding: 15px;
            margin: 10px 0;
            border-radius: 10px;
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .alert-high {
            background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
            color: white;
        }
        
        .alert-medium {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }
        
        .alert-low {
            background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
            color: white;
        }
        
        .metric {
            font-size: 2.5em;
            font-weight: bold;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }
        
        .stat-item {
            text-align: center;
            padding: 15px;
            background: rgba(102, 126, 234, 0.1);
            border-radius: 10px;
        }
        
        .stat-value {
            font-size: 1.8em;
            font-weight: bold;
            color: #667eea;
        }
        
        .stat-label {
            font-size: 0.9em;
            color: #7f8c8d;
            margin-top: 5px;
        }
        
        .file-input {
            display: none;
        }
        
        .progress-bar {
            width: 100%;
            height: 8px;
            background: #e0e0e0;
            border-radius: 4px;
            overflow: hidden;
            margin: 10px 0;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            transition: width 0.3s ease;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1><i class="fas fa-car"></i> Advanced Traffic Sign Recognition System</h1>
            <p>Real-time detection with advanced features • Vehicle integration ready</p>
        </div>
        
        <div class="controls-section">
            <h3><i class="fas fa-cog"></i> System Controls</h3>
            
            <div class="video-controls">
                <div class="control-group">
                    <label for="video-source"><i class="fas fa-video"></i> Video Source</label>
                    <select id="video-source" onchange="changeVideoSource()">
                        <option value="upload" selected>📁 Upload Video File</option>
                        <option value="camera">📹 Live Camera</option>
                    </select>
                </div>
                
                <div class="control-group" id="upload-controls" style="display: block;">
                    <label for="video-file"><i class="fas fa-upload"></i> Upload Video</label>
                    <div class="upload-area" onclick="document.getElementById('video-file').click()">
                        <i class="fas fa-cloud-upload-alt" style="font-size: 2em; color: #667eea; margin-bottom: 10px;"></i>
                        <p>Click to upload video file</p>
                        <p style="font-size: 0.9em; color: #7f8c8d;">Supports: MP4, AVI, MOV, MKV</p>
                    </div>
                    <input type="file" id="video-file" class="file-input" accept="video/*" onchange="handleFileUpload(event)">
                </div>
                
                <div class="control-group">
                    <label for="detection-confidence"><i class="fas fa-bullseye"></i> Detection Confidence</label>
                    <input type="range" id="detection-confidence" min="0.1" max="1.0" step="0.05" value="0.25" onchange="updateConfidence(this.value)">
                    <span id="confidence-value">25%</span>
                </div>
            </div>
            
            <div class="video-controls">
                <button class="btn btn-success" onclick="startDetection()">
                    <i class="fas fa-play"></i> Start Detection
                </button>
                <button class="btn btn-warning" onclick="pauseDetection()">
                    <i class="fas fa-pause"></i> Pause
                </button>
                <button class="btn btn-danger" onclick="stopDetection()">
                    <i class="fas fa-stop"></i> Stop
                </button>
                <button class="btn btn-primary" onclick="exportData()">
                    <i class="fas fa-download"></i> Export Data
                </button>
                <button class="btn btn-primary" id="download-button" onclick="downloadOutput()" disabled>
                    <i class="fas fa-file-video"></i> Download Processed Video
                </button>
            </div>
        </div>
        
        <div class="grid">
            <div class="card">
                <h3><i class="fas fa-video"></i> Live Video Feed</h3>
                <div class="video-container">
                    <img id="video-feed" src="/video_feed" alt="Video feed loading...">
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-chart-line"></i> System Status</h3>
                <div id="system-status">
                    <p>Detection: <span id="detection-status">Active</span></p>
                    <p>Speed Monitor: <span id="speed-monitor">Active</span></p>
                    <p>Database: <span id="database-status">Connected</span></p>
                </div>
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-value" id="fps-counter">0</div>
                        <div class="stat-label">FPS</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="detection-count">0</div>
                        <div class="stat-label">Detections</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="processing-time">0ms</div>
                        <div class="stat-label">Processing</div>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-exclamation-triangle"></i> Active Alerts</h3>
                <div id="alerts-container">
                    <div class="alert alert-low">
                        <i class="fas fa-info-circle"></i>
                        System initialized successfully
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-tachometer-alt"></i> Speed Monitor</h3>
                <div id="speed-info">
                    <p>Current Speed: <span class="metric" id="current-speed">45</span> km/h</p>
                    <p>Speed Limit: <span class="metric" id="speed-limit">50</span> km/h</p>
                    <p>Status: <span id="speed-status">Normal</span></p>
                    <div class="progress-bar">
                        <div class="progress-fill" id="speed-progress" style="width: 45%"></div>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-chart-bar"></i> Detection Statistics</h3>
                <div id="detection-stats">
                    <p>Total Detections: <span class="metric" id="total-detections">0</span></p>
                    <p>Frames Processed: <span class="metric" id="frames-processed">0</span></p>
                    <p>Average FPS: <span class="metric" id="avg-fps">0</span></p>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-cloud-sun"></i> Environmental Conditions</h3>
                <div id="environmental-info">
                    <p>Lighting: <span id="lighting">Day</span></p>
                    <p>Visibility: <span id="visibility">Good</span></p>
                    <p>Weather: <span id="weather">Clear</span></p>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // Global variables
        let currentVideoSource = 'upload';
        let currentConfidence = 0.5;
        let isDetectionActive = true;
        let hasAnnouncedCompletion = false;
        
        // Initialize the interface
        document.addEventListener('DOMContentLoaded', function() {
            startStatusUpdates();
            const videoElement = document.getElementById('video-feed');
            videoElement.src = '/video_feed?source=upload&t=' + Date.now();
        });
        
        // Function to refresh video feed
        function refreshVideoFeed() {
            const videoElement = document.getElementById('video-feed');
            const currentSrc = videoElement.src;
            const newSrc = '/video_feed?t=' + Date.now() + '&source=' + currentVideoSource;
            
            // Only update if source changed or every 5 seconds
            if (!currentSrc.includes('/video_feed') || Math.random() < 0.01) {
                videoElement.src = newSrc;
            }
        }
        
        // Function to change video source
        function changeVideoSource() {
            const sourceSelect = document.getElementById('video-source');
            const uploadControls = document.getElementById('upload-controls');
            const videoElement = document.getElementById('video-feed');
            
            currentVideoSource = sourceSelect.value;
            
            if (sourceSelect.value === 'upload') {
                uploadControls.style.display = 'block';
                videoElement.src = '/video_feed?source=upload&t=' + Date.now();
            } else if (sourceSelect.value === 'camera') {
                uploadControls.style.display = 'none';
                videoElement.src = '/video_feed?source=camera&t=' + Date.now();
            }
        }
        
        // Function to handle file upload
        function handleFileUpload(event) {
            const file = event.target.files[0];
            if (file) {
                const formData = new FormData();
                formData.append('video', file);
                
                addAlert('Uploading video...', 'low');
                
                fetch('/upload_video', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        addAlert('Video uploaded successfully!', 'low');
                        // Update video feed to show uploaded video
                        const videoElement = document.getElementById('video-feed');
                        videoElement.src = '/video_feed?source=upload&t=' + Date.now();
                        currentVideoSource = 'upload';
                    } else {
                        addAlert('Failed to upload video: ' + data.error, 'high');
                    }
                })
                .catch(error => {
                    addAlert('Upload error: ' + error.message, 'high');
                });
            }
        }
        
        // Function to update detection confidence
        function updateConfidence(value) {
            currentConfidence = parseFloat(value);
            document.getElementById('confidence-value').textContent = Math.round(value * 100) + '%';
            
            fetch('/update_confidence', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({confidence: parseFloat(value)})
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    addAlert('Confidence updated to ' + Math.round(value * 100) + '%', 'low');
                }
            });
        }
        
        // Function to start detection
        function startDetection() {
            fetch('/start_detection', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        isDetectionActive = true;
                        addAlert('Detection started successfully!', 'low');
                        document.getElementById('detection-status').textContent = 'Active';
                    }
                });
        }
        
        // Function to pause detection
        function pauseDetection() {
            fetch('/pause_detection', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        isDetectionActive = false;
                        addAlert('Detection paused!', 'medium');
                        document.getElementById('detection-status').textContent = 'Paused';
                    }
                });
        }
        
        // Function to stop detection
        function stopDetection() {
            fetch('/stop_detection', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        isDetectionActive = false;
                        addAlert('Detection stopped!', 'medium');
                        document.getElementById('detection-status').textContent = 'Stopped';
                    }
                });
        }
        
        // Function to export data
        function exportData() {
            window.open('/api/export_data', '_blank');
        }

        // Download processed output
        function downloadOutput() {
            window.open('/download_output', '_blank');
        }
        
        // Add alerts function
        function addAlert(message, type) {
            const alertsContainer = document.getElementById('alerts-container');
            const alert = document.createElement('div');
            alert.className = 'alert alert-' + type;
            alert.innerHTML = '<i class="fas fa-info-circle"></i> ' + message;
            
            alertsContainer.insertBefore(alert, alertsContainer.firstChild);
            
            // Remove old alerts if too many
            if (alertsContainer.children.length > 5) {
                alertsContainer.removeChild(alertsContainer.lastChild);
            }
            
            // Auto-remove after 5 seconds
            setTimeout(function() {
                if (alert.parentNode) {
                    alert.parentNode.removeChild(alert);
                }
            }, 5000);
        }
        
        // Status updates
        function startStatusUpdates() {
            setInterval(function() {
                fetch('/api/status')
                    .then(response => response.json())
                    .then(data => {
                        updateStatusDisplay(data);
                    })
                    .catch(error => {
                        console.log('Status update error:', error);
                    });
            }, 1000);
        }
        
        function updateStatusDisplay(data) {
            // Update FPS and performance
            if (data.performance) {
                document.getElementById('fps-counter').textContent = Math.round(data.performance.fps || 0);
                document.getElementById('processing-time').textContent = Math.round(data.performance.processing_time_ms || 0) + 'ms';
            }
            
            // Update detection count
            if (data.statistics && data.statistics.live_stats) {
                document.getElementById('detection-count').textContent = data.statistics.live_stats.total_detections || 0;
                document.getElementById('total-detections').textContent = data.statistics.live_stats.total_detections || 0;
                document.getElementById('frames-processed').textContent = data.statistics.live_stats.frames_processed || 0;
                document.getElementById('avg-fps').textContent = Math.round(data.statistics.live_stats.avg_fps || 0);
            }
            
            // Update speed information
            if (data.speed_info) {
                document.getElementById('current-speed').textContent = Math.round(data.speed_info.current_speed || 0);
                document.getElementById('speed-limit').textContent = data.speed_info.speed_limit || '--';
                
                // Update speed status
                let speedStatus = 'Normal';
                if (data.speed_info.violation) {
                    speedStatus = data.speed_info.severity === 'high' ? 'High Violation' : 'Speed Violation';
                }
                document.getElementById('speed-status').textContent = speedStatus;
                
                // Update progress bar
                const speedProgress = document.getElementById('speed-progress');
                const currentSpeed = data.speed_info.current_speed || 0;
                const speedLimit = data.speed_info.speed_limit || 100;
                const percentage = Math.min((currentSpeed / speedLimit) * 100, 100);
                speedProgress.style.width = percentage + '%';
                
                // Change color based on violation
                if (data.speed_info.violation) {
                    speedProgress.style.background = 'linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%)';
                } else {
                    speedProgress.style.background = 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)';
                }
            }
            
            // Update environmental conditions
            if (data.environmental_conditions) {
                document.getElementById('lighting').textContent = data.environmental_conditions.lighting || 'Day';
                document.getElementById('visibility').textContent = data.environmental_conditions.visibility || 'Good';
                document.getElementById('weather').textContent = data.environmental_conditions.weather || 'Clear';
            }
            
            // Processing completion handling
            if (data.processing_complete) {
                const downloadBtn = document.getElementById('download-button');
                if (downloadBtn) downloadBtn.disabled = false;
                if (!hasAnnouncedCompletion) {
                    addAlert('Processing complete. You can download the processed video now.', 'low');
                    hasAnnouncedCompletion = true;
                }
            }

            // Update alerts for high priority detections
            if (data.detections && data.detections.length > 0) {
                for (let detection of data.detections) {
                    if (detection.priority === 'high') {
                        addAlert('High Priority: ' + detection.sign_type + ' detected!', 'high');
                    }
                }
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def dashboard():
    """Main dashboard page"""
    return HTML_TEMPLATE

@app.route('/video_feed')
def video_feed():
    """Video streaming route with proper video handling"""
    # Capture request args within the route context to avoid using request inside generator
    requested_source = request.args.get('source', current_video_source)

    def generate_frames(source_param):
        global current_video_source, uploaded_video_path, is_detection_active, confidence_threshold
        global traffic_system, output_video_writer, output_video_path, current_frame_data, processing_complete
        
        # Determine video source
        source = source_param or current_video_source
        
        # Initialize video capture
        cap = None
        
        if source == 'upload' and uploaded_video_path and os.path.exists(uploaded_video_path):
            print(f"📹 Opening uploaded video: {uploaded_video_path}")
            cap = cv2.VideoCapture(uploaded_video_path)
            processing_complete = False
            
            # Initialize output video writer
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                
                output_video_path = f"output_processed_{int(time.time())}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                output_video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
                print(f"📹 Output video writer initialized: {output_video_path}")
        else:
            print("📹 Opening camera feed")
            cap = cv2.VideoCapture(0)
            processing_complete = False
        
        if not cap or not cap.isOpened():
            print("❌ Failed to open video source")
            # Return error frame
            error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(error_frame, "VIDEO SOURCE NOT AVAILABLE", (100, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            ret, buffer = cv2.imencode('.jpg', error_frame)
            while True:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.1)
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    if source == 'upload':
                        # End processing when uploaded video finishes
                        processing_complete = True
                        break
                    else:
                        break
                
                frame_count += 1
                
                # Resize frame if too large
                height, width = frame.shape[:2]
                if width > 1280:
                    scale = 1280 / width
                    new_width = 1280
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                if is_detection_active and traffic_system:
                    try:
                        # Update confidence threshold
                        traffic_system.confidence_threshold = confidence_threshold
                        
                        # Process frame
                        results = traffic_system.process_frame(frame)
                        current_frame_data = results  # Store for API access
                        
                        # Draw detections
                        if 'detections' in results:
                            for detection in results['detections']:
                                bbox = detection['bbox']
                                sign_type = detection['sign_type']
                                confidence = detection['confidence']
                                priority = detection.get('priority', 'low')
                                
                                # Color based on priority
                                colors = {
                                    'high': (0, 0, 255),    # Red
                                    'medium': (0, 165, 255), # Orange
                                    'low': (0, 255, 0)       # Green
                                }
                                color = colors.get(priority, (255, 255, 255))
                                
                                # Draw bounding box
                                thickness = max(2, int(confidence * 4))
                                cv2.rectangle(frame, 
                                            (int(bbox[0]), int(bbox[1])), 
                                            (int(bbox[2]), int(bbox[3])), 
                                            color, thickness)
                                
                                # Draw label with background
                                label = f"{sign_type} ({confidence:.2f})"
                                if 'track_id' in detection:
                                    label += f" ID:{detection['track_id']}"
                                
                                # Calculate text size
                                (text_width, text_height), _ = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                                
                                # Draw background for text
                                cv2.rectangle(frame,
                                            (int(bbox[0]), int(bbox[1] - text_height - 10)),
                                            (int(bbox[0]) + text_width, int(bbox[1])),
                                            color, -1)
                                
                                # Draw text
                                cv2.putText(frame, label,
                                          (int(bbox[0]), int(bbox[1] - 5)),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        
                        # Draw information overlay
                        overlay_height = 150
                        overlay = np.zeros((overlay_height, frame.shape[1], 3), dtype=np.uint8)
                        overlay[:] = (0, 0, 0)  # Black background
                        
                        # Add semi-transparent overlay
                        alpha = 0.7
                        frame[0:overlay_height, 0:frame.shape[1]] = cv2.addWeighted(
                            frame[0:overlay_height, 0:frame.shape[1]], 1-alpha, overlay, alpha, 0)
                        
                        # Add system information
                        y_pos = 25
                        
                        # Status
                        status_text = "DETECTION ACTIVE" if is_detection_active else "DETECTION PAUSED"
                        status_color = (0, 255, 0) if is_detection_active else (0, 0, 255)
                        cv2.putText(frame, status_text, (10, y_pos), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                        
                        # Performance metrics
                        if 'performance' in results:
                            y_pos += 30
                            perf_text = f"FPS: {results['performance']['fps']:.1f} | Processing: {results['performance']['processing_time_ms']:.1f}ms"
                            cv2.putText(frame, perf_text, (10, y_pos), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Detection count
                        y_pos += 25
                        det_count = len(results.get('detections', []))
                        det_text = f"Detections: {det_count} | Confidence: {confidence_threshold:.2f}"
                        cv2.putText(frame, det_text, (10, y_pos), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Speed information
                        if 'speed_info' in results:
                            speed_info = results['speed_info']
                            y_pos += 25
                            speed_text = f"Speed: {speed_info['current_speed']:.0f} km/h"
                            if speed_info['speed_limit']:
                                speed_text += f" | Limit: {speed_info['speed_limit']} km/h"
                            
                            speed_color = (0, 0, 255) if speed_info.get('violation', False) else (0, 255, 0)
                            cv2.putText(frame, speed_text, (10, y_pos), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, speed_color, 1)
                        
                        # Video source info
                        y_pos += 25
                        source_text = f"Source: {source.upper()} | Frame: {frame_count}"
                        cv2.putText(frame, source_text, (10, y_pos), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                        
                    except Exception as e:
                        print(f"Processing error: {e}")
                        cv2.putText(frame, f"Processing Error: {str(e)}", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    # Add paused overlay
                    cv2.putText(frame, "DETECTION PAUSED", (50, 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Write frame to output video if recording
                if output_video_writer is not None:
                    output_video_writer.write(frame)
                
                # Encode frame to JPEG
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                ret, buffer = cv2.imencode('.jpg', frame, encode_param)
                
                if not ret:
                    continue
                
                # Yield frame
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                # Control frame rate
                time.sleep(0.033)  # ~30 FPS
        
        finally:
            if cap:
                cap.release()
            if output_video_writer:
                output_video_writer.release()
                print(f"✅ Output video saved: {output_video_path}")
    
    return Response(generate_frames(requested_source), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload_video', methods=['POST'])
def upload_video():
    """Handle video file upload"""
    global uploaded_video_path, current_video_source
    
    try:
        print("📁 Processing video upload...")
        
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'No video file provided'})
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        # Validate file type
        allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            return jsonify({'success': False, 'error': f'Invalid file type. Allowed: {", ".join(allowed_extensions)}'})
        
        # Create uploads directory
        os.makedirs('uploads', exist_ok=True)
        
        # Save file
        filename = f"uploaded_video_{int(time.time())}{file_ext}"
        filepath = os.path.join('uploads', filename)
        
        print(f"💾 Saving video to: {filepath}")
        file.save(filepath)
        
        # Verify file was saved
        if os.path.exists(filepath):
            file_size = os.path.getsize(filepath)
            print(f"✅ Video saved successfully. Size: {file_size} bytes")
            
            uploaded_video_path = filepath
            current_video_source = 'upload'
            
            return jsonify({
                'success': True,
                'message': f'Video uploaded successfully: {filename}',
                'filename': filename,
                'size': file_size
            })
        else:
            return jsonify({'success': False, 'error': 'Failed to save file'})
    
    except Exception as e:
        print(f"❌ Upload error: {str(e)}")
        return jsonify({'success': False, 'error': f'Upload failed: {str(e)}'})

@app.route('/api/status')
def api_status():
    """API endpoint for system status"""
    global current_frame_data, is_detection_active, confidence_threshold
    global uploaded_video_path, traffic_system, processing_complete, output_video_path
    
    if not traffic_system:
        return jsonify({'error': 'System not initialized'})
    
    # Get system statistics
    try:
        statistics = traffic_system.database.get_detection_stats()
        
        # Build comprehensive status
        status = {
            'detection_active': is_detection_active,
            'confidence_threshold': confidence_threshold,
            'video_source': 'upload' if uploaded_video_path else 'camera',
            'processing_complete': processing_complete,
            'output_video_path': output_video_path if processing_complete else None,
            'performance': {
                'fps': 0,
                'processing_time_ms': 0
            },
            'speed_info': {
                'current_speed': traffic_system.speed_system.vehicle_speed,
                'speed_limit': traffic_system.speed_system.current_speed_limit,
                'violation': False,
                'severity': 'none'
            },
            'environmental_conditions': traffic_system.env_analyzer.conditions,
            'statistics': {
                'live_stats': {
                    'total_detections': traffic_system.detection_count,
                    'frames_processed': traffic_system.frame_count,
                    'avg_fps': traffic_system.frame_count / max(1, time.time() - traffic_system.start_time),
                    'system_uptime_seconds': time.time() - traffic_system.start_time
                },
                'database_stats': statistics
            },
            'detections': []
        }
        
        # Add current frame data if available
        if current_frame_data:
            status['performance'] = current_frame_data.get('performance', status['performance'])
            status['speed_info'] = current_frame_data.get('speed_info', status['speed_info'])
            status['environmental_conditions'] = current_frame_data.get('environmental', status['environmental_conditions'])
            status['detections'] = current_frame_data.get('detections', [])
        
        # Sanitize any non-JSON-serializable values recursively
        def make_json_safe(obj):
            if isinstance(obj, (str, int, float, bool)) or obj is None:
                return obj
            if isinstance(obj, (list, tuple, set)):
                return [make_json_safe(x) for x in obj]
            if isinstance(obj, dict):
                return {str(k): make_json_safe(v) for k, v in obj.items()}
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, (np.ndarray,)):
                return obj.tolist()
            try:
                return float(obj)
            except Exception:
                try:
                    return str(obj)
                except Exception:
                    return None

        return safe_jsonify(status)
        
    except Exception as e:
        print(f"Status error: {e}")
        return jsonify({'error': f'Status error: {str(e)}'})

@app.route('/download_output')
def download_output():
    """Download the last processed output video"""
    global output_video_path, processing_complete
    try:
        if processing_complete and output_video_path and os.path.exists(output_video_path):
            return send_file(output_video_path, as_attachment=True)
        return jsonify({'error': 'No processed video available yet'})
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'})

@app.route('/start_detection', methods=['POST'])
def start_detection():
    """Start detection process"""
    global is_detection_active
    is_detection_active = True
    return jsonify({'success': True, 'message': 'Detection started'})

@app.route('/pause_detection', methods=['POST'])
def pause_detection():
    """Pause detection process"""
    global is_detection_active
    is_detection_active = False
    return jsonify({'success': True, 'message': 'Detection paused'})

@app.route('/stop_detection', methods=['POST'])
def stop_detection():
    """Stop detection process"""
    global is_detection_active, output_video_writer
    is_detection_active = False
    
    # Close video writer if active
    if output_video_writer:
        output_video_writer.release()
        output_video_writer = None
    
    return jsonify({'success': True, 'message': 'Detection stopped'})

@app.route('/update_confidence', methods=['POST'])
def update_confidence():
    """Update confidence threshold"""
    global confidence_threshold
    
    try:
        data = request.get_json()
        confidence_threshold = data.get('confidence', 0.5)
        return jsonify({'success': True, 'message': f'Confidence updated to {confidence_threshold:.2f}'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/export_data')
def export_data():
    """Export detection data as CSV"""
    if not traffic_system:
        return jsonify({'error': 'System not initialized'})
    
    try:
        # Get detection data from database
        conn = sqlite3.connect(traffic_system.database.db_path)
        df = pd.read_sql_query('''
            SELECT timestamp, sign_type, confidence, vehicle_speed, 
                   environmental_condition, priority_level, frame_number
            FROM detections 
            ORDER BY timestamp DESC 
            LIMIT 1000
        ''', conn)
        conn.close()
        
        # Convert to CSV
        csv_data = df.to_csv(index=False)
        
        from flask import make_response
        response = make_response(csv_data)
        response.headers['Content-Type'] = 'text/csv'
        response.headers['Content-Disposition'] = 'attachment; filename=traffic_sign_detections.csv'
        
        return response
    
    except Exception as e:
        return jsonify({'error': f'Export failed: {str(e)}'})

def main():
    """Main application entry point"""
    global traffic_system
    
    try:
        print("🚀 Initializing Advanced Traffic Sign Recognition System...")
        
        # Initialize traffic system with mock model
        traffic_system = AdvancedTrafficSignSystem("best.pt")
        
        print("✅ Traffic Sign Recognition System initialized")
        print("📊 Dashboard available at: http://localhost:5000")
        print("🎯 Features enabled:")
        print("  ✅ Real-time video processing")
        print("  ✅ Speed monitoring")
        print("  ✅ Sign tracking")
        print("  ✅ Environmental analysis")
        print("  ✅ Database logging")
        print("  ✅ Video upload support")
        print("  ✅ Output video recording")
        
        # Start Flask app
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please check your setup and try again.")

if __name__ == "__main__":
    main()