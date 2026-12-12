import os
import sys
import cv2
import argparse
import time
import numpy as np
import threading
from queue import Queue, Empty
from fastapi import FastAPI, Response, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
import uvicorn
import shutil
from typing import Optional, List
import serial
import glob

# 自动寻找香橙派上的 USB 串口设备
ports = glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*')
stm32_ser = None

if ports:
    port_name = ports[0] # 自动取系统分配的串口号
    try:
        stm32_ser = serial.Serial(port_name, 115200, timeout=0.1)
        print(f"✅ STM32 串口初始化成功，自动连接至: {port_name}")
    except Exception as e:
        print(f"❌ STM32 串口打开失败 ({port_name}): {e}")
else:
    print("❌ 未找到任何 USB 串口设备，请检查 STM32 是否插好")

last_fall_status = False
# Import shared utilities
from py_utils.pose_utils import (
    PoseHelper, post_process_pose, draw_pose, CLASSES,
    post_process_pose_fast, draw_pose_fast, draw_pose_fast_states,
)
from py_utils.fall_detect import (
    Tracker as FallTracker,
    PostureState,
    STATE_COLORS,
    extract_features,
    classify_posture,
    should_alert,
    get_cfg_dict as fall_get_cfg,
    set_cfg as fall_set_cfg,
    draw_state_overlay,
)
try:
    from rknnlite.api import RKNNLite
    RKNN_LITE_AVAILABLE = True
except ImportError:
    RKNN_LITE_AVAILABLE = False
    print("Warning: RKNN-Toolkit-Lite2 not available, using fallback")

# Constants
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = (640, 640)  # (width, height)

def load_classes(path):
    pass # Pose model only has 'person' by default, does not support dynamic categories

# Dynamic configuration parameters
class DetectionConfig:
    def __init__(self):
        self.obj_thresh = 0.25
        self.nms_thresh = 0.45
        self.camera_id = 1
        self.video_path = None
        self.lock = threading.Lock()

    def update(self, obj_thresh, nms_thresh):
        with self.lock:
            self.obj_thresh = obj_thresh
            self.nms_thresh = nms_thresh

    def update_camera_id(self, camera_id):
        with self.lock:
            self.camera_id = camera_id

    def update_video_path(self, video_path):
        with self.lock:
            self.video_path = video_path

    def get(self):
        with self.lock:
            return self.obj_thresh, self.nms_thresh

    def get_config(self):
        with self.lock:
            return {
                "obj_thresh": self.obj_thresh,
                "nms_thresh": self.nms_thresh,
                "camera_id": self.camera_id,
                "video_path": self.video_path
            }

det_config = DetectionConfig()

# --- Video analysis core components ---
UPLOAD_DIR = "workspace/uploads"
OUTPUT_DIR = "workspace/outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

class VideoAnalyzer:
    def __init__(self, model=None, co_helper=None):
        self.model = model
        self.co_helper = co_helper
        self.is_processing = False
        self.progress = 0
        self.current_video = ""
        self.error_msg = ""
        self._stop_event = threading.Event()
        self._thread = None

    def set_engine(self, model, co_helper):
        self.model = model
        self.co_helper = co_helper

    def start_analysis(self, input_path, output_path):
        if self.is_processing:
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._process_video, args=(input_path, output_path))
        self._thread.daemon = True
        self._thread.start()
        return True

    def _process_video(self, input_path, output_path):
        self.is_processing = True
        self.progress = 0
        self.error_msg = ""
        self.current_video = os.path.basename(input_path)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            self.error_msg = f"Error: Cannot open video {input_path}"
            self.is_processing = False
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            self.error_msg = "Error: Invalid total frames"
            self.is_processing = False
            cap.release()
            return

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break

                # Inference pipeline
                if self.model and self.co_helper:
                    processed_img = preprocess_frame(frame, self.co_helper)
                    outputs = self.model.run(processed_img)
                    
                    if outputs is not None:
                        obj, nms = det_config.get()
                        boxes = post_process_with_thresh(outputs, obj, nms)
                        if boxes is not None and len(boxes) > 0:
                            draw_pose(frame, boxes, self.co_helper)

                out.write(frame)
                frame_idx += 1
                self.progress = int((frame_idx / total_frames) * 100)
                
                # Sleep briefly to yield execution and prevent freezing the web API
                time.sleep(0.001)
                
        except Exception as e:
            self.error_msg = f"Process error: {str(e)}"
        finally:
            cap.release()
            out.release()
            self.is_processing = False
            if not self.error_msg:
                self.progress = 100

    def stop(self):
        self._stop_event.set()

video_analyzer = VideoAnalyzer()

# --- FastAPI core components ---
app = FastAPI(title="reComputer RK-CV Web Preview (RK3576)")

@app.get("/api/config")
async def get_config():
    obj, nms = det_config.get()
    return {"obj_thresh": obj, "nms_thresh": nms}

@app.post("/api/config")
async def update_config(config: dict):
    det_config.update(config.get("obj_thresh", 0.25), config.get("nms_thresh", 0.45))
    return {"status": "success"}

# --- Fall detection API ---
@app.get("/api/tracks")
async def get_tracks():
    """List of currently active tracked objects"""
    out = []
    for t in fall_tracker.tracks:
        out.append({
            "id": int(t.id),
            "state": t.state.value,
            "time_in_state": int(t.time_in_state),
            "alerted": bool(t.alerted),
            "bbox": [int(v) for v in t.box],
        })
    return {"count": len(out), "tracks": out}

@app.get("/api/alerts")
async def get_alerts(limit: int = 50):
    """Recent alert logs (reverse chronological order)"""
    with fall_alerts_lock:
        items = list(fall_alerts_log)[:max(1, min(limit, 200))]
    return {"count": len(items), "alerts": items}

@app.post("/api/alerts/clear")
async def clear_alerts():
    """Clear alert log and reset alerted flag for all tracks"""
    with fall_alerts_lock:
        fall_alerts_log.clear()
    for t in fall_tracker.tracks:
        t.alerted = False
    return {"status": "cleared"}

@app.get("/api/fall_config")
async def get_fall_config():
    """Read all fall detection thresholds"""
    return fall_get_cfg()

@app.post("/api/fall_config")
async def update_fall_config(config: dict):
    """Update fall detection thresholds; keys are case-insensitive, e.g.:
       {"fallen_alert_frames": 30, "fall_velocity_thresh": 25}"""
    try:
        fall_set_cfg(**config)
    except KeyError as e:
        return {"status": "error", "message": str(e)}
    return {"status": "updated", "config": fall_get_cfg()}

# --- Video analysis API ---
@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "status": "uploaded"}

@app.get("/api/video/list")
async def list_videos():
    uploads = os.listdir(UPLOAD_DIR)
    outputs = os.listdir(OUTPUT_DIR)
    return {"uploads": uploads, "outputs": outputs}

@app.post("/api/video/analyze")
async def analyze_video(filename: str = Form(...)):
    input_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="Video not found")
    
    # Get video resolution to generate output filename
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open video file")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    # Format output filename: original_name_widthxheight_results.mp4
    name_base = os.path.splitext(filename)[0]
    output_filename = f"{name_base}_{width}x{height}_results.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    success = video_analyzer.start_analysis(input_path, output_path)
    if success:
        return {"status": "started", "output": output_filename}
    else:
        return {"status": "error", "message": "Already processing another video"}

@app.get("/api/video/status")
async def get_analysis_status():
    return {
        "is_processing": video_analyzer.is_processing,
        "progress": video_analyzer.progress,
        "current_video": video_analyzer.current_video,
        "error": video_analyzer.error_msg
    }

@app.get("/api/video/download/{filename}")
async def download_video(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, media_type='video/mp4', filename=filename)

# Global variables for accessing model and helper in API endpoints
_global_model = None
_global_co_helper = None

@app.post("/api/models/yolov8_pose/predict")
async def predict(
    file: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
    timestamp: Optional[float] = Form(None),
    realtime: Optional[bool] = Form(False),
    conf: Optional[float] = Form(None),
    iou: Optional[float] = Form(None)
):
    if _global_model is None or _global_co_helper is None:
        return {"success": False, "message": "Model not initialized"}

    try:
        img = None
        source_info = ""

        # 1. Priority: if an image is uploaded
        if file:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            source_info = "uploaded image"

        # 2. Priority: if a video is uploaded with a timestamp
        elif video:
            # Save temporary video file
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(await video.read())
                tmp_path = tmp.name
            
            cap = cv2.VideoCapture(tmp_path)
            if cap.isOpened():
                if timestamp is not None:
                    # Seek to specified time (milliseconds)
                    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ret, frame = cap.read()
                if ret:
                    img = frame
                    source_info = f"video frame at {timestamp if timestamp else 0}s"
                cap.release()
            os.unlink(tmp_path)

        # 3. Priority: realtime parameter or no file uploaded, use current camera frame
        if img is None:
            img = frame_buffer.get_raw_frame()
            source_info = "realtime camera frame"

        if img is None:
            return {"success": False, "message": "No valid input source found (image, video, or camera)"}

        h, w = img.shape[:2]

        # Preprocess
        input_img = preprocess_frame(img, _global_co_helper)

        # Inference
        outputs = _global_model.run(input_img)

        # Use request parameters or global config
        current_obj_thresh, current_nms_thresh = det_config.get()
        target_conf = conf if conf is not None else current_obj_thresh
        target_iou = iou if iou is not None else current_nms_thresh

        # Post-processing (vectorized version)
        boxes = post_process_pose_fast(outputs,
                                       obj_thresh=target_conf,
                                       nms_thresh=target_iou)

        predictions = []
        if boxes is not None and len(boxes) > 0:
            # Draw on the original frame returned (for video stream display)
            draw_pose(img, boxes, _global_co_helper)
            
            for box in boxes:
                real_box = _global_co_helper.get_real_box(box)
                real_kp = _global_co_helper.get_real_keypoint(box.keypoint)
                
                # Convert keypoint format to serializable list
                keypoints_list = []
                for i in range(17):
                    keypoints_list.append({
                        "x": float(real_kp[i][0]),
                        "y": float(real_kp[i][1]),
                        "conf": float(real_kp[i][2])
                    })

                predictions.append({
                    "class": CLASSES[box.classId],
                    "confidence": float(box.score),
                    "box": {
                        "x1": int(real_box[0]),
                        "y1": int(real_box[1]),
                        "x2": int(real_box[2]),
                        "y2": int(real_box[3])
                    },
                    "keypoints": keypoints_list
                })

        # --- TERMINAL OUTPUT FOR DEBUGGING ---
        # if boxes is not None and len(boxes) > 0:
        #     print("\n========== YOLOv8-Pose Detection Results ==========", flush=True)
        #     for i, box in enumerate(boxes):
        #         real_box = _global_co_helper.get_real_box(box)
        #         real_kp = _global_co_helper.get_real_keypoint(box.keypoint)
        #         class_name = CLASSES[box.classId] if box.classId < len(CLASSES) else f"Class {box.classId}"
        #         
        #         print(f"  - Obj {i}: Class={class_name}, Score={box.score:.4f}", flush=True)
        #         print(f"    Box: [{real_box[0]:.1f}, {real_box[1]:.1f}, {real_box[2]:.1f}, {real_box[3]:.1f}]", flush=True)
        #         print(f"    Keypoints:", flush=True)
        #         for j in range(17):
        #             print(f"      KP {j}: x={real_kp[j][0]:.1f}, y={real_kp[j][1]:.1f}, conf={real_kp[j][2]:.4f}", flush=True)
        #     print("===================================================\n", flush=True)
            
        return {
            "success": True,
            "source": source_info,
            "predictions": predictions,
            "image": {
                "width": w,
                "height": h
            }
        }
    except Exception as e:
        return {"success": False, "message": str(e)}

class FrameBuffer:
    def __init__(self):
        self.frame = None
        self.raw_frame = None  # New: save raw BGR frame for API inference
        self.lock = threading.Lock()

    def set_frame(self, frame, raw_frame=None):
        with self.lock:
            self.frame = frame
            if raw_frame is not None:
                self.raw_frame = raw_frame

    def get_frame(self):
        with self.lock:
            return self.frame

    def get_raw_frame(self):
        with self.lock:
            return self.raw_frame.copy() if self.raw_frame is not None else None

frame_buffer = FrameBuffer()

# === Global objects for fall detection ===
from collections import deque
fall_tracker = FallTracker()
fall_alerts_log = deque(maxlen=200)
fall_alerts_lock = threading.Lock()

@app.get("/api/video_feed")
async def video_feed():
    MJPEG_FPS = 20.0
    FRAME_INTERVAL = 1.0 / MJPEG_FPS
    def generate():
        last_ts = 0.0
        while True:
            now = time.time()
            wait = FRAME_INTERVAL - (now - last_ts)
            if wait > 0:
                time.sleep(wait)
            last_ts = time.time()
            frame_bytes = frame_buffer.get_frame()
            if frame_bytes is None:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/")
async def index():
    # Get camera_id and video_path status from config
    config = det_config.get_config() if hasattr(det_config, 'get_config') else {}
    camera_id = config.get("camera_id", 1)
    video_path = config.get("video_path", None)
    
    # Dynamically generate tab HTML
    if video_path:
        # When video parameter is passed, only show Real-time Detection
        tabs_html = """
          <div class="tabs">
            <div class="tab active" onclick="showTab('realtime')">Real-time Detection</div>
          </div>
        """
        realtime_html = """
          <div id="realtime" class="tab-content active">
            <div class="video-box">
              <img id="streamImg" src="/api/video_feed" style="max-width: 100%; height: auto;">
            </div>
            
            <div class="controls">
              <div class="control-group">
                <label>Confidence Threshold (置信度阈值)</label>
                <div class="slider-container">
                  <input type="range" id="confSlider" min="0.01" max="1.0" step="0.01" value="0.25">
                  <span id="confValue" class="value-display">0.25</span>
                </div>
              </div>
              
              <div class="control-group">
                <label>IOU Threshold (NMS 阈值)</label>
                <div class="slider-container">
                  <input type="range" id="iouSlider" min="0.01" max="1.0" step="0.01" value="0.45">
                  <span id="iouValue" class="value-display">0.45</span>
                </div>
              </div>
            </div>
          </div>
        """
        analysis_active = ""
        analysis_style = "display: none;"
    elif camera_id == -1:
        # Only show Local Video Analysis
        tabs_html = """
          <div class="tabs">
            <div class="tab active" onclick="showTab('analysis')">Local Video Analysis</div>
          </div>
        """
        realtime_html = ""
        analysis_active = "active"
        analysis_style = ""
    else:
        # Show all, default Real-time Detection
        tabs_html = """
          <div class="tabs">
            <div class="tab active" onclick="showTab('realtime')">Real-time Detection</div>
            <div class="tab" onclick="showTab('analysis')">Local Video Analysis</div>
          </div>
        """
        realtime_html = """
          <div id="realtime" class="tab-content active">
            <div class="video-box">
              <img id="streamImg" src="/api/video_feed" style="max-width: 100%; height: auto;">
            </div>
            
            <div class="controls">
              <div class="control-group">
                <label>Confidence Threshold (置信度阈值)</label>
                <div class="slider-container">
                  <input type="range" id="confSlider" min="0.01" max="1.0" step="0.01" value="0.25">
                  <span id="confValue" class="value-display">0.25</span>
                </div>
              </div>
              
              <div class="control-group">
                <label>IOU Threshold (NMS 阈值)</label>
                <div class="slider-container">
                  <input type="range" id="iouSlider" min="0.01" max="1.0" step="0.01" value="0.45">
                  <span id="iouValue" class="value-display">0.45</span>
                </div>
              </div>
            </div>
          </div>
        """
        analysis_active = ""
        analysis_style = ""

    status_panel_html = """
          <div class="status-panel">
            <div class="status-col">
              <h3>Active Tracks</h3>
              <table><thead><tr>
                <th>ID</th><th>State</th><th>Frames</th><th>Alert</th>
              </tr></thead><tbody id="tracksTbody">
                <tr><td colspan="4" style="color:#888;">—</td></tr>
              </tbody></table>
            </div>
            <div class="status-col">
              <h3>Recent Alerts
                <button class="btn btn-sm" onclick="clearAlerts()">Clear</button>
              </h3>
              <ul id="alertsList" class="alerts-list"></ul>
            </div>
          </div>
    """

    return Response(content=f"""
    <html>
      <head>
        <title>reComputer RK-CV Web Preview</title>
        <style>
          body {{ background-color: #1a1a1a; color: white; text-align: center; font-family: sans-serif; margin: 0; padding: 20px; }}
          .container {{ max-width: 1200px; margin: 0 auto; }}
          .video-box {{ margin: 20px auto; display: inline-block; border: 5px solid #333; border-radius: 10px; overflow: hidden; background: #000; width: 100%; max-width: 800px; }}
          .controls {{ background: #2a2a2a; padding: 20px; border-radius: 10px; display: inline-block; text-align: left; min-width: 400px; vertical-align: top; margin: 10px; }}
          .control-group {{ margin-bottom: 15px; }}
          .control-group label {{ display: block; margin-bottom: 5px; font-weight: bold; }}
          .slider-container {{ display: flex; align-items: center; gap: 15px; }}
          input[type=range] {{ flex-grow: 1; cursor: pointer; }}
          .value-display {{ min-width: 50px; font-family: monospace; background: #444; padding: 2px 8px; border-radius: 4px; text-align: center; }}
          h1 {{ color: #00e676; }}
          .tab-container {{ margin-top: 30px; }}
          .tabs {{ display: flex; justify-content: center; margin-bottom: 20px; border-bottom: 2px solid #333; }}
          .tab {{ padding: 10px 30px; cursor: pointer; border-bottom: 3px solid transparent; transition: 0.3s; font-weight: bold; }}
          .tab.active {{ border-bottom-color: #00e676; color: #00e676; }}
          .tab-content {{ display: none; }}
          .tab-content.active {{ display: block; }}
          .video-analysis {{ text-align: left; background: #2a2a2a; padding: 20px; border-radius: 10px; margin: 10px; }}
          .btn {{ background: #00e676; color: #000; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold; margin: 5px; }}
          .btn:hover {{ background: #00c853; }}
          .btn:disabled {{ background: #555; cursor: not-allowed; }}
          .progress-container {{ width: 100%; background: #444; border-radius: 10px; margin: 15px 0; height: 20px; position: relative; overflow: hidden; }}
          .progress-bar {{ height: 100%; background: #00e676; width: 0%; transition: 0.3s; }}
          .progress-text {{ position: absolute; width: 100%; text-align: center; top: 0; left: 0; line-height: 20px; font-size: 12px; font-weight: bold; color: #fff; text-shadow: 1px 1px 2px #000; }}
          table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
          th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #444; }}
          th {{ color: #888; }}
          .status-panel {{ display: flex; gap: 20px; justify-content: center; margin-top: 20px; flex-wrap: wrap; }}
          .status-col {{ background: #2a2a2a; padding: 18px; border-radius: 10px; min-width: 380px; text-align: left; }}
          .status-col h3 {{ margin: 0 0 10px 0; color: #00e676; display: flex; justify-content: space-between; align-items: center; }}
          .status-col table {{ width: 100%; }}
          .status-col td.alert {{ color: #ff5252; font-weight: bold; }}
          .status-col td.state-fallen, .status-col td.state-falling {{ color: #ff5252; font-weight: bold; }}
          .status-col td.state-standing {{ color: #00e676; }}
          .status-col td.state-sitting, .status-col td.state-crouching {{ color: #ffca28; }}
          .btn-sm {{ padding: 3px 10px; font-size: 12px; }}
          .alerts-list {{ list-style: none; padding: 0; margin: 0; max-height: 220px; overflow-y: auto; }}
          .alerts-list li {{ padding: 6px 10px; margin: 4px 0; background: #4a1a1a; border-left: 4px solid #ff5252; border-radius: 4px; font-family: monospace; font-size: 13px; }}
          .alerts-list li:empty {{ display: none; }}
          .alerts-list .empty {{ color: #888; background: transparent; border: none; text-align: center; font-style: italic; }}
        </style>
      </head>
      <body>
        <div class="container">
          <h1>reComputer RK-CV Web Preview</h1>
          
          {tabs_html}
          {realtime_html}
          {status_panel_html}

          <div id="analysis" class="tab-content {analysis_active}" style="{analysis_style}">
            <div class="video-analysis">
              <h3>Analyze Local Video</h3>
              <div class="control-group">
                <label>Upload New Video (.mp4)</label>
                <input type="file" id="videoUpload" accept=".mp4">
                <button class="btn" onclick="uploadVideo()">Upload</button>
              </div>

              <div id="processingArea" style="display: none;">
                <p id="statusText">Processing: <span id="currentFileName">-</span></p>
                <div class="progress-container">
                  <div id="progressBar" class="progress-bar"></div>
                  <div id="progressText" class="progress-text">0%</div>
                </div>
                <p id="errorText" style="color: #ff5252;"></p>
              </div>

              <div class="control-group">
                <label>File Management</label>
                <button class="btn" onclick="refreshFileList()">Refresh List</button>
                <table>
                  <thead>
                    <tr><th>File Name</th><th>Action</th></tr>
                  </thead>
                  <tbody id="fileTableBody">
                    <!-- Files will be listed here -->
                  </tbody>
                </table>
              </div>
            </div>
          </div>
          
          <p style="color: #888; margin-top: 20px;">Streaming via FastAPI + MJPEG | Port: 8000</p>
        </div>

        <script>
          function showTab(tabId) {{
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            
            // Set active class to the clicked tab without relying on global event
            const tabs = document.querySelectorAll('.tab');
            if (tabId === 'realtime' && tabs.length > 0) tabs[0].classList.add('active');
            if (tabId === 'analysis' && tabs.length > 1) tabs[1].classList.add('active');
            
            // If realtime, ensure correct src
            if (tabId === 'realtime') {{
                const streamImg = document.getElementById('streamImg');
                if (streamImg) streamImg.src = '/api/video_feed';
            }} else {{
                const streamImg = document.getElementById('streamImg');
                if (streamImg) streamImg.src = '';
                refreshFileList();
            }}
          }}

          const confSlider = document.getElementById('confSlider');
          const iouSlider = document.getElementById('iouSlider');
          const confValue = document.getElementById('confValue');
          const iouValue = document.getElementById('iouValue');

          function updateConfig() {{
            const obj_thresh = parseFloat(confSlider.value);
            const nms_thresh = parseFloat(iouSlider.value);
            confValue.innerText = obj_thresh.toFixed(2);
            iouValue.innerText = nms_thresh.toFixed(2);

            fetch('/api/config', {{
              method: 'POST',
              headers: {{ 'Content-Type': 'application/json' }},
              body: JSON.stringify({{ obj_thresh, nms_thresh }})
            }});
          }}

          confSlider.oninput = updateConfig;
          iouSlider.oninput = updateConfig;

          // === Fall detection panel polling ===
          function fmtAgo(ts) {{
            const dt = Math.max(0, (Date.now() / 1000) - ts);
            if (dt < 60) return dt.toFixed(0) + 's ago';
            if (dt < 3600) return (dt/60).toFixed(0) + 'm ago';
            return (dt/3600).toFixed(1) + 'h ago';
          }}
          async function refreshFallStatus() {{
            try {{
              const [tk, al] = await Promise.all([
                fetch('/api/tracks').then(r => r.json()),
                fetch('/api/alerts?limit=20').then(r => r.json()),
              ]);
              const tbody = document.getElementById('tracksTbody');
              if (!tk.tracks || tk.tracks.length === 0) {{
                tbody.innerHTML = '<tr><td colspan="4" style="color:#888;">no active track</td></tr>';
              }} else {{
                tbody.innerHTML = tk.tracks.map(t => `
                  <tr>
                    <td>${{t.id}}</td>
                    <td class="state-${{t.state}}">${{t.state.toUpperCase()}}</td>
                    <td>${{t.time_in_state}}</td>
                    <td class="${{t.alerted ? 'alert' : ''}}">${{t.alerted ? 'YES' : '-'}}</td>
                  </tr>`).join('');
              }}
              const ul = document.getElementById('alertsList');
              if (!al.alerts || al.alerts.length === 0) {{
                ul.innerHTML = '<li class="empty">no alerts yet</li>';
              }} else {{
                ul.innerHTML = al.alerts.map(a => {{
                  const t = new Date(a.ts * 1000).toLocaleTimeString();
                  return `<li>#${{a.track_id}} ${{a.state.toUpperCase()}} (${{a.reason}}) — ${{t}} (${{fmtAgo(a.ts)}})</li>`;
                }}).join('');
              }}
            }} catch (e) {{
              console.error('refreshFallStatus failed', e);
            }}
          }}
          async function clearAlerts() {{
            await fetch('/api/alerts/clear', {{ method: 'POST' }});
            refreshFallStatus();
          }}
          refreshFallStatus();
          setInterval(refreshFallStatus, 1500);

          // Initialize with current values
          fetch('/api/config').then(res => res.json()).then(data => {{
            confSlider.value = data.obj_thresh;
            iouSlider.value = data.nms_thresh;
            confValue.innerText = data.obj_thresh.toFixed(2);
            iouValue.innerText = data.nms_thresh.toFixed(2);
          }});

          // Video analysis logic
          async function uploadVideo() {{
            const fileInput = document.getElementById('videoUpload');
            if (!fileInput.files[0]) return alert('Please select a file');
            
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);
            
            const btn = event.currentTarget;
            btn.disabled = true;
            btn.innerText = 'Uploading...';
            
            try {{
                await fetch('/api/video/upload', {{ method: 'POST', body: formData }});
                alert('Upload successful');
                refreshFileList();
            }} catch (e) {{
                alert('Upload failed');
            }} finally {{
                btn.disabled = false;
                btn.innerText = 'Upload';
            }}
          }}

          async function refreshFileList() {{
            const res = await fetch('/api/video/list');
            const data = await res.json();
            const tbody = document.getElementById('fileTableBody');
            tbody.innerHTML = '';
            
            // Uploaded original files
            data.uploads.forEach(f => {{
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${{f}} (Original)</td>
                    <td><button class="btn" onclick="analyzeVideo('${{f}}')">Analyze</button></td>
                `;
                tbody.appendChild(tr);
            }});
            
            // Analyzed result files
            data.outputs.forEach(f => {{
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${{f}} (Analyzed)</td>
                    <td><button class="btn" onclick="window.open('/api/video/download/${{f}}')">Download</button></td>
                `;
                tbody.appendChild(tr);
            }});
          }}

          async function analyzeVideo(filename) {{
            const formData = new FormData();
            formData.append('filename', filename);
            const res = await fetch('/api/video/analyze', {{ method: 'POST', body: formData }});
            const data = await res.json();
            
            if (data.status === 'started') {{
                startStatusPolling();
            }} else {{
                alert(data.message || 'Error starting analysis');
            }}
          }}

          let pollInterval;
          function startStatusPolling() {{
            document.getElementById('processingArea').style.display = 'block';
            if (pollInterval) clearInterval(pollInterval);
            
            pollInterval = setInterval(async () => {{
                const res = await fetch('/api/video/status');
                const data = await res.json();
                
                document.getElementById('currentFileName').innerText = data.current_video;
                document.getElementById('progressBar').style.width = data.progress + '%';
                document.getElementById('progressText').innerText = data.progress + '%';
                document.getElementById('errorText').innerText = data.error || '';
                
                if (!data.is_processing && data.progress === 100) {{
                    clearInterval(pollInterval);
                    alert('Analysis completed!');
                    refreshFileList();
                }} else if (!data.is_processing && data.error) {{
                    clearInterval(pollInterval);
                }}
            }}, 1000);
          }}

          // Check status on page load
          fetch('/api/video/status').then(res => res.json()).then(data => {{
            if (data.is_processing) startStatusPolling();
          }});
        </script>
      </body>
    </html>
    """, media_type="text/html")

def run_fastapi(host, port):
    # Print all registered routes for debugging 404 issues
    print("\n" + "="*50, flush=True)
    print("Registered Routes:", flush=True)
    for route in app.routes:
        if hasattr(route, "methods"):
            print(f"Path: {route.path:35} | Methods: {route.methods}", flush=True)
    print("="*50 + "\n", flush=True)
    sys.stdout.flush()
    
    # Set log_level to info to see request logs
    uvicorn.run(app, host=host, port=port, log_level="info", log_config=None)

# --- Inference logic ---

def post_process_with_thresh(outputs, obj_thresh, nms_thresh):
    """Post-processing with thresholds"""
    boxes = post_process_pose(outputs, obj_thresh=obj_thresh, nms_thresh=nms_thresh)
    return boxes

def dfl(position):
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)
    y_exp = np.exp(y - np.max(y, axis=2, keepdims=True))
    y_softmax = y_exp / np.sum(y_exp, axis=2, keepdims=True)
    acc_metrix = np.arange(mc).reshape(1, 1, mc, 1, 1).astype(np.float32)
    y = (y_softmax * acc_metrix).sum(2)
    return y

def box_process(position):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([IMG_SIZE[1]//grid_h, IMG_SIZE[0]//grid_w]).reshape(1,2,1,1)
    position = dfl(position)
    box_xy  = grid +0.5 -position[:,0:2,:,:]
    box_xy2 = grid +0.5 +position[:,2:4,:,:]
    xyxy = np.concatenate((box_xy*stride, box_xy2*stride), axis=1)
    return xyxy

def filter_boxes(boxes, box_confidences, box_class_probs):
    """Filter boxes with object threshold."""
    box_confidences = box_confidences.reshape(-1)
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    _class_pos = np.where(class_max_score* box_confidences >= det_config.obj_thresh)
    scores = (class_max_score* box_confidences)[_class_pos]
    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    return boxes, classes, scores

def nms_boxes(boxes, scores):
    """Suppress non-maximal boxes."""
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    areas = w * h
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= det_config.nms_thresh)[0]
        order = order[inds + 1]
    return np.array(keep)

def dfl(position):
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)
    y_exp = np.exp(y - np.max(y, axis=2, keepdims=True))
    y_softmax = y_exp / np.sum(y_exp, axis=2, keepdims=True)
    acc_metrix = np.arange(mc).reshape(1, 1, mc, 1, 1).astype(np.float32)
    y = (y_softmax * acc_metrix).sum(2)
    return y

def box_process(position):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([IMG_SIZE[1]//grid_h, IMG_SIZE[0]//grid_w]).reshape(1,2,1,1)
    position = dfl(position)
    box_xy  = grid +0.5 -position[:,0:2,:,:]
    box_xy2 = grid +0.5 +position[:,2:4,:,:]
    xyxy = np.concatenate((box_xy*stride, box_xy2*stride), axis=1)
    return xyxy

def post_process(input_data):
    obj, nms = det_config.get()
    return post_process_with_thresh(input_data, obj, nms)

# draw function removed as it is replaced by draw_pose

class RKNNLiteModel:
    def __init__(self, model_path):
        if not RKNN_LITE_AVAILABLE:
            raise ImportError("RKNN-Toolkit-Lite2 is not available")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"RKNN model file not found: {model_path}")
        self.rknn_lite = RKNNLite()
        print(f'Loading RKNN model from {model_path}...', flush=True)
        sys.stdout.flush()
        
        ret = self.rknn_lite.load_rknn(model_path)
        if ret != 0:
            raise Exception(f"Load RKNN model failed with error code: {ret}")
        print('Initializing runtime...', flush=True)
        sys.stdout.flush()
        ret = self.rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
        if ret != 0:
            raise Exception(f"Init runtime failed with error code: {ret}")
        print('RKNN model loaded successfully', flush=True)
        sys.stdout.flush()
    
    def run(self, inputs):
        try:
            if len(inputs.shape) == 3:
                inputs = np.expand_dims(inputs, axis=0)
            if inputs.dtype != np.uint8:
                inputs = inputs.astype(np.uint8)
            return self.rknn_lite.inference(inputs=[inputs])
        except Exception as e:
            print(f"Inference error: {e}")
            return None
    
    def release(self):
        if hasattr(self, 'rknn_lite'):
            self.rknn_lite.release()

def preprocess_frame(frame, co_helper, dst=None):
    """Image preprocessing: convert to RGB and letterbox. If dst is provided (pre-allocated (H,W,3) uint8), write directly to avoid allocation."""
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if dst is not None:
        co_helper.letterbox_resize_into(rgb_img, dst)
        return dst
    return co_helper.letterbox_resize(rgb_img, bg_color=56)

def main():
    parser = argparse.ArgumentParser(description='Object detection on RK3576 (Web Preview Mode)')
    parser.add_argument('--model_path', type=str, required=True, help='RKNN model path')
    parser.add_argument('--camera_id', type=int, default=1, help='Camera device ID (default: 1 for /dev/video1)')
    parser.add_argument('--video_path', type=str, help='Path to video file (overrides camera_id)')
    parser.add_argument('--class_path', type=str, help='Path to class_config.txt file for dynamic category loading')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Web server host')
    parser.add_argument('--port', type=int, default=8000, help='Web server port')
    parser.add_argument('--np-size', type=int, default=640,
                        help='NPU input side length (square), smaller means faster NPU. Options: 320/416/512/640')
    parser.add_argument('--no-mjpeg', action='store_true',
                        help='Skip MJPEG encoding and pushing, main loop FPS unlocked to NPU limit')
    parser.add_argument('--mjpeg-fps', type=float, default=30.0,
                        help='MJPEG push FPS (only effective when --no-mjpeg is not set)')
    parser.add_argument('--mjpeg-width', type=int, default=960,
                        help='MJPEG output width (downscale to save encoding time)')
    parser.add_argument('--skip-frames', type=int, default=0,
                        help='Perform inference once every N frames (for video source acceleration; 0=every frame)')
    parser.add_argument('--source-fps', type=float, default=0.0,
                        help='Video source FPS cap; 0=no limit (video file runs as fast as possible). For camera, recommend 30 to not block')
    args = parser.parse_args()

    if not RKNN_LITE_AVAILABLE:
        print("Error: RKNN-Toolkit-Lite2 is not available.")
        return

    # Load custom classes
    if args.class_path:
        load_classes(args.class_path)

    global _global_model, _global_co_helper
    # Initialize model
    model = RKNNLiteModel(args.model_path)
    co_helper = PoseHelper(img_size=(args.np_size, args.np_size))


    # Export model as global variables and set analyzer
    _global_model = model
    _global_co_helper = co_helper
    video_analyzer.set_engine(model, co_helper)

    # Pass camera_id and video_path status via detection config, so the web UI can dynamically adjust tabs
    det_config.update_camera_id(args.camera_id)
    det_config.update_video_path(args.video_path)

    # Start web server thread
    web_thread = threading.Thread(target=run_fastapi, args=(args.host, args.port), daemon=True)
    web_thread.start()
    print(f"Web Preview started at http://{args.host}:{args.port}", flush=True)
    sys.stdout.flush()

    # If camera_id is -1, enter pure web mode (video file analysis mode)
    if args.camera_id == -1:
        print("Running in Video Analysis Mode. Access Web UI to process local videos.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Interrupted by user")
        finally:
            model.release()
        return

    # Open video source
    if args.video_path:
        cap = cv2.VideoCapture(args.video_path)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    else:
        cap = cv2.VideoCapture(args.camera_id, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)

    if not cap.isOpened():
        print(f"Error: Cannot open video source (ID: {args.camera_id if not args.video_path else args.video_path})")
        return

    fps_counter = 0
    loop_fps_counter = 0
    MJPEG_Q = 70
    ENC_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), MJPEG_Q]
    TARGET_STREAM_W = args.mjpeg_width
    STREAM_INTERVAL = 1.0 / max(args.mjpeg_fps, 1.0)
    last_stream_ts = 0.0
    frame_id = 0

    # === MJPEG encoding async thread (to avoid blocking main loop) ===
    _mjpeg_q = Queue(maxsize=1)
    _mjpeg_stop = threading.Event()
    def _mjpeg_worker():
        while not _mjpeg_stop.is_set():
            try:
                item = _mjpeg_q.get(timeout=0.1)
            except Empty:
                continue
            if item is None:
                break
            fid, frame = item
            try:
                h, w = frame.shape[:2]
                if w > TARGET_STREAM_W:
                    scale = TARGET_STREAM_W / w
                    small = cv2.resize(frame, (TARGET_STREAM_W, int(h * scale)),
                                       interpolation=cv2.INTER_AREA)
                else:
                    small = frame
                ok, buf = cv2.imencode('.jpg', small, ENC_PARAMS)
                if ok:
                    frame_buffer.set_frame(buf.tobytes(), small)
            except Exception:
                pass
    _mjpeg_thread = threading.Thread(target=_mjpeg_worker, daemon=True)
    if not args.no_mjpeg:
        _mjpeg_thread.start()

    # Pre-allocate NPU input buffer (avoid allocating per frame)
    np_size = args.np_size
    NPU_INPUT_BUF = np.empty((1, np_size, np_size, 3), dtype=np.uint8)

    print(f"[INFO] NPU input size: {np_size}x{np_size}", flush=True)
    print(f"[INFO] MJPEG: {'OFF' if args.no_mjpeg else f'{args.mjpeg_fps:.0f} fps @ {TARGET_STREAM_W}px'}", flush=True)

    loop_t0 = time.perf_counter()
    last_source_ts = 0.0
    SOURCE_INTERVAL = 1.0 / args.source_fps if args.source_fps > 0 else 0.0
    try:
        while True:
            t_loop_start = time.perf_counter()
            # Camera rate-limited by source_fps (avoid idling); video has no limit
            if args.source_fps > 0 and not args.video_path:
                now = time.perf_counter()
                if now - last_source_ts < SOURCE_INTERVAL:
                    time.sleep(0.001)
                    continue
                last_source_ts = now

            ret, frame = cap.read()
            if not ret:
                if args.video_path:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame_id += 1

            # Frame skipping: perform inference once every skip_frames frames
            if args.skip_frames > 0 and (frame_id % (args.skip_frames + 1)) != 0:
                continue

            # Inference pipeline (using pre-allocated buffer)
            preprocess_frame(frame, co_helper, dst=NPU_INPUT_BUF[0])
            start_time = time.time()
            outputs = model.run(NPU_INPUT_BUF)
            inference_time = time.time() - start_time

            if outputs is not None:
                obj, nms = det_config.get()
                boxes = post_process_pose_fast(outputs, obj_thresh=obj, nms_thresh=nms)
                if boxes is not None and len(boxes) > 0:
                    # ====== Fall detection: feature extraction + state classification + tracking ======
                    detections = []
                    for box in boxes:
                        rb = co_helper.get_real_box(box)
                        rk = co_helper.get_real_keypoint(box.keypoint)
                        kpts = [(float(rk[i, 0]), float(rk[i, 1]), float(rk[i, 2]))
                                for i in range(17)]
                        feats = extract_features(kpts, rb)
                        raw_state = classify_posture(feats)
                        detections.append({
                            "box": rb, "kpts": kpts,
                            "feats": feats, "raw_state": raw_state,
                        })
                    detections = fall_tracker.update(detections, frame_id)

                    # Draw colored by state
                    states = [d["state"] for d in detections]
                    draw_pose_fast_states(frame, boxes, co_helper, states)

                    # Top status banner
                    fall_active = any(
                        t.state in (PostureState.FALLING, PostureState.FALLEN)
                        for t in fall_tracker.tracks
                    )
                    # === 串口发送逻辑 ===
                    global last_fall_status
                    
                    if fall_active and not last_fall_status:
                        if stm32_ser and stm32_ser.is_open:
                            stm32_ser.write(b'1')
                            print("🚨 已发送报警指令给 STM32")
                        last_fall_status = True
                        
                    elif not fall_active and last_fall_status:
                        if stm32_ser and stm32_ser.is_open:
                            stm32_ser.write(b'0')
                            print("✅ 已发送解除指令给 STM32")
                        last_fall_status = False
                    # =====================
                    # For each box, write ID + STATE label + alert detection
                    for det in detections:
                        track = fall_tracker.get_track(det["track_id"])
                        if track is None:
                            continue
                        bx = det["box"]
                        bx_x1, bx_y1, bx_x2, bx_y2 = bx
                        sc = STATE_COLORS.get(track.state.value, (140, 140, 140))
                        # State label bar attached to bottom of bbox
                        label = f"ID{track.id} {track.state.value.upper()} {track.time_in_state}f"
                        (tw, th), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        label_y = min(bx_y2 + th + 6, frame.shape[0] - 4)
                        cv2.rectangle(frame,
                                     (bx_x1, label_y - th - 4),
                                     (bx_x1 + tw + 6, label_y + 2),
                                     sc, -1)
                        cv2.putText(frame, label, (bx_x1 + 3, label_y - 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                        # Alert detection
                        alert, reason = should_alert(track)
                        if alert:
                            track.alerted = True
                            with fall_alerts_lock:
                                fall_alerts_log.appendleft({
                                    "track_id": track.id,
                                    "state": track.state.value,
                                    "reason": reason,
                                    "frame_id": frame_id,
                                    "ts": time.time(),
                                    "box": [int(v) for v in bx],
                                    "time_in_state": track.time_in_state,
                                })

                    # Top red alert banner
                    if fall_active:
                        cv2.rectangle(frame, (0, 0),
                                      (frame.shape[1], 36), (0, 0, 200), -1)
                        cv2.putText(frame, "!! FALL DETECTED !!",
                                    (frame.shape[1] // 2 - 160, 26),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                    (255, 255, 255), 2, cv2.LINE_AA)
                else:
                    # No detections: still advance tracker to let old tracks expire
                    fall_tracker.update([], frame_id)
                    cv2.rectangle(frame, (0, 0),
                                  (frame.shape[1], 36), (0, 0, 0), -1)

            # Tracks status panel (top-left, below FPS text)
            draw_state_overlay(frame, fall_tracker.tracks,
                               x=10, y_top=70, line_h=22)

            # Calculate and display FPS (NPU time + main loop actual pace)
            inf_fps = 1.0 / inference_time if inference_time > 0 else 0
            fps_counter = 0.9 * fps_counter + 0.1 * inf_fps if fps_counter > 0 else inf_fps
            loop_elapsed = time.perf_counter() - t_loop_start
            loop_fps = 1.0 / loop_elapsed if loop_elapsed > 0 else 0
            loop_fps_counter = 0.9 * loop_fps_counter + 0.1 * loop_fps if loop_fps_counter > 0 else loop_fps
            label = f'Loop: {loop_fps_counter:5.1f}  NPU: {fps_counter:5.1f}'
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # MJPEG push rate limit + encoding (handled by async thread; completely skipped with --no-mjpeg)
            if not args.no_mjpeg:
                now = time.time()
                if now - last_stream_ts >= STREAM_INTERVAL:
                    last_stream_ts = now
                    # Only enqueue the latest frame (maxsize=1)
                    try:
                        _mjpeg_q.get_nowait()
                    except Empty:
                        pass
                    try:
                        _mjpeg_q.put_nowait((frame_id, frame))
                    except Exception:
                        pass

            # Periodically output FPS to stdout (every 60 frames)
            if frame_id % 60 == 0:
                print(f"[FPS] Loop={loop_fps_counter:5.1f}  NPU={fps_counter:5.1f}  frame_id={frame_id}", flush=True)

            # Yield CPU; this step can be omitted when NPU is busy; keep a short sleep to not starve web services
            time.sleep(0.001)

    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        _mjpeg_stop.set()
        try:
            _mjpeg_q.put_nowait(None)
        except Exception:
            pass
        cap.release()
        model.release()

if __name__ == '__main__':
    main()
