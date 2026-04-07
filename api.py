from __future__ import annotations

import base64
import json
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent

VIOLENCE_ONNX_PATH = BASE_DIR / "modelnew.onnx"
LITTER_MODEL_PATH = BASE_DIR / "best.pt"
FIRE_MODEL_PATH = BASE_DIR / "Fire_best.pt"
PERSON_MODEL_CANDIDATES = [BASE_DIR / "yolov8n.pt", BASE_DIR / "yolov8s.pt", BASE_DIR / "best.pt"]

VIOLENCE_THRESHOLD = 0.65
LITTER_THRESHOLD = 0.40
FIRE_THRESHOLD = 0.45
PERSON_THRESHOLD = 0.35
YOLO_IMGSZ = 640
MAX_ALERT_HISTORY = 100

app = FastAPI(title="Plithos API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FrameRequest(BaseModel):
    frame: str
    annotate: bool = True


class ModelManager:
    def __init__(self) -> None:
        self.ready = False
        self.errors: List[str] = []
        self.violence_session = None
        self.violence_input_name: Optional[str] = None
        self.litter_model = None
        self.fire_model = None
        self.person_model = None
        self.lock = threading.Lock()
        self.frame_buffer: Deque[np.ndarray] = deque(maxlen=1)

    def _load_onnx(self):
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(VIOLENCE_ONNX_PATH), providers=providers)
        return sess, sess.get_inputs()[0].name

    def _load_yolo(self, model_path: Path):
        from ultralytics import YOLO
        return YOLO(str(model_path))

    def load(self) -> None:
        errs: List[str] = []
        try:
            if VIOLENCE_ONNX_PATH.exists():
                self.violence_session, self.violence_input_name = self._load_onnx()
            else:
                errs.append("Violence ONNX model not found.")
        except Exception as e:
            errs.append(f"Violence model failed: {e}")

        try:
            if LITTER_MODEL_PATH.exists():
                self.litter_model = self._load_yolo(LITTER_MODEL_PATH)
            else:
                errs.append("Litter model best.pt not found.")
        except Exception as e:
            errs.append(f"Litter model failed: {e}")

        try:
            if FIRE_MODEL_PATH.exists():
                self.fire_model = self._load_yolo(FIRE_MODEL_PATH)
        except Exception as e:
            errs.append(f"Fire model failed: {e}")

        person_path = next((p for p in PERSON_MODEL_CANDIDATES if p.exists()), None)
        try:
            if person_path is not None:
                self.person_model = self._load_yolo(person_path)
            else:
                errs.append("No person detection model found.")
        except Exception as e:
            errs.append(f"Person model failed: {e}")

        self.errors = errs
        self.ready = self.violence_session is not None and self.litter_model is not None and self.person_model is not None

    def preprocess_violence(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (128, 128))
        return resized.astype(np.float32) / 255.0

    def predict_violence(self, frame: np.ndarray) -> Tuple[bool, float]:
        if self.violence_session is None or self.violence_input_name is None:
            return False, 0.0
        inp = self.preprocess_violence(frame)[np.newaxis]
        preds = self.violence_session.run(None, {self.violence_input_name: inp})[0][0]
        conf = float(preds[0] if len(preds) == 1 else preds[1])
        return conf >= VIOLENCE_THRESHOLD, conf

    def _extract_yolo_boxes(self, result, conf_threshold: float, label_map: Optional[Dict[int, str]] = None) -> List[Dict[str, Any]]:
        detections: List[Dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections
        names = getattr(result, "names", {})
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = label_map.get(cls_id) if label_map else names.get(cls_id, str(cls_id))
            detections.append({
                "label": label,
                "class_id": cls_id,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
            })
        return detections

    def predict_litter(self, frame: np.ndarray) -> Tuple[bool, List[Dict[str, Any]]]:
        if self.litter_model is None:
            return False, []
        results = self.litter_model.predict(frame, imgsz=YOLO_IMGSZ, verbose=False)
        detections = self._extract_yolo_boxes(results[0], LITTER_THRESHOLD)
        return len(detections) > 0, detections

    def predict_fire(self, frame: np.ndarray) -> Tuple[bool, bool, List[Dict[str, Any]]]:
        if self.fire_model is None:
            return False, False, []
        results = self.fire_model.predict(frame, imgsz=YOLO_IMGSZ, verbose=False)
        detections = self._extract_yolo_boxes(results[0], FIRE_THRESHOLD)
        is_fire = any("fire" in d["label"].lower() for d in detections)
        is_smoke = any("smoke" in d["label"].lower() for d in detections)
        return is_fire, is_smoke, detections

    def predict_people(self, frame: np.ndarray) -> Tuple[int, List[Dict[str, Any]]]:
        if self.person_model is None:
            return 0, []
        results = self.person_model.predict(frame, imgsz=YOLO_IMGSZ, verbose=False, classes=[0])
        detections = self._extract_yolo_boxes(results[0], PERSON_THRESHOLD, label_map={0: "person"})
        return len(detections), detections


models = ModelManager()


class AppState:
    def __init__(self) -> None:
        self.alert_history: List[Dict[str, Any]] = []
        self.last_result: Dict[str, Any] = {
            "is_violent": False,
            "violence_confidence": 0.0,
            "is_littering": False,
            "litter_detections": [],
            "is_fire": False,
            "is_smoke": False,
            "fire_detections": [],
            "person_count": 0,
            "person_detections": [],
            "timestamp": None,
        }
        self.stream_camera_index = 0
        self.active_ws_clients: List[WebSocket] = []


state = AppState()


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image payload.")
    return frame


def decode_base64_frame(frame_str: str) -> np.ndarray:
    payload = frame_str.split(",", 1)[1] if "," in frame_str else frame_str
    try:
        raw = base64.b64decode(payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 frame: {e}")
    return decode_image(raw)


def push_alert(alert_type: str, severity: str, message: str, result: Dict[str, Any]) -> None:
    item = {
        "id": f"alert-{int(time.time() * 1000)}",
        "type": alert_type,
        "severity": severity,
        "message": message,
        "timestamp": result["timestamp"],
        "person_count": result["person_count"],
    }
    state.alert_history.insert(0, item)
    del state.alert_history[MAX_ALERT_HISTORY:]


def annotate_frame(frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    def draw_boxes(items: List[Dict[str, Any]], color: Tuple[int, int, int], prefix: str) -> None:
        for det in items:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{prefix}: {det['label']} {det['confidence']:.2f}"
            cv2.putText(canvas, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    draw_boxes(result["litter_detections"], (0, 200, 255), "LITTER")
    draw_boxes(result["fire_detections"], (0, 60, 255), "FIRE")
    draw_boxes(result["person_detections"], (50, 220, 120), "PERSON")

    panel_h = 110
    cv2.rectangle(canvas, (0, 0), (w, panel_h), (10, 15, 23), -1)
    cv2.rectangle(canvas, (0, 0), (w, panel_h), (55, 72, 98), 1)
    cv2.putText(canvas, "PLITHOS AI SAFETY MONITOR", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 248, 255), 2, cv2.LINE_AA)

    status_parts = []
    if result["is_violent"]:
        status_parts.append(f"VIOLENCE {result['violence_confidence']:.2f}")
    if result["is_littering"]:
        status_parts.append(f"LITTER {len(result['litter_detections'])}")
    if result["is_fire"] or result["is_smoke"]:
        status_parts.append("FIRE/SMOKE")
    if not status_parts:
        status_parts.append("NORMAL")

    cv2.putText(canvas, " | ".join(status_parts), (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (100, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"People: {result['person_count']}", (18, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 240, 180), 2, cv2.LINE_AA)
    cv2.putText(canvas, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (w - 265, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 220, 235), 1, cv2.LINE_AA)
    return canvas


def run_inference(frame: np.ndarray) -> Dict[str, Any]:
    if not models.ready:
        raise HTTPException(status_code=503, detail={
            "message": "Models are not ready.",
            "errors": models.errors,
        })

    with models.lock:
        is_violent, v_conf = models.predict_violence(frame)
        is_littering, litter_detections = models.predict_litter(frame)
        is_fire, is_smoke, fire_detections = models.predict_fire(frame)
        person_count, person_detections = models.predict_people(frame)

    result = {
        "is_violent": bool(is_violent),
        "violence_confidence": round(float(v_conf), 4),
        "is_littering": bool(is_littering),
        "litter_detections": litter_detections,
        "is_fire": bool(is_fire),
        "is_smoke": bool(is_smoke),
        "fire_detections": fire_detections,
        "person_count": int(person_count),
        "person_detections": person_detections,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    state.last_result = result

    if result["is_violent"]:
        push_alert("violence", "critical", "Violent activity detected.", result)
    if result["is_littering"]:
        push_alert("littering", "medium", f"{len(result['litter_detections'])} litter object(s) detected.", result)
    if result["is_fire"] or result["is_smoke"]:
        push_alert("fire", "critical", "Fire or smoke detected.", result)

    return result


@app.on_event("startup")
def startup_event() -> None:
    models.load()


@app.get("/status")
def status() -> Dict[str, Any]:
    return {
        "status": "ok",
        "models_ready": models.ready,
        "model_errors": models.errors,
        "last_result": state.last_result,
        "alert_count": len(state.alert_history),
        "camera_index": state.stream_camera_index,
    }


@app.get("/alerts")
def alerts(limit: int = 30) -> Dict[str, Any]:
    return {"alerts": state.alert_history[:limit]}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    frame = decode_image(raw)
    result = run_inference(frame)
    return result


@app.post("/detect/frame")
def detect_frame(payload: FrameRequest) -> Dict[str, Any]:
    frame = decode_base64_frame(payload.frame)
    result = run_inference(frame)
    if payload.annotate:
        annotated = annotate_frame(frame, result)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            result["annotated_frame"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    return result


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    state.active_ws_clients.append(ws)
    try:
        while True:
            data = await ws.receive_text()
            payload = json.loads(data)
            frame = decode_base64_frame(payload.get("frame", ""))
            result = run_inference(frame)
            if payload.get("annotate", True):
                annotated = annotate_frame(frame, result)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    result["annotated_frame"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
            await ws.send_text(json.dumps(result))
    except WebSocketDisconnect:
        pass
    finally:
        if ws in state.active_ws_clients:
            state.active_ws_clients.remove(ws)


@app.get("/stream")
def stream(camera: int = 0):
    def generate():
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            return
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                try:
                    result = run_inference(frame)
                    frame = annotate_frame(frame, result)
                except Exception:
                    pass
                ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok2:
                    continue
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                time.sleep(0.03)
        finally:
            cap.release()

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


static_mount = StaticFiles(directory=str(BASE_DIR), html=False)
app.mount("/static", static_mount, name="static")


@app.get("/")
def root():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/{page_name}")
def pages(page_name: str):
    page = BASE_DIR / page_name
    if page.is_file() and page.suffix in {".html", ".css", ".js"}:
        return FileResponse(page)
    raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
