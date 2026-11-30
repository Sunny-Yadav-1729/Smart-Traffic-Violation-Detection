import os
import threading
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ----------------------------------------------------------------------------
# Paths / constants
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIOLATION_DIR = os.path.join(BASE_DIR, "violations")
LOG_CSV = os.path.join(VIOLATION_DIR, "violation_log.csv")
os.makedirs(VIOLATION_DIR, exist_ok=True)

RED_DEMO = "red_light_demo.mp4"
HELMET_DEMO = "helmet_demo.mp4"
FALLBACK_DEMO = "demo_video.mp4"

SRC_RED_DEMO = "Demo: Red Light Crossing"
SRC_HELMET_DEMO = "Demo: Helmet Detection"
SRC_LIVE = "Live camera / stream"
SRC_UPLOAD = "Upload a video"
SOURCES = [SRC_RED_DEMO, SRC_HELMET_DEMO, SRC_LIVE, SRC_UPLOAD]

MODE_RED = "Red Light Violation"
MODE_HELMET = "Helmet Violation"

# COCO ids used by yolov8n
BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK, TRAFFIC_LIGHT = 1, 2, 3, 5, 7, 9
VEHICLE_IDS = [BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK]

MAX_DISPLAY_WIDTH = 800

st.set_page_config(page_title="Smart Traffic Violation Detection", layout="wide")


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
@st.cache_resource
def load_vehicle_model():
    path = os.path.join(BASE_DIR, "yolov8n.pt")
    return YOLO(path if os.path.exists(path) else "yolov8n.pt")


@st.cache_resource
def load_helmet_model():
    path = os.path.join(BASE_DIR, "best.pt")
    return YOLO(path) if os.path.exists(path) else None


def reset_tracker(model):
    """Start every run with a fresh ByteTrack state."""
    if getattr(model, "predictor", None) is not None:
        model.predictor = None


# ----------------------------------------------------------------------------
# Live-camera reader: always keeps only the newest frame (no lag build-up)
# ----------------------------------------------------------------------------
class LatestFrameReader:
    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.lock = threading.Lock()
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopped:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            f, self.frame = self.frame, None
        return f

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=1.0)


def open_live(src_text):
    src_text = src_text.strip()
    if src_text.isdigit():
        idx = int(src_text)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(src_text)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def demo_path(name):
    p = os.path.join(BASE_DIR, name)
    if os.path.exists(p):
        return p
    p = os.path.join(BASE_DIR, FALLBACK_DEMO)
    return p if os.path.exists(p) else None


def classify_light(crop_bgr):
    """Return 'RED', 'GREEN', 'YELLOW' or None from a traffic-light crop."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (s > 90) & (v > 120)
    red = bright & ((h <= 10) | (h >= 165))
    yellow = bright & (h > 15) & (h <= 35)
    green = bright & (h > 40) & (h <= 90)
    counts = {"RED": int(red.sum()), "YELLOW": int(yellow.sum()), "GREEN": int(green.sum())}
    best = max(counts, key=counts.get)
    return best if counts[best] >= 6 else None


def get_signal(mode, light_boxes, frame, t_sec, red_secs, green_secs, last_signal):
    if mode == "Always RED":
        return "RED"
    if mode == "Cycle":
        return "RED" if (t_sec % (red_secs + green_secs)) < red_secs else "GREEN"
    votes = []
    for (x1, y1, x2, y2) in light_boxes:
        c = classify_light(frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)])
        if c:
            votes.append(c)
    if not votes:
        return last_signal
    for s in ("RED", "YELLOW"):
        if s in votes:
            return s
    return "GREEN"


def save_violation(frame_bgr, vtype, track_id, extra=""):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"{vtype.replace(' ', '_')}_{track_id}_{ts}.jpg"
    path = os.path.join(VIOLATION_DIR, fname)
    cv2.imwrite(path, frame_bgr)
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "violation": vtype,
        "track_id": track_id,
        "details": extra,
        "image": fname,
    }
    pd.DataFrame([row]).to_csv(LOG_CSV, mode="a", header=not os.path.exists(LOG_CSV), index=False)
    return row, path


def render_gallery(container, violations):
    with container.container():
        st.subheader(f"Captured violations ({len(violations)})")
        if not violations:
            st.info("No violations captured yet.")
            return
        cols = st.columns(3)
        for i, item in enumerate(reversed(violations)):
            with cols[i % 3]:
                st.image(item["path"],
                         caption=f'{item["violation"]} | ID {item["track_id"]} | {item["time"]}',
                         use_container_width=True)


def put_label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🚦 Smart Traffic Violation Detection")
st.caption("YOLOv8 + ByteTrack | Red-light crossing and helmet violation detection")

if "violations" not in st.session_state:
    st.session_state.violations = []

with st.sidebar:
    st.header("Video source")
    source = st.radio("Choose source", SOURCES)

    if source == SRC_RED_DEMO:
        detect_mode = MODE_RED
        st.info("Detection type: Red Light Violation")
    elif source == SRC_HELMET_DEMO:
        detect_mode = MODE_HELMET
        st.info("Detection type: Helmet Violation")
    else:
        detect_mode = st.radio("Detection type", [MODE_RED, MODE_HELMET])

    live_src = "0"
    if source == SRC_LIVE:
        live_src = st.text_input("Camera index or stream URL", "0",
                                 help="0 = default webcam. Or an RTSP/HTTP URL, e.g. rtsp://user:pass@ip:554/stream")

    st.header("Performance")
    conf = st.slider("Confidence", 0.15, 0.90, 0.35, 0.05)
    imgsz = st.select_slider("Inference size (smaller = faster)", options=[320, 416, 480, 640], value=480)
    helmet_stride = 2
    if detect_mode == MODE_HELMET:
        helmet_stride = st.slider("Run helmet model every N frames", 1, 4, 2)

    signal_mode, stop_pct, direction, red_secs, green_secs = "Auto", 0.60, "Downward", 10, 10
    if detect_mode == MODE_RED:
        st.header("Red light")
        signal_mode = st.selectbox("Signal source", ["Auto", "Always RED", "Cycle"],
                                   help="Auto reads the colour of the detected traffic light.")
        stop_pct = st.slider("Stop line position (% of frame height)", 10, 95, 60) / 100
        direction = st.radio("Vehicles move", ["Downward", "Upward"],
                             help="Downward = towards the bottom of the frame.")
        if signal_mode == "Cycle":
            red_secs = st.number_input("RED seconds", 2, 60, 10)
            green_secs = st.number_input("GREEN seconds", 2, 60, 10)

# Resolve the source
video_path, is_live, ready = None, False, True
if source == SRC_RED_DEMO:
    video_path = demo_path(RED_DEMO)
    if video_path is None:
        st.error(f"Place `{RED_DEMO}` (or `{FALLBACK_DEMO}`) next to app.py.")
        ready = False
    else:
        st.info(f"Using demo video: `{os.path.basename(video_path)}`")
elif source == SRC_HELMET_DEMO:
    video_path = demo_path(HELMET_DEMO)
    if video_path is None:
        st.error(f"Place `{HELMET_DEMO}` (or `{FALLBACK_DEMO}`) next to app.py.")
        ready = False
    else:
        st.info(f"Using demo video: `{os.path.basename(video_path)}`")
elif source == SRC_LIVE:
    is_live = True
    st.info("Live mode runs until you click Stop or change any setting.")
else:
    up = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov", "mkv"])
    if up is None:
        ready = False
    else:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
        tmp.write(up.read())
        tmp.flush()
        video_path = tmp.name

c1, c2, _ = st.columns([1, 1, 4])
start = c1.button("▶ Start Detection", type="primary", disabled=not ready)
c2.button("⏹ Stop")  # any click reruns the script, which stops the running loop

status_ph = st.empty()
metrics_ph = st.empty()
frame_ph = st.empty()
gallery_ph = st.empty()

# ----------------------------------------------------------------------------
# Detection run
# ----------------------------------------------------------------------------
if start and ready:
    vehicle_model = load_vehicle_model()
    helmet_model = load_helmet_model() if detect_mode == MODE_HELMET else None

    if detect_mode == MODE_HELMET and helmet_model is None:
        st.error("best.pt (helmet model) not found. Run train_helmet.py or place best.pt next to app.py.")
        st.stop()

    reset_tracker(vehicle_model)
    st.session_state.violations = []
    render_gallery(gallery_ph, st.session_state.violations)

    # open source
    if is_live:
        cap = open_live(live_src)
    else:
        cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Could not open the video source. Check the file / camera index / stream URL.")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps < 1 or fps > 120:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live else 0
    progress = st.progress(0.0) if total > 0 else None
    reader = LatestFrameReader(cap) if is_live else None

    no_helmet_ids = []
    if helmet_model is not None:
        for cid, name in helmet_model.names.items():
            n = name.lower()
            if "without" in n or n.startswith("no") or "no_helmet" in n or "no helmet" in n:
                no_helmet_ids.append(cid)

    flagged = set()
    prev_bottom = {}
    last_signal = "GREEN"
    last_helmet = {"no": [], "yes": []}
    frame_idx = 0          # index of the frame currently shown (file mode)
    loops = 0
    wall_start = time.time()
    last_frame_time = time.time()

    try:
        while True:
            # ------------------------- get next frame (real-time) -------------
            if is_live:
                frame = reader.read()
                if frame is None:
                    if time.time() - last_frame_time > 10:
                        st.warning("No frames received from the camera/stream for 10 s. Stopped.")
                        break
                    time.sleep(0.005)
                    continue
                last_frame_time = time.time()
                t_sec = time.time() - wall_start
            else:
                elapsed = time.time() - wall_start
                target = int(elapsed * fps)
                if frame_idx > target:
                    # ahead of the clock -> wait so playback speed is natural
                    time.sleep(min((frame_idx - target) / fps, 0.1))
                # behind the clock -> drop frames to catch up
                ended = False
                while frame_idx < target - 1:
                    if not cap.grab():
                        ended = True
                        break
                    frame_idx += 1
                if ended:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                t_sec = frame_idx / fps

            loops += 1

            # --------------------------- resize for speed ---------------------
            h0, w0 = frame.shape[:2]
            if w0 > MAX_DISPLAY_WIDTH:
                scale = MAX_DISPLAY_WIDTH / w0
                frame = cv2.resize(frame, (MAX_DISPLAY_WIDTH, int(h0 * scale)))
            H, W = frame.shape[:2]
            annotated = frame.copy()
            new_violation = None

            # ------------------------------ RED LIGHT -------------------------
            if detect_mode == MODE_RED:
                res = vehicle_model.track(frame, persist=True, tracker="bytetrack.yaml",
                                          classes=VEHICLE_IDS + [TRAFFIC_LIGHT],
                                          conf=conf, imgsz=imgsz, verbose=False)[0]
                light_boxes, vehicles = [], []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    ids = (res.boxes.id.cpu().numpy().astype(int)
                           if res.boxes.id is not None else [None] * len(clss))
                    for b, c, tid in zip(xyxy, clss, ids):
                        if c == TRAFFIC_LIGHT:
                            light_boxes.append(tuple(b))
                        else:
                            vehicles.append((tuple(b), c, tid))

                signal = get_signal(signal_mode, light_boxes, frame, t_sec, red_secs, green_secs, last_signal)
                last_signal = signal

                line_y = int(H * stop_pct)
                line_color = (0, 0, 255) if signal == "RED" else (0, 200, 0)
                cv2.line(annotated, (0, line_y), (W, line_y), line_color, 3)
                put_label(annotated, "STOP LINE", 10, line_y - 6, line_color)

                for (x1, y1, x2, y2) in light_boxes:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)

                for (x1, y1, x2, y2), c, tid in vehicles:
                    bottom = y2
                    crossed = False
                    if tid is not None and tid in prev_bottom:
                        pb = prev_bottom[tid]
                        crossed = (pb < line_y <= bottom) if direction == "Downward" else (pb > line_y >= bottom)
                    if tid is not None:
                        prev_bottom[tid] = bottom

                    is_flagged = tid in flagged
                    if crossed and signal == "RED" and tid is not None and not is_flagged:
                        flagged.add(tid)
                        is_flagged = True
                        new_violation = ("Red Light Crossing", tid,
                                         f"signal=RED, class={vehicle_model.names[c]}")

                    color = (0, 0, 255) if is_flagged else (255, 160, 0)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_flagged else 2)
                    put_label(annotated, f"{vehicle_model.names[c]} #{tid}" + (" VIOLATION" if is_flagged else ""),
                              x1, max(y1, 20), color)

                banner = {"RED": (0, 0, 255), "GREEN": (0, 160, 0), "YELLOW": (0, 200, 220)}.get(signal, (90, 90, 90))
                cv2.rectangle(annotated, (0, 0), (260, 40), banner, -1)
                cv2.putText(annotated, f"SIGNAL: {signal}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)
                status_ph.markdown(f"**Signal:** {signal}  |  **Signal source:** {signal_mode}")

            # ------------------------------- HELMET ---------------------------
            else:
                vres = vehicle_model.track(frame, persist=True, tracker="bytetrack.yaml",
                                           classes=[MOTORCYCLE], conf=conf, imgsz=imgsz, verbose=False)[0]
                bikes = []
                if vres.boxes is not None and len(vres.boxes) > 0:
                    xyxy = vres.boxes.xyxy.cpu().numpy().astype(int)
                    ids = (vres.boxes.id.cpu().numpy().astype(int)
                           if vres.boxes.id is not None else [None] * len(xyxy))
                    for b, tid in zip(xyxy, ids):
                        bikes.append((tuple(b), tid))

                # helmet model only every N frames; reuse last result in between
                if loops % helmet_stride == 1 or helmet_stride == 1:
                    hres = helmet_model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
                    last_helmet = {"no": [], "yes": []}
                    if hres.boxes is not None:
                        for b, c, p in zip(hres.boxes.xyxy.cpu().numpy().astype(int),
                                           hres.boxes.cls.cpu().numpy().astype(int),
                                           hres.boxes.conf.cpu().numpy()):
                            key = "no" if c in no_helmet_ids else "yes"
                            last_helmet[key].append((tuple(b), float(p)))

                for (x1, y1, x2, y2), p in last_helmet["yes"]:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 170, 0), 2)
                    put_label(annotated, f"HELMET {p:.2f}", x1, max(y1, 20), (0, 140, 0))
                for (x1, y1, x2, y2), p in last_helmet["no"]:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    put_label(annotated, f"NO HELMET {p:.2f}", x1, max(y1, 20), (0, 0, 255))

                for (bx1, by1, bx2, by2), tid in bikes:
                    is_flagged = tid in flagged
                    bw, bh = bx2 - bx1, by2 - by1
                    ex1, ex2 = bx1 - int(0.2 * bw), bx2 + int(0.2 * bw)
                    ey1 = by1 - int(0.9 * bh)   # rider's head sits above the bike box
                    for (hx1, hy1, hx2, hy2), p in last_helmet["no"]:
                        cx, cy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                        if ex1 <= cx <= ex2 and ey1 <= cy <= by2:
                            if tid is not None and tid not in flagged:
                                flagged.add(tid)
                                is_flagged = True
                                new_violation = ("No Helmet", tid, f"confidence={p:.2f}")
                            break
                    color = (0, 0, 255) if is_flagged else (255, 160, 0)
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), color, 3 if is_flagged else 2)
                    put_label(annotated, f"motorcycle #{tid}" + (" VIOLATION" if is_flagged else ""),
                              bx1, max(by1, 20), color)
                status_ph.markdown("**Mode:** Helmet detection")

            # --------------------- save violation + live display ---------------
            if new_violation:
                vtype, tid, extra = new_violation
                cv2.rectangle(annotated, (0, 0), (W - 1, H - 1), (0, 0, 255), 6)
                row, path = save_violation(annotated, vtype, tid, extra)
                row["path"] = path
                st.session_state.violations.append(row)
                render_gallery(gallery_ph, st.session_state.violations)

            frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB",
                           output_format="JPEG", use_container_width=True)
            metrics_ph.metric("Violations captured", len(st.session_state.violations))
            if progress is not None and total:
                progress.progress(min(frame_idx / total, 1.0))
    finally:
        # runs also when Streamlit interrupts the script (Stop / any widget click)
        if reader is not None:
            reader.stop()
        cap.release()

    if progress is not None:
        progress.empty()
    st.success(f"Finished. {len(st.session_state.violations)} violation(s) captured.")

# ----------------------------------------------------------------------------
# Gallery / log when not running
# ----------------------------------------------------------------------------
if not start:
    render_gallery(gallery_ph, st.session_state.violations)

if os.path.exists(LOG_CSV):
    with st.expander("Violation log (CSV)"):
        df = pd.read_csv(LOG_CSV)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           "violation_log.csv", "text/csv")
