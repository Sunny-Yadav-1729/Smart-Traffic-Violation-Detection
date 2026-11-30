import os
import tempfile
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

DEMO_VIDEOS = {
    "Red Light Violation": "red_light_demo.mp4",
    "Helmet Violation": "helmet_demo.mp4",
}
FALLBACK_DEMO = "demo_video.mp4"

# COCO ids used by yolov8n
BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK, TRAFFIC_LIGHT = 1, 2, 3, 5, 7, 9
VEHICLE_IDS = [BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK]

MAX_DISPLAY_WIDTH = 960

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
# Helpers
# ----------------------------------------------------------------------------
def resolve_demo_path(mode):
    p = os.path.join(BASE_DIR, DEMO_VIDEOS[mode])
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


def get_signal(mode, boxes_lights, frame, frame_idx, fps, red_secs, green_secs, last_signal):
    if mode == "Always RED":
        return "RED"
    if mode == "Cycle":
        period = red_secs + green_secs
        t = (frame_idx / fps) % period
        return "RED" if t < red_secs else "GREEN"
    # Auto (HSV from detected traffic light)
    votes = []
    for (x1, y1, x2, y2) in boxes_lights:
        crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
        c = classify_light(crop)
        if c:
            votes.append(c)
    if not votes:
        return last_signal
    if "RED" in votes:
        return "RED"
    if "YELLOW" in votes:
        return "YELLOW"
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
                st.image(item["path"], caption=f'{item["violation"]} | ID {item["track_id"]} | {item["time"]}',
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
    st.header("Settings")
    detect_mode = st.radio("Detection type", list(DEMO_VIDEOS.keys()))
    source = st.radio("Video source", ["Try the built-in demo", "Upload a video"])
    conf = st.slider("Confidence", 0.15, 0.90, 0.35, 0.05)
    frame_skip = st.slider("Process every Nth frame", 1, 5, 1)

    signal_mode, stop_pct, direction, red_secs, green_secs = "Auto", 0.60, "Downward", 10, 10
    if detect_mode == "Red Light Violation":
        st.subheader("Red light")
        signal_mode = st.selectbox("Signal source", ["Auto", "Always RED", "Cycle"],
                                   help="Auto reads the colour of the detected traffic light.")
        stop_pct = st.slider("Stop line position (% of frame height)", 10, 95, 60) / 100
        direction = st.radio("Vehicles move", ["Downward", "Upward"],
                             help="Downward = towards the bottom of the frame.")
        if signal_mode == "Cycle":
            red_secs = st.number_input("RED seconds", 2, 60, 10)
            green_secs = st.number_input("GREEN seconds", 2, 60, 10)

video_path, temp_file = None, None
if source == "Try the built-in demo":
    video_path = resolve_demo_path(detect_mode)
    if video_path is None:
        st.error(f"Demo video not found. Place `{DEMO_VIDEOS[detect_mode]}` (or `{FALLBACK_DEMO}`) next to app.py.")
    else:
        st.info(f"Using demo video: `{os.path.basename(video_path)}`")
else:
    up = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov", "mkv"])
    if up is not None:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
        temp_file.write(up.read())
        temp_file.flush()
        video_path = temp_file.name

c1, c2, _ = st.columns([1, 1, 4])
start = c1.button("▶ Start Detection", type="primary", disabled=video_path is None)
c2.caption("Press any widget to stop the current run.")

status_ph = st.empty()
metrics_ph = st.empty()
frame_ph = st.empty()
gallery_ph = st.empty()

# ----------------------------------------------------------------------------
# Detection run
# ----------------------------------------------------------------------------
if start and video_path:
    vehicle_model = load_vehicle_model()
    helmet_model = load_helmet_model() if detect_mode == "Helmet Violation" else None

    if detect_mode == "Helmet Violation" and helmet_model is None:
        st.error("best.pt (helmet model) not found. Run train_helmet.py or place best.pt next to app.py.")
        st.stop()

    reset_tracker(vehicle_model)
    st.session_state.violations = []
    render_gallery(gallery_ph, st.session_state.violations)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Could not open the video file.")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    progress = st.progress(0.0)

    # Helmet class ids
    no_helmet_ids = []
    if helmet_model is not None:
        for cid, name in helmet_model.names.items():
            n = name.lower()
            if "without" in n or n.startswith("no") or "no_helmet" in n or "no helmet" in n:
                no_helmet_ids.append(cid)

    flagged = set()          # track ids already captured
    prev_bottom = {}         # track id -> previous bottom-y
    last_signal = "GREEN"
    frame_idx = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_skip > 1 and frame_idx % frame_skip != 0:
            continue

        h0, w0 = frame.shape[:2]
        if w0 > MAX_DISPLAY_WIDTH:
            scale = MAX_DISPLAY_WIDTH / w0
            frame = cv2.resize(frame, (MAX_DISPLAY_WIDTH, int(h0 * scale)))
        H, W = frame.shape[:2]
        annotated = frame.copy()
        new_violation = None

        # ------------------------------ RED LIGHT ------------------------------
        if detect_mode == "Red Light Violation":
            res = vehicle_model.track(frame, persist=True, tracker="bytetrack.yaml",
                                      classes=VEHICLE_IDS + [TRAFFIC_LIGHT],
                                      conf=conf, verbose=False)[0]
            light_boxes, vehicles = [], []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
                clss = res.boxes.cls.cpu().numpy().astype(int)
                ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(clss)
                for b, c, tid in zip(xyxy, clss, ids):
                    if c == TRAFFIC_LIGHT:
                        light_boxes.append(tuple(b))
                    else:
                        vehicles.append((tuple(b), c, tid))

            signal = get_signal(signal_mode, light_boxes, frame, frame_idx, fps,
                                red_secs, green_secs, last_signal)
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
                    if direction == "Downward":
                        crossed = pb < line_y <= bottom
                    else:
                        crossed = pb > line_y >= bottom
                if tid is not None:
                    prev_bottom[tid] = bottom

                is_flagged = tid in flagged
                if crossed and signal == "RED" and tid is not None and not is_flagged:
                    flagged.add(tid)
                    is_flagged = True
                    new_violation = ("Red Light Crossing", tid, f"signal=RED, class={vehicle_model.names[c]}")

                color = (0, 0, 255) if is_flagged else (255, 160, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_flagged else 2)
                label = f"{vehicle_model.names[c]} #{tid}" + (" VIOLATION" if is_flagged else "")
                put_label(annotated, label, x1, max(y1, 20), color)

            # Signal banner
            banner = {"RED": (0, 0, 255), "GREEN": (0, 160, 0), "YELLOW": (0, 200, 220)}.get(signal, (90, 90, 90))
            cv2.rectangle(annotated, (0, 0), (260, 40), banner, -1)
            cv2.putText(annotated, f"SIGNAL: {signal}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2)
            status_ph.markdown(f"**Signal:** {signal}  |  **Mode:** {signal_mode}")

        # ------------------------------- HELMET --------------------------------
        else:
            vres = vehicle_model.track(frame, persist=True, tracker="bytetrack.yaml",
                                       classes=[MOTORCYCLE], conf=conf, verbose=False)[0]
            bikes = []
            if vres.boxes is not None and len(vres.boxes) > 0:
                xyxy = vres.boxes.xyxy.cpu().numpy().astype(int)
                ids = vres.boxes.id.cpu().numpy().astype(int) if vres.boxes.id is not None else [None] * len(xyxy)
                for b, tid in zip(xyxy, ids):
                    bikes.append((tuple(b), tid))

            hres = helmet_model.predict(frame, conf=conf, verbose=False)[0]
            no_helmets = []
            if hres.boxes is not None:
                for b, c, p in zip(hres.boxes.xyxy.cpu().numpy().astype(int),
                                   hres.boxes.cls.cpu().numpy().astype(int),
                                   hres.boxes.conf.cpu().numpy()):
                    x1, y1, x2, y2 = b
                    if c in no_helmet_ids:
                        no_helmets.append((tuple(b), p))
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        put_label(annotated, f"NO HELMET {p:.2f}", x1, max(y1, 20), (0, 0, 255))
                    else:
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 170, 0), 2)
                        put_label(annotated, f"HELMET {p:.2f}", x1, max(y1, 20), (0, 140, 0))

            for (bx1, by1, bx2, by2), tid in bikes:
                is_flagged = tid in flagged
                bw, bh = bx2 - bx1, by2 - by1
                # rider's head sits above the motorcycle box
                ex1, ex2 = bx1 - int(0.2 * bw), bx2 + int(0.2 * bw)
                ey1 = by1 - int(0.9 * bh)
                for (hx1, hy1, hx2, hy2), p in no_helmets:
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

        # ------------------------- capture + live display ----------------------
        if new_violation:
            vtype, tid, extra = new_violation
            cv2.rectangle(annotated, (0, 0), (W - 1, H - 1), (0, 0, 255), 6)
            row, path = save_violation(annotated, vtype, tid, extra)
            row["path"] = path
            st.session_state.violations.append(row)
            render_gallery(gallery_ph, st.session_state.violations)

        # >>> this is what makes the detection video visible while it runs <<<
        frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB",
                       use_container_width=True)

        metrics_ph.metric("Violations captured", len(st.session_state.violations))
        if total:
            progress.progress(min(frame_idx / total, 1.0))

    cap.release()
    progress.empty()
    st.success(f"Finished. {len(st.session_state.violations)} violation(s) captured.")

if temp_file is not None and not start:
    pass  # temp file is cleaned up by the OS; kept so the upload can be re-run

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
