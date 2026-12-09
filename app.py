# import os
# import shutil
# import subprocess
# import tempfile
# import threading
# import time
# from datetime import datetime

# import cv2
# import numpy as np
# import pandas as pd
# import streamlit as st
# from ultralytics import YOLO

# try:
#     import av
#     from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
#     WEBRTC_OK = True
# except Exception:
#     WEBRTC_OK = False
#     VideoProcessorBase = object

# # ----------------------------------------------------------------------------
# # Paths / constants
# # ----------------------------------------------------------------------------
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# VIOLATION_DIR = os.path.join(BASE_DIR, "violations")
# LOG_CSV = os.path.join(VIOLATION_DIR, "violation_log.csv")
# os.makedirs(VIOLATION_DIR, exist_ok=True)

# RED_DEMO = "red_light_demo.mp4"
# HELMET_DEMO = "helmet_demo.mp4"
# FALLBACK_DEMO = "demo_video.mp4"

# SRC_RED_DEMO = "Demo: Red Light Crossing"
# SRC_HELMET_DEMO = "Demo: Helmet Detection"
# SRC_LIVE = "Live camera (browser webcam)"
# SRC_UPLOAD = "Upload a video"
# SOURCES = [SRC_RED_DEMO, SRC_HELMET_DEMO, SRC_LIVE, SRC_UPLOAD]

# MODE_RED = "Red Light Violation"
# MODE_HELMET = "Helmet Violation"

# BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK, TRAFFIC_LIGHT = 1, 2, 3, 5, 7, 9
# VEHICLE_IDS = [BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK]

# MAX_WIDTH = 960

# st.set_page_config(page_title="Smart Traffic Violation Detection", layout="wide")


# # ----------------------------------------------------------------------------
# # Models
# # ----------------------------------------------------------------------------
# @st.cache_resource
# def load_vehicle_model():
#     path = os.path.join(BASE_DIR, "yolov8n.pt")
#     return YOLO(path if os.path.exists(path) else "yolov8n.pt")


# @st.cache_resource
# def load_helmet_model():
#     path = os.path.join(BASE_DIR, "best.pt")
#     return YOLO(path) if os.path.exists(path) else None


# def reset_tracker(model):
#     if getattr(model, "predictor", None) is not None:
#         model.predictor = None


# # ----------------------------------------------------------------------------
# # Helpers
# # ----------------------------------------------------------------------------
# def demo_path(name):
#     p = os.path.join(BASE_DIR, name)
#     if os.path.exists(p):
#         return p
#     p = os.path.join(BASE_DIR, FALLBACK_DEMO)
#     return p if os.path.exists(p) else None


# def fit(frame):
#     h, w = frame.shape[:2]
#     if w > MAX_WIDTH:
#         s = MAX_WIDTH / w
#         frame = cv2.resize(frame, (MAX_WIDTH, int(h * s)))
#     return frame


# def classify_light(crop_bgr):
#     if crop_bgr is None or crop_bgr.size == 0:
#         return None
#     hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
#     h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
#     bright = (s > 90) & (v > 120)
#     red = bright & ((h <= 10) | (h >= 165))
#     yellow = bright & (h > 15) & (h <= 35)
#     green = bright & (h > 40) & (h <= 90)
#     counts = {"RED": int(red.sum()), "YELLOW": int(yellow.sum()), "GREEN": int(green.sum())}
#     best = max(counts, key=counts.get)
#     return best if counts[best] >= 6 else None


# def put_label(img, text, x, y, color):
#     (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
#     cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), color, -1)
#     cv2.putText(img, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


# def crop_box(frame, box, pad=0.15, min_w=240):
#     """Crop the violating vehicle (with a little padding) out of the frame."""
#     H, W = frame.shape[:2]
#     x1, y1, x2, y2 = box
#     px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
#     x1, y1 = max(x1 - px, 0), max(y1 - py, 0)
#     x2, y2 = min(x2 + px, W), min(y2 + py, H)
#     crop = frame[y1:y2, x1:x2]
#     if crop.size == 0:
#         return frame
#     if crop.shape[1] < min_w:  # upscale tiny crops so they're readable
#         s = min_w / crop.shape[1]
#         crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
#     return cv2.copyMakeBorder(crop, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 255))


# def save_violation(frame_bgr, vtype, track_id, extra=""):
#     ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
#     fname = f"{vtype.replace(' ', '_')}_{track_id}_{ts}.jpg"
#     path = os.path.join(VIOLATION_DIR, fname)
#     cv2.imwrite(path, frame_bgr)
#     row = {
#         "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "violation": vtype,
#         "track_id": track_id,
#         "details": extra,
#         "image": fname,
#     }
#     pd.DataFrame([row]).to_csv(LOG_CSV, mode="a", header=not os.path.exists(LOG_CSV), index=False)
#     row["path"] = path
#     return row


# def clear_log(delete_images=False):
#     """Delete all records from the violation log (and optionally the screenshots)."""
#     if os.path.exists(LOG_CSV):
#         os.remove(LOG_CSV)
#     if delete_images:
#         for f in os.listdir(VIOLATION_DIR):
#             if f.lower().endswith(".jpg"):
#                 try:
#                     os.remove(os.path.join(VIOLATION_DIR, f))
#                 except OSError:
#                     pass
#     st.session_state.violations = []


# def render_gallery(container, violations):
#     with container.container():
#         st.subheader(f"Captured violations ({len(violations)})")
#         if not violations:
#             st.info("No violations captured yet.")
#             return
#         cols = st.columns(3)
#         for i, item in enumerate(reversed(violations)):
#             with cols[i % 3]:
#                 st.image(item["path"],
#                          caption=f'{item["violation"]} | ID {item["track_id"]} | {item["time"]}',
#                          use_container_width=True)


# def to_h264(src, dst):
#     """Convert OpenCV output to browser-playable H.264. Returns True on success."""
#     exe = None
#     try:
#         import imageio_ffmpeg
#         exe = imageio_ffmpeg.get_ffmpeg_exe()
#     except Exception:
#         exe = shutil.which("ffmpeg")
#     if not exe:
#         return False
#     try:
#         subprocess.run([exe, "-y", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
#                         "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", "-an", dst],
#                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
#         return os.path.exists(dst) and os.path.getsize(dst) > 0
#     except Exception:
#         return False


# # ----------------------------------------------------------------------------
# # Detection engine (same logic for files and live)
# #   detect()  -> runs the models, updates state, captures violations
# #   draw()    -> cheap, draws the latest state on any frame
# # ----------------------------------------------------------------------------
# class Engine:
#     def __init__(self, mode, vm, hm, conf=0.35, imgsz=480, signal_mode="Auto",
#                  stop_pct=0.60, direction="Downward", red_secs=10, green_secs=10):
#         self.mode, self.vm, self.hm = mode, vm, hm
#         self.conf, self.imgsz = conf, imgsz
#         self.signal_mode, self.stop_pct, self.direction = signal_mode, stop_pct, direction
#         self.red_secs, self.green_secs = red_secs, green_secs

#         self.no_ids = []
#         if hm is not None:
#             for cid, name in hm.names.items():
#                 n = name.lower()
#                 if "without" in n or n.startswith("no") or "no_helmet" in n or "no helmet" in n:
#                     self.no_ids.append(cid)

#         self.lock = threading.Lock()
#         self.lights, self.vehicles, self.bikes = [], [], []
#         self.helm_yes, self.helm_no = [], []
#         self.auto_signal = "GREEN"
#         self.flagged, self.prev_bottom = set(), {}
#         self.violations = []
#         reset_tracker(vm)

#     # ---- signal -----------------------------------------------------------
#     def current_signal(self, t):
#         if self.signal_mode == "Always RED":
#             return "RED"
#         if self.signal_mode == "Cycle":
#             return "RED" if (t % (self.red_secs + self.green_secs)) < self.red_secs else "GREEN"
#         return self.auto_signal

#     # ---- heavy part -------------------------------------------------------
#     def detect(self, frame, t):
#         H, W = frame.shape[:2]
#         new = None

#         if self.mode == MODE_RED:
#             res = self.vm.track(frame, persist=True, tracker="bytetrack.yaml",
#                                 classes=VEHICLE_IDS + [TRAFFIC_LIGHT], conf=self.conf,
#                                 imgsz=self.imgsz, verbose=False)[0]
#             lights, vehicles = [], []
#             if res.boxes is not None and len(res.boxes) > 0:
#                 xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
#                 clss = res.boxes.cls.cpu().numpy().astype(int)
#                 ids = (res.boxes.id.cpu().numpy().astype(int)
#                        if res.boxes.id is not None else [None] * len(clss))
#                 for b, c, tid in zip(xyxy, clss, ids):
#                     if c == TRAFFIC_LIGHT:
#                         lights.append(tuple(int(v) for v in b))
#                     else:
#                         vehicles.append((tuple(int(v) for v in b), self.vm.names[c], tid))

#             if self.signal_mode == "Auto":
#                 votes = []
#                 for (x1, y1, x2, y2) in lights:
#                     c = classify_light(frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)])
#                     if c:
#                         votes.append(c)
#                 if votes:
#                     self.auto_signal = ("RED" if "RED" in votes else
#                                         "YELLOW" if "YELLOW" in votes else "GREEN")
#             signal = self.current_signal(t)

#             line_y = int(H * self.stop_pct)
#             for (x1, y1, x2, y2), cname, tid in vehicles:
#                 if tid is None:
#                     continue
#                 if tid in self.prev_bottom:
#                     pb = self.prev_bottom[tid]
#                     crossed = (pb < line_y <= y2) if self.direction == "Downward" else (pb > line_y >= y2)
#                     if crossed and signal == "RED" and tid not in self.flagged:
#                         self.flagged.add(tid)
#                         new = ("Red Light Crossing", tid, f"signal=RED, class={cname}",
#                                (x1, y1, x2, y2))
#                 self.prev_bottom[tid] = y2

#             with self.lock:
#                 self.lights, self.vehicles = lights, vehicles

#         else:
#             vres = self.vm.track(frame, persist=True, tracker="bytetrack.yaml",
#                                  classes=[MOTORCYCLE], conf=self.conf,
#                                  imgsz=self.imgsz, verbose=False)[0]
#             bikes = []
#             if vres.boxes is not None and len(vres.boxes) > 0:
#                 xyxy = vres.boxes.xyxy.cpu().numpy().astype(int)
#                 ids = (vres.boxes.id.cpu().numpy().astype(int)
#                        if vres.boxes.id is not None else [None] * len(xyxy))
#                 for b, tid in zip(xyxy, ids):
#                     bikes.append((tuple(int(v) for v in b), tid))

#             yes, no = [], []
#             hres = self.hm.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
#             if hres.boxes is not None:
#                 for b, c, p in zip(hres.boxes.xyxy.cpu().numpy().astype(int),
#                                    hres.boxes.cls.cpu().numpy().astype(int),
#                                    hres.boxes.conf.cpu().numpy()):
#                     (no if c in self.no_ids else yes).append((tuple(int(v) for v in b), float(p)))

#             for (bx1, by1, bx2, by2), tid in bikes:
#                 if tid is None or tid in self.flagged:
#                     continue
#                 bw, bh = bx2 - bx1, by2 - by1
#                 ex1, ex2 = bx1 - int(0.2 * bw), bx2 + int(0.2 * bw)
#                 ey1 = by1 - int(0.9 * bh)           # rider's head is above the bike box
#                 for (hx1, hy1, hx2, hy2), p in no:
#                     cx, cy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
#                     if ex1 <= cx <= ex2 and ey1 <= cy <= by2:
#                         self.flagged.add(tid)
#                         new = ("No Helmet", tid, f"confidence={p:.2f}",
#                                (bx1, max(ey1, 0), bx2, by2))   # bike + rider
#                         break

#             with self.lock:
#                 self.bikes, self.helm_yes, self.helm_no = bikes, yes, no

#         if new:
#             vtype, tid, extra, box = new
#             annotated = self.draw(frame, t)
#             shot = crop_box(annotated, box)   # only the vehicle, not the whole frame
#             self.violations.append(save_violation(shot, vtype, tid, extra))
#         return new is not None

#     # ---- light part -------------------------------------------------------
#     def draw(self, frame, t):
#         out = frame.copy()
#         H, W = out.shape[:2]
#         with self.lock:
#             lights, vehicles = list(self.lights), list(self.vehicles)
#             bikes = list(self.bikes)
#             yes, no = list(self.helm_yes), list(self.helm_no)

#         if self.mode == MODE_RED:
#             signal = self.current_signal(t)
#             line_y = int(H * self.stop_pct)
#             lc = (0, 0, 255) if signal == "RED" else (0, 200, 0)
#             cv2.line(out, (0, line_y), (W, line_y), lc, 3)
#             put_label(out, "STOP LINE", 10, line_y - 6, lc)
#             for (x1, y1, x2, y2) in lights:
#                 cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
#             for (x1, y1, x2, y2), cname, tid in vehicles:
#                 fl = tid in self.flagged
#                 col = (0, 0, 255) if fl else (255, 160, 0)
#                 cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if fl else 2)
#                 put_label(out, f"{cname} #{tid}" + (" VIOLATION" if fl else ""), x1, max(y1, 20), col)
#             banner = {"RED": (0, 0, 255), "GREEN": (0, 160, 0), "YELLOW": (0, 200, 220)}.get(signal, (90, 90, 90))
#             cv2.rectangle(out, (0, 0), (260, 40), banner, -1)
#             cv2.putText(out, f"SIGNAL: {signal}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
#         else:
#             for (x1, y1, x2, y2), p in yes:
#                 cv2.rectangle(out, (x1, y1), (x2, y2), (0, 170, 0), 2)
#                 put_label(out, f"HELMET {p:.2f}", x1, max(y1, 20), (0, 140, 0))
#             for (x1, y1, x2, y2), p in no:
#                 cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
#                 put_label(out, f"NO HELMET {p:.2f}", x1, max(y1, 20), (0, 0, 255))
#             for (x1, y1, x2, y2), tid in bikes:
#                 fl = tid in self.flagged
#                 col = (0, 0, 255) if fl else (255, 160, 0)
#                 cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if fl else 2)
#                 put_label(out, f"motorcycle #{tid}" + (" VIOLATION" if fl else ""), x1, max(y1, 20), col)
#         return out


# # ----------------------------------------------------------------------------
# # Live processor (WebRTC): smooth video, detection runs in a background thread
# # ----------------------------------------------------------------------------
# class LiveProcessor(VideoProcessorBase):
#     def __init__(self):
#         self.engine = None
#         self.latest = None
#         self.lock = threading.Lock()
#         self.stop = False
#         self.t0 = time.time()
#         self.thread = threading.Thread(target=self._worker, daemon=True)
#         self.thread.start()

#     def _worker(self):
#         while not self.stop:
#             with self.lock:
#                 f, self.latest = self.latest, None
#             eng = self.engine
#             if f is None or eng is None:
#                 time.sleep(0.01)
#                 continue
#             try:
#                 eng.detect(f, time.time() - self.t0)
#             except Exception:
#                 pass

#     def recv(self, frame):
#         img = fit(frame.to_ndarray(format="bgr24"))
#         eng = self.engine
#         if eng is not None:
#             with self.lock:
#                 self.latest = img.copy()
#             img = eng.draw(img, time.time() - self.t0)
#         return av.VideoFrame.from_ndarray(img, format="bgr24")

#     def on_ended(self):
#         self.stop = True


# # ----------------------------------------------------------------------------
# # UI
# # ----------------------------------------------------------------------------
# st.title("🚦 Smart Traffic Violation Detection")
# st.caption("YOLOv8 + ByteTrack | Red-light crossing and helmet violation detection")

# for k, v in (("violations", []), ("result_video", None)):
#     if k not in st.session_state:
#         st.session_state[k] = v

# with st.sidebar:
#     st.header("Video source")
#     source = st.radio("Choose source", SOURCES)
#     if source == SRC_RED_DEMO:
#         detect_mode = MODE_RED
#         st.info("Detection type: Red Light Violation")
#     elif source == SRC_HELMET_DEMO:
#         detect_mode = MODE_HELMET
#         st.info("Detection type: Helmet Violation")
#     else:
#         detect_mode = st.radio("Detection type", [MODE_RED, MODE_HELMET])

#     st.header("Performance")
#     conf = st.slider("Confidence", 0.15, 0.90, 0.35, 0.05)
#     imgsz = st.select_slider("Inference size (smaller = faster)", options=[320, 416, 480, 640], value=480)
#     stride = 2
#     if source != SRC_LIVE:
#         stride = st.slider("Analyse every Nth frame", 1, 4, 2,
#                            help="Higher = faster analysis. The output video still keeps every frame.")

#     signal_mode, stop_pct, direction, red_secs, green_secs = "Auto", 0.60, "Downward", 10, 10
#     if detect_mode == MODE_RED:
#         st.header("Red light")
#         signal_mode = st.selectbox("Signal source", ["Auto", "Always RED", "Cycle"],
#                                    help="Auto reads the colour of the detected traffic light.")
#         stop_pct = st.slider("Stop line position (% of frame height)", 10, 95, 60) / 100
#         direction = st.radio("Vehicles move", ["Downward", "Upward"])
#         if signal_mode == "Cycle":
#             red_secs = st.number_input("RED seconds", 2, 60, 10)
#             green_secs = st.number_input("GREEN seconds", 2, 60, 10)

# vehicle_model = load_vehicle_model()
# helmet_model = load_helmet_model() if detect_mode == MODE_HELMET else None
# if detect_mode == MODE_HELMET and helmet_model is None:
#     st.error("best.pt (helmet model) not found. Run train_helmet.py or place best.pt next to app.py.")
#     st.stop()


# def make_engine():
#     return Engine(detect_mode, vehicle_model, helmet_model, conf, imgsz, signal_mode,
#                   stop_pct, direction, red_secs, green_secs)


# # =============================== LIVE MODE ===================================
# if source == SRC_LIVE:
#     if not WEBRTC_OK:
#         st.error("Live mode needs: pip install streamlit-webrtc av")
#         st.stop()
#     st.info("Click START, allow camera access, and the live detection appears below.")
#     ctx = webrtc_streamer(
#         key="live-detect",
#         video_processor_factory=LiveProcessor,
#         media_stream_constraints={"video": {"width": {"ideal": 960}}, "audio": False},
#         rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
#         async_processing=True,
#     )
#     gallery_ph = st.empty()          # screenshots appear below the video
#     if ctx.video_processor is not None:
#         proc = ctx.video_processor
#         if proc.engine is None or proc.engine.mode != detect_mode:
#             proc.engine = make_engine()
#         else:  # keep tracking, just refresh the settings
#             e = proc.engine
#             e.conf, e.imgsz, e.signal_mode = conf, imgsz, signal_mode
#             e.stop_pct, e.direction, e.red_secs, e.green_secs = stop_pct, direction, red_secs, green_secs
#         shown = -1
#         while ctx.state.playing:
#             n = len(proc.engine.violations)
#             if n != shown:
#                 st.session_state.violations = list(proc.engine.violations)
#                 render_gallery(gallery_ph, st.session_state.violations)
#                 shown = n
#             time.sleep(0.5)
#     else:
#         render_gallery(gallery_ph, st.session_state.violations)

# # ============================ DEMO / UPLOAD MODE =============================
# else:
#     video_path, ready = None, True
#     if source == SRC_RED_DEMO:
#         video_path = demo_path(RED_DEMO)
#     elif source == SRC_HELMET_DEMO:
#         video_path = demo_path(HELMET_DEMO)
#     else:
#         up = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov", "mkv"])
#         if up is not None:
#             tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
#             tmp.write(up.read())
#             tmp.flush()
#             video_path = tmp.name

#     if video_path is None:
#         ready = False
#         if source != SRC_UPLOAD:
#             want = RED_DEMO if source == SRC_RED_DEMO else HELMET_DEMO
#             st.error(f"Place `{want}` (or `{FALLBACK_DEMO}`) next to app.py.")
#     elif source != SRC_UPLOAD:
#         st.info(f"Using demo video: `{os.path.basename(video_path)}`")

#     start = st.button("▶ Analyse & Play", type="primary", disabled=not ready)
#     status_ph = st.empty()
#     progress_ph = st.empty()
#     preview_ph = st.empty()
#     result_ph = st.container()
#     gallery_ph = st.empty()          # screenshots appear below the video

#     if start and ready:
#         engine = make_engine()
#         st.session_state.violations = []
#         st.session_state.result_video = None
#         render_gallery(gallery_ph, [])

#         cap = cv2.VideoCapture(video_path)
#         if not cap.isOpened():
#             st.error("Could not open the video file.")
#             st.stop()
#         fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
#         if fps < 1 or fps > 120:
#             fps = 25.0
#         total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

#         work = tempfile.mkdtemp()
#         raw_path, final_path = os.path.join(work, "raw.mp4"), os.path.join(work, "final.mp4")
#         writer = None
#         progress = progress_ph.progress(0.0)
#         t_start = time.time()
#         idx, shown = 0, 0

#         try:
#             while True:
#                 ok, frame = cap.read()
#                 if not ok:
#                     break
#                 frame = fit(frame)
#                 if writer is None:
#                     h, w = frame.shape[:2]
#                     writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
#                 t = idx / fps
#                 if idx % stride == 0:
#                     engine.detect(frame, t)
#                 out = engine.draw(frame, t)
#                 writer.write(out)
#                 idx += 1

#                 if len(engine.violations) != shown:
#                     shown = len(engine.violations)
#                     st.session_state.violations = list(engine.violations)
#                     render_gallery(gallery_ph, st.session_state.violations)

#                 if idx % 10 == 0:
#                     preview_ph.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB",
#                                      output_format="JPEG", use_container_width=True)
#                     speed = idx / max(time.time() - t_start, 1e-6)
#                     if total:
#                         progress.progress(min(idx / total, 1.0))
#                     status_ph.markdown(f"Analysing frame **{idx}/{total or '?'}**  |  {speed:.1f} frames/s  |  "
#                                        f"violations: **{shown}**")
#         finally:
#             cap.release()
#             if writer is not None:
#                 writer.release()

#         progress_ph.empty()
#         preview_ph.empty()

#         if idx == 0 or not os.path.exists(raw_path):
#             st.error("No frames could be read from the video.")
#             st.stop()

#         status_ph.markdown("Encoding video for smooth playback…")
#         playable = final_path if to_h264(raw_path, final_path) else raw_path
#         if playable == raw_path:
#             st.warning("H.264 conversion unavailable (install `imageio-ffmpeg`). "
#                        "The video may not play in the browser; use the download button.")
#         with open(playable, "rb") as f:
#             st.session_state.result_video = f.read()
#         st.session_state.violations = list(engine.violations)
#         render_gallery(gallery_ph, st.session_state.violations)
#         status_ph.success(f"Done in {time.time() - t_start:.0f}s. "
#                           f"{len(engine.violations)} violation(s) captured.")
#         shutil.rmtree(work, ignore_errors=True)

#     if st.session_state.result_video:
#         with result_ph:
#             st.subheader("Detection result")
#             st.video(st.session_state.result_video, format="video/mp4")
#             st.download_button("⬇ Download annotated video", st.session_state.result_video,
#                                "detection_result.mp4", "video/mp4")

#     if not start:
#         render_gallery(gallery_ph, st.session_state.violations)

# # ----------------------------------------------------------------------------
# # Log
# # ----------------------------------------------------------------------------
# if os.path.exists(LOG_CSV):
#     with st.expander("Violation log (CSV)"):
#         df = pd.read_csv(LOG_CSV)
#         st.dataframe(df, use_container_width=True)
#         c1, c2 = st.columns(2)
#         c1.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
#                            "violation_log.csv", "text/csv")
#         also_img = st.checkbox("Also delete saved screenshots", value=False)
#         if c2.button("🗑 Delete all records", type="secondary"):
#             clear_log(also_img)
#             st.rerun()
import os
import shutil
import subprocess
import tempfile
import threading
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
SRC_IMAGE = "Upload an image"
SRC_UPLOAD = "Upload a video"
SOURCES = [SRC_RED_DEMO, SRC_HELMET_DEMO, SRC_IMAGE, SRC_UPLOAD]

MODE_RED = "Red Light Violation"
MODE_HELMET = "Helmet Violation"
MODE_BOTH = "Red Light + Helmet Violations"

BICYCLE, CAR, MOTORCYCLE, BUS, RICKSHAW, TRAFFIC_LIGHT = 1, 2, 3, 5, 7, 9
VEHICLE_IDS = [BICYCLE, CAR, MOTORCYCLE, BUS, RICKSHAW]

MAX_WIDTH = 960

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
    if getattr(model, "predictor", None) is not None:
        model.predictor = None


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def demo_path(name):
    p = os.path.join(BASE_DIR, name)
    if os.path.exists(p):
        return p
    p = os.path.join(BASE_DIR, FALLBACK_DEMO)
    return p if os.path.exists(p) else None


def display_vehicle_name(name):
    return "rickshaw" if name.lower() == "truck" else name


def fit(frame):
    h, w = frame.shape[:2]
    if w > MAX_WIDTH:
        s = MAX_WIDTH / w
        frame = cv2.resize(frame, (MAX_WIDTH, int(h * s)))
    return frame


def classify_light(crop_bgr):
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


def put_label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def crop_box(frame, box, pad=0.15, min_w=240):
    """Crop the violating vehicle (with a little padding) out of the frame."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(x1 - px, 0), max(y1 - py, 0)
    x2, y2 = min(x2 + px, W), min(y2 + py, H)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return frame
    if crop.shape[1] < min_w:  # upscale tiny crops so they're readable
        s = min_w / crop.shape[1]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 255))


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
    row["path"] = path
    return row


def clear_log(delete_images=False):
    """Delete all records from the violation log (and optionally the screenshots)."""
    if os.path.exists(LOG_CSV):
        os.remove(LOG_CSV)
    if delete_images:
        for f in os.listdir(VIOLATION_DIR):
            if f.lower().endswith(".jpg"):
                try:
                    os.remove(os.path.join(VIOLATION_DIR, f))
                except OSError:
                    pass
    st.session_state.violations = []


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


def to_h264(src, dst):
    """Convert OpenCV output to browser-playable H.264. Returns True on success."""
    exe = None
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if not exe:
        return False
    try:
        subprocess.run([exe, "-y", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                        "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", "-an", dst],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.exists(dst) and os.path.getsize(dst) > 0
    except Exception:
        return False


# ----------------------------------------------------------------------------
# Detection engine for demo and uploaded videos
#   detect()  -> runs the models, updates state, captures violations
#   draw()    -> cheap, draws the latest state on any frame
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self, mode, vm, hm, conf=0.35, imgsz=480, signal_mode="Auto",
                 stop_pct=0.60, direction="Downward", red_secs=10, green_secs=10):
        self.mode, self.vm, self.hm = mode, vm, hm
        self.conf, self.imgsz = conf, imgsz
        self.signal_mode, self.stop_pct, self.direction = signal_mode, stop_pct, direction
        self.red_secs, self.green_secs = red_secs, green_secs

        self.no_ids = []
        if hm is not None:
            for cid, name in hm.names.items():
                n = name.lower()
                if "without" in n or n.startswith("no") or "no_helmet" in n or "no helmet" in n:
                    self.no_ids.append(cid)

        self.lock = threading.Lock()
        self.lights, self.vehicles, self.bikes = [], [], []
        self.helm_yes, self.helm_no = [], []
        self.auto_signal = "GREEN"
        self.flagged_red, self.flagged_helmet = set(), set()
        self.prev_bottom = {}
        self.violations = []
        reset_tracker(vm)

    # ---- signal -----------------------------------------------------------
    def current_signal(self, t):
        if self.signal_mode == "Always RED":
            return "RED"
        if self.signal_mode == "Cycle":
            return "RED" if (t % (self.red_secs + self.green_secs)) < self.red_secs else "GREEN"
        return self.auto_signal

    # ---- heavy part -------------------------------------------------------
    def detect(self, frame, t):
        H, W = frame.shape[:2]
        events = []
        detect_red = self.mode in (MODE_RED, MODE_BOTH)
        detect_helmet = self.mode in (MODE_HELMET, MODE_BOTH)
        lights, vehicles, bikes = [], [], []

        if detect_red:
            res = self.vm.track(frame, persist=True, tracker="bytetrack.yaml",
                                classes=VEHICLE_IDS + [TRAFFIC_LIGHT], conf=self.conf,
                                imgsz=self.imgsz, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
                clss = res.boxes.cls.cpu().numpy().astype(int)
                ids = (res.boxes.id.cpu().numpy().astype(int)
                       if res.boxes.id is not None else [None] * len(clss))
                for b, c, tid in zip(xyxy, clss, ids):
                    if c == TRAFFIC_LIGHT:
                        lights.append(tuple(int(v) for v in b))
                    else:
                        box = tuple(int(v) for v in b)
                        vehicles.append((box, display_vehicle_name(self.vm.names[c]), tid))
                        if detect_helmet and c == MOTORCYCLE:
                            bikes.append((box, tid))

            if self.signal_mode == "Auto":
                votes = []
                for (x1, y1, x2, y2) in lights:
                    c = classify_light(frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)])
                    if c:
                        votes.append(c)
                if votes:
                    self.auto_signal = ("RED" if "RED" in votes else
                                        "YELLOW" if "YELLOW" in votes else "GREEN")
            signal = self.current_signal(t)

            line_y = int(H * self.stop_pct)
            for (x1, y1, x2, y2), cname, tid in vehicles:
                if tid is None:
                    continue
                if tid in self.prev_bottom:
                    pb = self.prev_bottom[tid]
                    crossed = (pb < line_y <= y2) if self.direction == "Downward" else (pb > line_y >= y2)
                    if crossed and signal == "RED" and tid not in self.flagged_red:
                        self.flagged_red.add(tid)
                        events.append(("Red Light Crossing", tid, f"signal=RED, class={cname}",
                                       (x1, y1, x2, y2)))
                self.prev_bottom[tid] = y2

            with self.lock:
                self.lights, self.vehicles = lights, vehicles

        elif detect_helmet:
            vres = self.vm.track(frame, persist=True, tracker="bytetrack.yaml",
                                 classes=[MOTORCYCLE], conf=self.conf,
                                 imgsz=self.imgsz, verbose=False)[0]
            if vres.boxes is not None and len(vres.boxes) > 0:
                xyxy = vres.boxes.xyxy.cpu().numpy().astype(int)
                ids = (vres.boxes.id.cpu().numpy().astype(int)
                       if vres.boxes.id is not None else [None] * len(xyxy))
                for b, tid in zip(xyxy, ids):
                    bikes.append((tuple(int(v) for v in b), tid))

        if detect_helmet:
            yes, no = [], []
            hres = self.hm.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
            if hres.boxes is not None:
                for b, c, p in zip(hres.boxes.xyxy.cpu().numpy().astype(int),
                                   hres.boxes.cls.cpu().numpy().astype(int),
                                   hres.boxes.conf.cpu().numpy()):
                    (no if c in self.no_ids else yes).append((tuple(int(v) for v in b), float(p)))

            for (bx1, by1, bx2, by2), tid in bikes:
                if tid is None or tid in self.flagged_helmet:
                    continue
                bw, bh = bx2 - bx1, by2 - by1
                ex1, ex2 = bx1 - int(0.2 * bw), bx2 + int(0.2 * bw)
                ey1 = by1 - int(0.9 * bh)           # rider's head is above the bike box
                for (hx1, hy1, hx2, hy2), p in no:
                    cx, cy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                    if ex1 <= cx <= ex2 and ey1 <= cy <= by2:
                        self.flagged_helmet.add(tid)
                        events.append(("No Helmet", tid, f"confidence={p:.2f}",
                                       (bx1, max(ey1, 0), bx2, by2)))
                        break

            with self.lock:
                self.bikes, self.helm_yes, self.helm_no = bikes, yes, no

        if events:
            annotated = self.draw(frame, t)
            for vtype, tid, extra, box in events:
                shot = crop_box(annotated, box)
                self.violations.append(save_violation(shot, vtype, tid, extra))
        return bool(events)

    # ---- light part -------------------------------------------------------
    def draw(self, frame, t):
        out = frame.copy()
        H, W = out.shape[:2]
        with self.lock:
            lights, vehicles = list(self.lights), list(self.vehicles)
            bikes = list(self.bikes)
            yes, no = list(self.helm_yes), list(self.helm_no)

        if self.mode in (MODE_RED, MODE_BOTH):
            signal = self.current_signal(t)
            line_y = int(H * self.stop_pct)
            lc = (0, 0, 255) if signal == "RED" else (0, 200, 0)
            cv2.line(out, (0, line_y), (W, line_y), lc, 3)
            put_label(out, "STOP LINE", 10, line_y - 6, lc)
            for (x1, y1, x2, y2) in lights:
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
            for (x1, y1, x2, y2), cname, tid in vehicles:
                fl = tid in self.flagged_red
                col = (0, 0, 255) if fl else (255, 160, 0)
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if fl else 2)
                put_label(out, f"{cname} #{tid}" + (" VIOLATION" if fl else ""), x1, max(y1, 20), col)
            banner = {"RED": (0, 0, 255), "GREEN": (0, 160, 0), "YELLOW": (0, 200, 220)}.get(signal, (90, 90, 90))
            cv2.rectangle(out, (0, 0), (260, 40), banner, -1)
            cv2.putText(out, f"SIGNAL: {signal}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if self.mode in (MODE_HELMET, MODE_BOTH):
            for (x1, y1, x2, y2), p in yes:
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 170, 0), 2)
                put_label(out, f"HELMET {p:.2f}", x1, max(y1, 20), (0, 140, 0))
            for (x1, y1, x2, y2), p in no:
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
                put_label(out, f"NO HELMET {p:.2f}", x1, max(y1, 20), (0, 0, 255))
            for (x1, y1, x2, y2), tid in bikes:
                fl = tid in self.flagged_helmet
                col = (0, 0, 255) if fl else (255, 160, 0)
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if fl else 2)
                put_label(out, f"motorcycle #{tid}" + (" VIOLATION" if fl else ""), x1, max(y1, 20), col)
        return out


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🚦 Smart Traffic Violation Detection")
st.caption("YOLOv8 + ByteTrack | Red-light crossing and helmet violation detection")

for k, v in (("violations", []), ("result_video", None),
             ("result_image", None), ("result_image_name", None)):
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("Video source")
    source = st.radio("Choose source", SOURCES)
    if source == SRC_RED_DEMO:
        detect_mode = MODE_RED
        st.info("Detection type: Red Light Violation")
    elif source == SRC_HELMET_DEMO:
        detect_mode = MODE_HELMET
        st.info("Detection type: Helmet Violation")
    elif source == SRC_UPLOAD:
        detect_mode = st.radio(
            "Detection type", [MODE_BOTH, MODE_RED, MODE_HELMET], index=0)
    else:
        detect_mode = st.radio("Detection type", [MODE_RED, MODE_HELMET])
        if source == SRC_IMAGE:
            st.info("A still image can show detections, but red-light crossing requires video.")

    st.header("Performance")
    conf = st.slider("Confidence", 0.15, 0.90, 0.35, 0.05)
    imgsz = st.select_slider("Inference size (smaller = faster)", options=[320, 416, 480, 640], value=480)
    stride = 2
    if source != SRC_IMAGE:
        stride = st.slider("Analyse every Nth frame", 1, 4, 2,
                           help="Higher = faster analysis. The output video still keeps every frame.")

    signal_mode, stop_pct, direction, red_secs, green_secs = "Auto", 0.60, "Downward", 10, 10
    if detect_mode in (MODE_RED, MODE_BOTH):
        st.header("🔴 Red light settings")
        signal_mode = st.selectbox("Signal source", ["Auto", "Always RED", "Cycle"],
                                   help="Auto reads the colour of the detected traffic light.")
        stop_pct = st.slider("Stop line position (% of frame height)", 10, 95, 60) / 100
        direction = st.radio("Vehicles move", ["Downward", "Upward"])
        if signal_mode == "Cycle":
            red_secs = st.number_input("RED seconds", 2, 60, 10)
            green_secs = st.number_input("GREEN seconds", 2, 60, 10)

vehicle_model = load_vehicle_model()
helmet_enabled = detect_mode in (MODE_HELMET, MODE_BOTH)
helmet_model = load_helmet_model() if helmet_enabled else None
if helmet_enabled and helmet_model is None:
    st.error("best.pt (helmet model) not found. Run train_helmet.py or place best.pt next to app.py.")
    st.stop()


def make_engine():
    return Engine(detect_mode, vehicle_model, helmet_model, conf, imgsz, signal_mode,
                  stop_pct, direction, red_secs, green_secs)


# =============================== IMAGE MODE ==================================
if source == SRC_IMAGE:
    uploaded_image = st.file_uploader(
        "Upload traffic image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    start_image = st.button("▶ Analyse image", type="primary", disabled=uploaded_image is None)

    if start_image and uploaded_image is not None:
        st.session_state.violations = []
        st.session_state.result_image = None
        st.session_state.result_image_name = None
        st.session_state.result_video = None
        image_bytes = np.frombuffer(uploaded_image.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("The uploaded file could not be decoded as an image.")
        else:
            annotated = frame.copy()

            results = vehicle_model.predict(
                frame, conf=conf, imgsz=imgsz,
                classes=VEHICLE_IDS + [TRAFFIC_LIGHT], verbose=False)[0]
            for box, class_id in zip(results.boxes.xyxy.cpu().numpy().astype(int),
                                     results.boxes.cls.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = (int(value) for value in box)
                name = display_vehicle_name(vehicle_model.names[class_id])
                color = (0, 255, 255) if class_id == TRAFFIC_LIGHT else (0, 170, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                put_label(annotated, name, x1, max(y1, 20), color)

            if detect_mode == MODE_HELMET:
                bike_results = vehicle_model.predict(
                    frame, conf=conf, imgsz=imgsz, classes=[MOTORCYCLE],
                    verbose=False)[0]
                helmet_results = helmet_model.predict(
                    frame, conf=conf, imgsz=imgsz, verbose=False)[0]
                no_ids = {
                    class_id for class_id, name in helmet_model.names.items()
                    if "without" in name.lower() or name.lower().startswith("no")
                    or "no_helmet" in name.lower() or "no helmet" in name.lower()
                }
                no_helmets = []
                for box, class_id, score in zip(
                        helmet_results.boxes.xyxy.cpu().numpy().astype(int),
                        helmet_results.boxes.cls.cpu().numpy().astype(int),
                        helmet_results.boxes.conf.cpu().numpy()):
                    x1, y1, x2, y2 = (int(value) for value in box)
                    is_violation = class_id in no_ids
                    color = (0, 0, 255) if is_violation else (0, 170, 0)
                    label = helmet_model.names[class_id]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    put_label(annotated, f"{label} {score:.2f}", x1, max(y1, 20), color)
                    if is_violation:
                        no_helmets.append((x1, y1, x2, y2, float(score)))

                captured_ids = set()
                for track_id, box in enumerate(
                        bike_results.boxes.xyxy.cpu().numpy().astype(int), start=1):
                    bx1, by1, bx2, by2 = (int(value) for value in box)
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 160, 0), 2)
                    put_label(annotated, f"motorcycle #{track_id}",
                              bx1, max(by1, 20), (255, 160, 0))
                    bw, bh = bx2 - bx1, by2 - by1
                    ex1, ex2 = bx1 - int(0.2 * bw), bx2 + int(0.2 * bw)
                    ey1 = by1 - int(0.9 * bh)
                    for hx1, hy1, hx2, hy2, score in no_helmets:
                        cx, cy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                        if (track_id not in captured_ids and ex1 <= cx <= ex2
                                and ey1 <= cy <= by2):
                            captured_ids.add(track_id)
                            shot = crop_box(
                                annotated, (bx1, max(ey1, 0), bx2, by2))
                            st.session_state.violations.append(
                                save_violation(shot, "No Helmet", track_id,
                                               f"confidence={score:.2f}"))

            st.session_state.result_image = cv2.imencode(".jpg", annotated)[1].tobytes()
            st.session_state.result_image_name = uploaded_image.name

    if (st.session_state.result_image is not None and uploaded_image is not None
            and st.session_state.result_image_name == uploaded_image.name):
        st.image(st.session_state.result_image, caption="Image detections",
                 use_container_width=True)
        if detect_mode == MODE_RED:
            st.info("Red-light crossing detection requires video and is not available for a single image.")
        else:
            st.write(f"No-helmet violations captured: {len(st.session_state.violations)}")
            render_gallery(st.empty(), st.session_state.violations)

# ============================ DEMO / UPLOAD MODE =============================
else:
    video_path, ready = None, True
    if source == SRC_RED_DEMO:
        video_path = demo_path(RED_DEMO)
    elif source == SRC_HELMET_DEMO:
        video_path = demo_path(HELMET_DEMO)
    else:
        up = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov", "mkv"])
        if up is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
            tmp.write(up.read())
            tmp.flush()
            video_path = tmp.name

    if video_path is None:
        ready = False
        if source != SRC_UPLOAD:
            want = RED_DEMO if source == SRC_RED_DEMO else HELMET_DEMO
            st.error(f"Place `{want}` (or `{FALLBACK_DEMO}`) next to app.py.")
    elif source != SRC_UPLOAD:
        st.info(f"Using demo video: `{os.path.basename(video_path)}`")

    start = st.button("▶ Analyse & Play", type="primary", disabled=not ready)
    status_ph = st.empty()
    progress_ph = st.empty()
    preview_ph = st.empty()
    result_ph = st.container()
    gallery_ph = st.empty()          # screenshots appear below the video

    if start and ready:
        engine = make_engine()
        st.session_state.violations = []
        st.session_state.result_video = None
        st.session_state.result_image = None
        st.session_state.result_image_name = None
        render_gallery(gallery_ph, [])

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("Could not open the video file.")
            st.stop()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps < 1 or fps > 120:
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        work = tempfile.mkdtemp()
        raw_path, final_path = os.path.join(work, "raw.mp4"), os.path.join(work, "final.mp4")
        writer = None
        progress = progress_ph.progress(0.0)
        t_start = time.time()
        idx, shown = 0, 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = fit(frame)
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                t = idx / fps
                if idx % stride == 0:
                    engine.detect(frame, t)
                out = engine.draw(frame, t)
                writer.write(out)
                idx += 1

                if len(engine.violations) != shown:
                    shown = len(engine.violations)
                    st.session_state.violations = list(engine.violations)
                    render_gallery(gallery_ph, st.session_state.violations)

                if idx % 10 == 0:
                    preview_ph.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB",
                                     output_format="JPEG", use_container_width=True)
                    speed = idx / max(time.time() - t_start, 1e-6)
                    if total:
                        progress.progress(min(idx / total, 1.0))
                    status_ph.markdown(f"Analysing frame **{idx}/{total or '?'}**  |  {speed:.1f} frames/s  |  "
                                       f"violations: **{shown}**")
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        progress_ph.empty()
        preview_ph.empty()

        if idx == 0 or not os.path.exists(raw_path):
            st.error("No frames could be read from the video.")
            st.stop()

        status_ph.markdown("Encoding video for smooth playback…")
        playable = final_path if to_h264(raw_path, final_path) else raw_path
        if playable == raw_path:
            st.warning("H.264 conversion unavailable (install `imageio-ffmpeg`). "
                       "The video may not play in the browser; use the download button.")
        with open(playable, "rb") as f:
            st.session_state.result_video = f.read()
        st.session_state.violations = list(engine.violations)
        render_gallery(gallery_ph, st.session_state.violations)
        status_ph.success(f"Done in {time.time() - t_start:.0f}s. "
                          f"{len(engine.violations)} violation(s) captured.")
        shutil.rmtree(work, ignore_errors=True)

    if st.session_state.result_video:
        with result_ph:
            st.subheader("Detection result")
            st.video(st.session_state.result_video, format="video/mp4")
            st.download_button("⬇ Download annotated video", st.session_state.result_video,
                               "detection_result.mp4", "video/mp4")

    if not start:
        render_gallery(gallery_ph, st.session_state.violations)

# ----------------------------------------------------------------------------
# Log
# ----------------------------------------------------------------------------
if os.path.exists(LOG_CSV):
    with st.expander("Violation log (CSV)"):
        df = pd.read_csv(LOG_CSV)
        st.caption("Select a row to preview its saved violation image.")
        selection = st.dataframe(
            df, use_container_width=True, on_select="rerun",
            selection_mode="single-row")
        if "image" in df.columns and selection.selection.rows:
            row = df.iloc[selection.selection.rows[0]]
            image_name = os.path.basename(str(row["image"]))
            image_path = os.path.join(VIOLATION_DIR, image_name)
            if os.path.isfile(image_path):
                st.image(image_path, caption=image_name, use_container_width=True)
            else:
                st.warning(f"Saved violation image not found: {image_name}")
        c1, c2 = st.columns(2)
        c1.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           "violation_log.csv", "text/csv")
        also_img = st.checkbox("Also delete saved screenshots", value=False)
        if c2.button("🗑 Delete all records", type="secondary"):
            clear_log(also_img)
            st.rerun()
