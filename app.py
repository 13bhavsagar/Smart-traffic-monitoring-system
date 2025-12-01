# app.py
import streamlit as st
from streamlit_option_menu import option_menu
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from collections import defaultdict, deque
import tempfile
import os
import sqlite3
from datetime import datetime
import pandas as pd

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="Smart Traffic Monitoring System", page_icon="🚦", layout="wide"
)
DB_NAME = "violations.db"
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            violation_type TEXT,
            license_plate TEXT,
            image_path TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Create folder for saving violation images
if not os.path.exists("violations"):
    os.makedirs("violations")
# ====================== MODEL LOADING (Cached) ======================
@st.cache_resource
def load_models():
    helmet_model = YOLO(r".\models\tripling_best.pt")  
    plate_model = YOLO(r".\models\license_plate_best.pt")  
    ocr_reader = easyocr.Reader(["en"], gpu=True)
    return helmet_model, plate_model, ocr_reader


helmet_model, plate_model, reader = load_models()

# ====================== LICENSE PLATE OCR & STABILITY SYSTEM ======================
plate_pattern = re.compile(r"^[A-Z0-9]{6,10}$")
plate_history = defaultdict(lambda: deque(maxlen=15))
plate_locked = {}


def get_box_id(x1, y1, x2, y2):
    return f"{x1//25}_{(y1+y2)//50}"


def update_stable_plate(box_id, new_text):
    if box_id in plate_locked:
        return plate_locked[box_id]

    if new_text and len(new_text) >= 6:
        plate_history[box_id].append(new_text)

    if len(plate_history[box_id]) < 8:
        return ""

    counts = defaultdict(int)
    for text in plate_history[box_id]:
        counts[text] += 1

    most_common = max(counts.items(), key=lambda x: x[1])[0]
    if counts[most_common] >= 6:
        plate_locked[box_id] = most_common
        return most_common
    return ""


def correct_plate_format(text):
    text = text.upper().replace(" ", "").replace("-", "")
    if not (6 <= len(text) <= 10):
        return ""
    replace_map = {
        "O": "0",
        "I": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "0": "O",
        "1": "I",
        "5": "S",
        "8": "B",
    }
    corrected = [replace_map.get(ch, ch) for ch in text]
    return "".join(corrected)


def recognize_plate(crop):
    if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 50:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    enhanced = cv2.resize(thresh, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    try:
        result = reader.readtext(
            enhanced,
            detail=0,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ",
            paragraph=False,
        )
        if not result:
            return ""
        raw = result[0].upper()
        return correct_plate_format(raw)
    except:
        return ""


# ====================== PROCESSING FUNCTIONS ======================
CONF_THRESH = 0.30
IOU_THRESH = 0.45
IMG_SIZE = 640

def save_violation(frame, violation_type, license_plate="Unknown"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"violations/{timestamp}_{violation_type.replace(' ', '_')}.jpg"
    success = cv2.imwrite(filename, frame)
    if not success:
        st.error(f"Failed to save violation image: {filename}")
        return
    
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO violations (timestamp, violation_type, license_plate, image_path) VALUES (?, ?, ?, ?)",
              (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), violation_type, license_plate, filename))
    conn.commit()
    conn.close()
    st.success(f"Saved: {violation_type} | Plate: {license_plate}")
def process_helmet_tripling(frame):
    global tracked_offenders
    # This set lives across frames – remembers who already got punished
    if 'tracked_offenders' not in globals():
        tracked_offenders = set()

    # Reset per-frame flags
    has_no_helmet = False
    has_tripling = False

    # 1. Helmet + Tripling Detection
    results = helmet_model.predict(frame, conf=0.3, iou=0.45, imgsz=640, verbose=False)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = helmet_model.names[cls].lower()

            if "without helmet" in label:
                has_no_helmet = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
                cv2.putText(frame, f"No Helmet {conf:.2f}", (x1, y1-15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

            if "offender" in label:
                has_tripling = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 4)
                cv2.putText(frame, f"Tripling {conf:.2f}", (x1, y1-15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 3)

    # 2. License Plate Reading (Stable OCR)
    detected_plate = "Unknown"
    plate_results = plate_model(frame, verbose=False, conf=0.3)
    for r in plate_results:
        if r.boxes is None: continue
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            crop = frame[y1:y2, x1:x2]
            text = recognize_plate(crop)
            box_id = get_box_id(x1, y1, x2, y2)
            stable_plate = update_stable_plate(box_id, text)
            if stable_plate:
                detected_plate = stable_plate

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 3)
            cv2.putText(frame, stable_plate or "Reading...", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)

    # 3. SAVE ONLY ONCE PER VEHICLE
    if has_no_helmet or has_tripling:
        violation_parts = []
        if has_no_helmet: violation_parts.append("No Helmet")
        if has_tripling:  violation_parts.append("Tripling")

        violation_type = " + ".join(violation_parts) + " Violation"

        # Unique key = Plate + Violation Type
        unique_key = f"{detected_plate}_{violation_type}"

        if unique_key not in tracked_offenders:
            # SAVE ONLY THE FIRST TIME!
            save_violation(frame.copy(), violation_type, detected_plate)
            tracked_offenders.add(unique_key)

            # Big red alert
            cv2.putText(frame, f"SAVED: {violation_type}", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 5)
            cv2.putText(frame, f"Plate: {detected_plate}", (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 4)
        else:
            # Already saved → just show small reminder
            cv2.putText(frame, "Already Saved", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 255), 3)

    return frame
def process_license_plate(frame):
    results = plate_model(frame, verbose=False, conf=0.3)
    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = box.conf.item()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            text = recognize_plate(crop)
            box_id = get_box_id(x1, y1, x2, y2)
            stable_plate = update_stable_plate(box_id, text)

            zoom = cv2.resize(crop, (200, 70))
            overlay_x = x1
            overlay_y = y1 - 100
            h, w = frame.shape[:2]
            if overlay_y < 10:
                overlay_y = y2 + 10
            if overlay_y + 90 > h or overlay_x + 210 > w:
                overlay_x, overlay_y = 10, 10

            y1o = max(overlay_y, 0)
            y2o = min(overlay_y + 70, h)
            x1o = max(overlay_x, 0)
            x2o = min(overlay_x + 200, w)
            if y2o > y1o and x2o > x1o:
                frame[y1o:y2o, x1o:x2o] = zoom[: y2o - y1o, : x2o - x1o]
                cv2.rectangle(frame, (x1o, y1o), (x2o, y2o), (0, 0, 0), 2)

            if stable_plate:
                label_y = overlay_y + 90
                cv2.rectangle(
                    frame,
                    (overlay_x, label_y),
                    (overlay_x + 300, label_y + 50),
                    (0, 0, 0),
                    -1,
                )
                cv2.putText(
                    frame,
                    stable_plate,
                    (overlay_x + 10, label_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (255, 255, 255),
                    3,
                )
    return frame


# ====================== SIDEBAR MENU ======================
with st.sidebar:
    selected = option_menu(
        "Smart Traffic System",
        ["Home", "Live Detection", "Violations Log", "Guide"],
        icons=["house", "camera-video", "exclamation-triangle", "book"],
        menu_icon="car-front",
        default_index=1,
    )

# ====================== HOME ======================
if selected == "Home":
    # ====================== CLEAN PROFESSIONAL CSS ======================
    st.markdown("""
    <style>
    .main-title {
        font-size: 10.8rem;
        font-weight: 1000;
        text-align: center;
        background: linear-gradient(90deg, #11998e, #38ef7d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.1;
    }
    .subtitle {
        font-size: 1.7rem;
        text-align: center;
        color: #444;
        font-weight: 500;
        margin: 20px 0 50px 0;
    }
    .card-container {
        display: flex;
        justify-content: center;
        gap: 25px;
        flex-wrap: wrap;
    }
    .feature-card {
        background: white;
        padding: 30px 20px;
        border-radius: 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        text-align: center;
        width: 280px;
        height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        transition: all 0.3s;
        border: 1px solid #eee;
    }
    .feature-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 20px 40px rgba(0,0,0,0.15);
    }
    .card-icon {
        font-size: 3.5rem;
        margin-bottom: 15px;
    }
    .section-title {
        font-size: 2.6rem;
        text-align: center;
        color: #1a1a1a;
        font-weight: 700;
        margin: 60px 0 40px 0;
    }
    .highlight-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 35px 20px;
        border-radius: 20px;
        text-align: center;
        height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 12px 35px rgba(102, 126, 234, 0.3);
    }
    .cta-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 50px;
        border-radius: 25px;
        text-align: center;
        color: white;
        margin: 60px 0;
    }
    .footer {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-top: 50px;
        font-weight: 500;
    }
    </style>
    """, unsafe_allow_html=True)

    # ====================== HERO ======================
    st.markdown('<h1 class="main-title">Smart Traffic Enforcement System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Real-Time AI Detection • Helmet • Triple Riding • License Plate Recognition</p>', unsafe_allow_html=True)

    # ====================== CORE FEATURES (Same Size Cards) ======================
    # ====================== CORE CAPABILITIES – COLORFUL & SAME SIZE ======================
    st.markdown('<h2 class="section-title">Core Detection Capabilities</h2>', unsafe_allow_html=True)

    # 4 colorful cards – exactly same size, small heading, beautiful colors
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #ff6b6b, #ee5a52); 
                    padding: 28px; border-radius: 20px; text-align: center; 
                    height: 220px; display: flex; flex-direction: column; justify-content: center;
                    box-shadow: 0 10px 30px rgba(255,107,107,0.3); color: white;">
            <h4 style="margin: 0 0 12px 0; font-size: 1.3rem;">No Helmet Detection</h4>
            <p style="margin: 0; font-size: 1.05rem; opacity: 0.95;">
                Instantly flags riders without helmet with red alert
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f093fb, #f5576c); 
                    padding: 28px; border-radius: 20px; text-align: center; 
                    height: 220px; display: flex; flex-direction: column; justify-content: center;
                    box-shadow: 0 10px 30px rgba(240,147,251,0.3); color: white;">
            <h4 style="margin: 0 0 12px 0; font-size: 1.3rem;">Triple Riding Alert</h4>
            <p style="margin: 0; font-size: 1.05rem; opacity: 0.95;">
                Detects 3+ persons on two-wheeler in real-time
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #4facfe, #00f2fe); 
                    padding: 28px; border-radius: 20px; text-align: center; 
                    height: 220px; display: flex; flex-direction: column; justify-content: center;
                    box-shadow: 0 10px 30px rgba(79,172,254,0.3); color: white;">
            <h4 style="margin: 0 0 12px 0; font-size: 1.3rem;">Smart ANPR</h4>
            <p style="margin: 0; font-size: 1.05rem; opacity: 0.95;">
                Accurate license plate reading with OCR stabilization
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #43e97b, #38f9d7); 
                    padding: 28px; border-radius: 20px; text-align: center; 
                    height: 220px; display: flex; flex-direction: column; justify-content: center;
                    box-shadow: 0 10px 30px rgba(67,233,123,0.3); color: white;">
            <h4 style="margin: 0 0 12px 0; font-size: 1.3rem;">Multi-Source Input</h4>
            <p style="margin: 0; font-size: 1.05rem; opacity: 0.95;">
                Supports Webcam • RTSP • Video Files • Mobile
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # ====================== ADVANTAGES (Same Height) ======================
    st.markdown('<h2 class="section-title">Why Choose This System</h2>', unsafe_allow_html=True)

    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)

    with a1:
        st.markdown("""
        <div class="highlight-card">
            <h3>Global Dataset Training</h3>
            <p>Trained on diverse real-world traffic scenarios</p>
        </div>
        """, unsafe_allow_html=True)
    with a2:
        st.markdown("""
        <div class="highlight-card" style="background: linear-gradient(135deg, #ff6b6b, #ee5a52);">
            <h3>Evidence-Ready Output</h3>
            <p>Auto-saves violation photo with timestamp & plate</p>
        </div>
        """, unsafe_allow_html=True)
    with a3:
        st.markdown("""
        <div class="highlight-card" style="background: linear-gradient(135deg, #4ecdc4, #44a08d);">
            <h3>Fully Automatic</h3>
            <p>24×7 monitoring with zero human intervention</p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ====================== CALL TO ACTION ======================
    st.markdown("""
    <div class="cta-box">
        <p style="font-size: 1.5rem; margin: 20px 0;">Start real-time traffic monitoring in seconds</p>
        <h2>Go to <b>Live Detection</b> in the sidebar</h2>
    </div>
    """, unsafe_allow_html=True)

    # ====================== FOOTER ======================
    st.markdown("""
    <div class="footer">
        Global Traffic AI Solution • Real-Time • Offline Capable • Open Architecture<br>
        <span style="color:#11998e;">Built for Modern Traffic Enforcement Worldwide</span>
    </div>
    """, unsafe_allow_html=True)
# ====================== LIVE DETECTION ======================
elif selected == "Live Detection":
    st.header("Live Traffic Monitoring")

    col1, col2 = st.columns(2)
    with col1:
        detection_mode = st.selectbox(
            "Choose Detection Mode",
            ["License Plate Recognition", "Helmet + Tripling Violation (+LPR)"],
        )
    with col2:
        source = st.selectbox(
            "Camera Source",
            ["Webcam", "Upload Video", "Mobile Phone (RTSP)", "CCTV / RTSP"],
        )

    run = st.checkbox("Start Detection", value=False)

    FRAME_WINDOW = st.image([])
    status = st.empty()

    if run:

        # -------------------------
        # CHOOSE CAMERA SOURCE
        # -------------------------
        cap = None  # <--- IMPORTANT: initialize

        if source == "Upload Video":
            uploaded_file = st.file_uploader(
                "Upload Video File", type=["mp4", "avi", "mov"]
            )
            if not uploaded_file:
                st.warning("Please upload a video.")
                st.stop()

            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            cap = cv2.VideoCapture(tfile.name)

        elif source == "Webcam":
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        elif source == "Mobile Phone (RTSP)":
            st.info("Use apps like IP Webcam or DroidCam → Enter RTSP URL")
            rtsp_url = st.text_input("Mobile Camera RTSP", "")
            if rtsp_url:
                cap = cv2.VideoCapture(rtsp_url)

        elif source == "CCTV / RTSP":
            rtsp_url = st.text_input("CCTV RTSP URL", "")
            if rtsp_url:
                cap = cv2.VideoCapture(rtsp_url)

        # -------------------------
        # FIXED ERROR: cap may be None
        # -------------------------
        if cap is None:
            st.error("Please provide a valid video source.")
            st.stop()

        if not cap.isOpened():
            st.error("Cannot open video stream.")
            st.stop()
        tracked_offenders = set()  # Reset for each session
        # -------------------------
        # LIVE PROCESSING LOOP
        # -------------------------
        while run:
            ret, frame = cap.read()
            if not ret:
                status.error("Stream ended.")
                break

            if detection_mode == "License Plate Recognition":
                frame = process_license_plate(frame)
                title = "License Plate Detection"
            else:
                frame = process_helmet_tripling(frame)
                title = "Helmet + Tripling + License Plate"

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame, caption=title, use_container_width=True)

        cap.release()


# ====================== DATASET & GUIDE ======================
elif selected == "Violations Log":
    st.header("Captured Traffic Violations")

    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM violations ORDER BY timestamp DESC", conn)
    conn.close()

    if df.empty:
        st.info("No violations recorded yet.")
    else:
        st.write(f"**Total Violations Captured: {len(df)}**")

        for _, row in df.iterrows():
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(row['image_path'], width=300)
            with col2:
                st.markdown(f"""
                **Time:** {row['timestamp']}  
                **Violation:** {row['violation_type']}  
                **License Plate:** `{row['license_plate']}`  
                **Image:** `{os.path.basename(row['image_path'])}`
                """)
            st.markdown("---")


elif selected == "Guide":
    st.markdown("<h1 style='text-align:center; color:#1e3c72;'>How to Use – Step by Step</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align:center; color:#555;'>Anyone can operate this system in 30 seconds – No training needed</h4>", unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)

    # === STEP 1 ===
    st.markdown("""
    <div style="background:linear-gradient(135deg,#ff9a9e,#fad0c4); padding:30px; border-radius:25px; text-align:center; color:white; box-shadow:0 10px 30px rgba(255,154,158,0.4);">
        <h1 style="margin:0; font-size:4rem; color:white; text-shadow: 3px 3px 10px rgba(0,0,0,0.3);">1</h1>
        <h3 style="margin:10px 0;">Go to Live Detection</h3>
        <p style="font-size:1.2rem; margin:0;">Click the <b>“Live Detection”</b> tab in the left sidebar</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)

    # === STEP 2 ===
    st.markdown("""
    <div style="background:linear-gradient(135deg,#a18cd1,#fbc2eb); padding:30px; border-radius:25px; text-align:center; color:white; box-shadow:0 10px 30px rgba(161,140,209,0.4);">
        <h1 style="margin:0; font-size:4rem; color:white; text-shadow: 3px 3px 10px rgba(0,0,0,0.3);">2</h1>
        <h3 style="margin:10px 0;">Choose Detection Mode</h3>
        <p style="font-size:1.2rem; margin:0;">
        <b>Recommended:</b> Helmet + Tripling Violation (+LPR)<br>
        <b>Or:</b> License Plate Recognition only
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)

    # === STEP 3 ===
    st.markdown("""
    <div style="background:linear-gradient(135deg,#84fab0,#8fd3f4); padding:30px; border-radius:25px; text-align:center; color:white; box-shadow:0 10px 30px rgba(132,250,176,0.4);">
        <h1 style="margin:0; font-size:4rem; color:white; text-shadow: 3px 3px 10px rgba(0,0,0,0.3);">3</h1>
        <h3 style="margin:10px 0;">Connect Camera</h3>
        <p style="font-size:1.15rem; margin:0; line-height:1.8;">
        • Laptop webcam → Select <b>Webcam</b><br>
        • Mobile phone → Use <b>IP Webcam</b> app → paste RTSP URL<br>
        • CCTV → Paste RTSP link<br>
        • Test video → Upload any .mp4 file
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)

    # === STEP 4 ===
    st.markdown("""
    <div style="background:linear-gradient(135deg,#43e97b,#38f9d7); padding:30px; border-radius:25px; text-align:center; color:white; box-shadow:0 10px 30px rgba(67,233,123,0.4);">
        <h1 style="margin:0; font-size:4rem; color:white; text-shadow: 3px 3px 10px rgba(0,0,0,0.3);">4</h1>
        <h3 style="margin:10px 0;">Click START</h3>
        <p style="font-size:1.2rem; margin:0;">
        Check the box <b>“Start Detection”</b><br>
        → System runs fully automatic<br>
        → All violations saved in <b>“Violations Log”</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    # === FINAL POWERFUL BOX ===
    st.markdown("""
    <div style="background:linear-gradient(135deg,#667eea,#764ba2); padding:40px; border-radius:30px; text-align:center; color:white; box-shadow:0 15px 40px rgba(102,126,234,0.5);">
        <h2 style="margin:10px 0;">You Are Now Ready!</h2>
        <h3>No operator needed • Runs 24×7 • Works offline</h3>
        <p style="font-size:1.3rem; margin:20px 0;">Just connect camera → Click Start → Done</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # === TECH INFO BOX (Which Model is Used?) ===
    st.markdown("""
    <div style="background:#1e1e2e; padding:30px; border-radius:20px; color:#a0d2eb; border:2px solid #764ba2;">
        <h3 style="color:#764ba2; text-align:center;">Technology Behind This System</h3>
        <p style="font-size:1.1rem; line-height:1.9;">
        • <b>Main Detection Model:</b> YOLOv8 Custom Trained (5 classes)<br>
        • <b>Classes Detected:</b> With Helmet • Without Helmet • Offender (Tripling) • non-offender • licence<br>
        • <b>Plate Detection:</b> YOLOv8 License Plate Detector<br>
        • <b>OCR Engine:</b> EasyOCR + Smart Temporal Locking (15-frame voting)<br>
        • <b>Speed:</b> 25–40 FPS on RTX 3050 • CPU fallback available<br>
        • <b>Deployment:</b> Fully offline • No internet required after setup
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.caption("Made with ❤️ for real-world traffic enforcement • Works anywhere in the world")
