import streamlit as st
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
import time

# ================= CONFIG =================
st.set_page_config(page_title="Drone AI Pro Dashboard", layout="wide")

st.title("🚁 Drone Monitoring System (PRO)")
st.markdown("Live Tracking + Zones + Heatmap + Counting")

# ================= MODEL =================
model = YOLO("yolov8n.pt")

# ================= TRACKER (ByteTrack via supervision) =================
tracker = sv.ByteTrack()

# ================= VIDEO =================
video_path = "data/drone_traffic.mp4"

# ================= UI =================
col1, col2 = st.columns([3, 1])

frame_placeholder = col1.empty()

A_box = col2.empty()
B_box = col2.empty()
C_box = col2.empty()
D_box = col2.empty()
total_box = col2.empty()

start = st.button("▶️ START LIVE SYSTEM")

# ================= HEATMAP =================
heatmap = None

if start:
    cap = cv2.VideoCapture(video_path)

    heatmap = np.zeros((720, 1280), dtype=np.float32)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        mid_h, mid_w = h // 2, w // 2

        zones = {
            "A": (0, mid_h, 0, mid_w),
            "B": (0, mid_h, mid_w, w),
            "C": (mid_h, h, 0, mid_w),
            "D": (mid_h, h, mid_w, w),
        }

        counts = {"A": 0, "B": 0, "C": 0, "D": 0}

        results = model(frame, verbose=False, conf=0.4)[0]
        detections = sv.Detections.from_ultralytics(results)

        detections = tracker.update_with_detections(detections)

        annotated = frame.copy()

        # ================= HEATMAP UPDATE =================
        for xy in detections.xyxy:
            x1, y1, x2, y2 = map(int, xy)
            cx, cy = (x1 + x2)//2, (y1 + y2)//2

            if 0 <= cy < h and 0 <= cx < w:
                heatmap[cy, cx] += 1

        # ================= ZONE COUNT =================
        for xy in detections.xyxy:
            x1, y1, x2, y2 = map(int, xy)
            cx, cy = (x1 + x2)//2, (y1 + y2)//2

            for z, (y1z, y2z, x1z, x2z) in zones.items():
                if x1z <= cx < x2z and y1z <= cy < y2z:
                    counts[z] += 1

        # ================= GRID =================
        cv2.line(annotated, (mid_w, 0), (mid_w, h), (255,255,255), 2)
        cv2.line(annotated, (0, mid_h), (w, mid_h), (255,255,255), 2)

        # ================= LABELS =================
        cv2.putText(annotated, f"A:{counts['A']}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.putText(annotated, f"B:{counts['B']}", (mid_w+20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.putText(annotated, f"C:{counts['C']}", (20,mid_h+40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.putText(annotated, f"D:{counts['D']}", (mid_w+20,mid_h+40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        # ================= VIDEO =================
        frame_placeholder.image(annotated, channels="BGR", use_container_width=True)

        # ================= DASHBOARD =================
        A_box.metric("Zone A", counts["A"])
        B_box.metric("Zone B", counts["B"])
        C_box.metric("Zone C", counts["C"])
        D_box.metric("Zone D", counts["D"])

        total_box.metric("TOTAL", sum(counts.values()))

        time.sleep(0.02)

    cap.release()

    # ================= HEATMAP DISPLAY =================
    st.subheader("🔥 Heatmap")
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_norm = heatmap_norm.astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    st.image(heatmap_color, channels="BGR")
