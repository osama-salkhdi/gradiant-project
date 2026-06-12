import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Drone Dashboard", layout="wide")

st.title("🚁 Drone Zone Counter Dashboard")

# 🔥 المسار الصحيح الحقيقي
BASE_DIR = Path(__file__).resolve().parent
video_path = BASE_DIR.parent / "output" / "drone_zones_counting.mp4"

st.write("📍 Path:", video_path)

if video_path.exists():
    st.success("✅ الفيديو موجود")
    st.video(str(video_path))
else:
    st.error("❌ الفيديو غير موجود")
    st.info("شغّل: python drone_zone_counter.py أولاً")
