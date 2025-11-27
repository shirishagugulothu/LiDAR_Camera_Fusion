import streamlit as st
import os
import pandas as pd
from ultralytics import YOLO
from fusion_logic import process_frame

# Page config
st.set_page_config(page_title="LiDAR Fusion", layout="wide")

st.title("🚗 LiDAR-Camera Fusion")

# Load model
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# Paths
IMAGE_DIR = "kitti_dataset/image_2"
LIDAR_DIR = "kitti_dataset/velodyne_points"
CALIB_DIR = "kitti_dataset/calib"

# Get frames
image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')])
frame_numbers = [int(f.split('.')[0]) for f in image_files]

# Sidebar
st.sidebar.header("Settings")
confidence = st.sidebar.slider("Confidence", 0.0, 1.0, 0.5, 0.05)
frame_idx = st.sidebar.slider("Frame", 0, len(frame_numbers)-1, 0)

st.sidebar.markdown("---")

if st.sidebar.button("🚀 Run Fusion", type="primary", use_container_width=True):
    frame_num = frame_numbers[frame_idx]
    
    with st.spinner("Processing..."):
        image_path = os.path.join(IMAGE_DIR, f"{frame_num:010d}.png")
        lidar_path = os.path.join(LIDAR_DIR, f"{frame_num:010d}.bin")
        
        img_orig, img_fusion, table_data = process_frame(
            image_path, lidar_path, CALIB_DIR, model, confidence
        )
        
        st.session_state['img_orig'] = img_orig
        st.session_state['img_fusion'] = img_fusion
        st.session_state['table_data'] = table_data
        st.success("✅ Done!")

# Display results
if 'img_fusion' in st.session_state:
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Original**")
        st.image(st.session_state['img_orig'], use_container_width=True)
    
    with col2:
        st.markdown("**Fusion (Jet Map + 3D Boxes)**")
        st.image(st.session_state['img_fusion'], use_container_width=True)
    
    st.markdown("### Detection Table")
    if st.session_state['table_data']:
        df = pd.DataFrame(st.session_state['table_data'])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No detections")
    
    st.markdown("---")
    st.markdown("""
    **Legend:**
    - 🟢 Green = 2D Box
    - 🔵 Cyan = 3D Box
    - 🌈 Jet Colors = Depth (Red=Close, Blue=Far)
    """)

else:
    st.info("👈 Click **Run Fusion** to start")
    st.markdown("""
    ### Instructions
    1. Adjust confidence threshold
    2. Select frame number
    3. Click Run Fusion
    4. For video: Run `python create_video.py` in terminal
    """)

# Info box
st.sidebar.markdown("---")
st.sidebar.info("💡 **Video Generation**: Run `python create_video.py` in your terminal to create fusion_output.mp4")