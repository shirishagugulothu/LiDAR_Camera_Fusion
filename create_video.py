import cv2
import os
from ultralytics import YOLO
from fusion_logic import process_frame
from tqdm import tqdm

print("="*60)
print("LiDAR-Camera Fusion Video Generator")
print("="*60)

# Config
IMAGE_DIR = "kitti_dataset/image_2"
LIDAR_DIR = "kitti_dataset/velodyne_points"
CALIB_DIR = "kitti_dataset/calib"
OUTPUT_VIDEO = "fusion_output.mp4"
CONFIDENCE = 0.5
FPS = 10

# Load model
print("\n[1/3] Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Get frames
image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')])
print(f"[2/3] Found {len(image_files)} frames")

# Process frames
print("[3/3] Processing frames...\n")
frames = []

for img_file in tqdm(image_files, desc="Processing"):
    frame_num = img_file.split('.')[0]
    image_path = os.path.join(IMAGE_DIR, img_file)
    lidar_path = os.path.join(LIDAR_DIR, f"{frame_num}.bin")
    
    if not os.path.exists(lidar_path):
        continue
    
    try:
        _, img_fusion, _ = process_frame(image_path, lidar_path, CALIB_DIR, model, CONFIDENCE)
        img_bgr = cv2.cvtColor(img_fusion, cv2.COLOR_RGB2BGR)
        frames.append(img_bgr)
    except Exception as e:
        print(f"Error on frame {frame_num}: {e}")

# Create video
if len(frames) == 0:
    print("\n❌ No frames processed!")
    exit(1)

print("\nCreating video...")
h, w = frames[0].shape[:2]
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, FPS, (w, h))

for frame in frames:
    writer.write(frame)

writer.release()

print("\n" + "="*60)
print("✅ VIDEO SAVED SUCCESSFULLY!")
print("="*60)
print(f"📁 Location: {os.path.abspath(OUTPUT_VIDEO)}")
print(f"📊 Frames: {len(frames)}")
print(f"📐 Resolution: {w}x{h}")
print(f"🎬 FPS: {FPS}")
print("\n💡 The video includes:")
print("   • Jet colormap LiDAR points (light overlay)")
print("   • 3D bounding boxes (cyan)")
print("   • Distance measurements")
print("   • Object classifications")
print("="*60)