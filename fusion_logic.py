import numpy as np
import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt

def load_calibration(calib_dir):
    """Load KITTI calibration files"""
    with open(f"{calib_dir}/calib_velo_to_cam.txt", 'r') as f:
        lines = f.readlines()
        for line in lines:
            if line.startswith('R:'):
                R = np.array([float(x) for x in line.split()[1:]]).reshape(3, 3)
            if line.startswith('T:'):
                T = np.array([float(x) for x in line.split()[1:]]).reshape(3, 1)
    
    velo_to_cam = np.vstack([np.hstack([R, T]), [0, 0, 0, 1]])
    
    with open(f"{calib_dir}/calib_cam_to_cam.txt", 'r') as f:
        lines = f.readlines()
        for line in lines:
            if line.startswith('P_rect_02:'):
                P2 = np.array([float(x) for x in line.split()[1:]]).reshape(3, 4)
    
    return velo_to_cam, P2

def load_lidar(bin_path):
    """Load LiDAR point cloud"""
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return points[:, :3]

def project_lidar_to_camera(points, velo_to_cam, P2):
    """Project 3D LiDAR to 2D camera"""
    points_hom = np.hstack([points, np.ones((points.shape[0], 1))])
    points_cam = (velo_to_cam @ points_hom.T).T
    mask = points_cam[:, 2] > 0
    points_cam = points_cam[mask]
    points_2d = (P2 @ points_cam.T).T
    points_2d = points_2d[:, :2] / points_2d[:, 2:3]
    depths = points_cam[:, 2]
    return points_2d, depths, mask

def get_3d_corners(x1, y1, x2, y2, depth):
    """Get 3D box corners for visualization"""
    w = x2 - x1
    h = y2 - y1
    
    # Simple 3D box projection
    corners = np.array([
        [x1, y2], [x2, y2], [x2, y1], [x1, y1],  # Front face
        [x1-w*0.15, y2-h*0.35], [x2+w*0.15, y2-h*0.35], 
        [x2+w*0.15, y1-h*0.25], [x1-w*0.15, y1-h*0.25]  # Back face
    ])
    return corners

def draw_3d_box(img, corners):
    """Draw 3D bounding box"""
    edges = [
        [0,1],[1,2],[2,3],[3,0],  # Front
        [4,5],[5,6],[6,7],[7,4],  # Back
        [0,4],[1,5],[2,6],[3,7]   # Connections
    ]
    
    for edge in edges:
        pt1 = tuple(corners[edge[0]].astype(int))
        pt2 = tuple(corners[edge[1]].astype(int))
        cv2.line(img, pt1, pt2, (0, 255, 255), 2)

def get_min_distance_in_box(points_2d, depths, x1, y1, x2, y2, img_shape):
    """Get minimum distance for points inside box"""
    h, w = img_shape[:2]
    valid = (points_2d[:, 0] >= 0) & (points_2d[:, 0] < w) & \
            (points_2d[:, 1] >= 0) & (points_2d[:, 1] < h)
    
    in_box = valid & (points_2d[:, 0] >= x1) & (points_2d[:, 0] <= x2) & \
             (points_2d[:, 1] >= y1) & (points_2d[:, 1] <= y2)
    
    box_depths = depths[in_box]
    if len(box_depths) > 0:
        return box_depths.min(), len(box_depths)
    return None, 0

def process_frame(image_path, lidar_path, calib_dir, model, conf_threshold=0.5):
    """Main processing function"""
    # Load data
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    lidar_points = load_lidar(lidar_path)
    velo_to_cam, P2 = load_calibration(calib_dir)
    
    # Project LiDAR
    points_2d, depths, mask = project_lidar_to_camera(lidar_points, velo_to_cam, P2)
    
    # Run YOLO
    results = model(image_rgb, conf=conf_threshold, verbose=False)[0]
    
    # Create fusion image with LIGHT jet colormap
    img_fusion = image_rgb.copy()
    h, w = img_fusion.shape[:2]
    
    # Filter valid points
    valid = (points_2d[:, 0] >= 0) & (points_2d[:, 0] < w) & \
            (points_2d[:, 1] >= 0) & (points_2d[:, 1] < h)
    points_valid = points_2d[valid]
    depths_valid = depths[valid]
    
    # Normalize depths for jet colormap
    depth_min, depth_max = depths_valid.min(), depths_valid.max()
    norm_depths = (depths_valid - depth_min) / (depth_max - depth_min + 1e-6)
    
    # Create overlay for semi-transparent points
    overlay = img_fusion.copy()
    
    # Draw LiDAR points with jet colormap (skip some for clarity)
    for pt, d in zip(points_valid[::3], norm_depths[::3]):
        x, y = int(pt[0]), int(pt[1])
        color = plt.cm.jet(d)[:3]
        color = tuple([int(c * 255) for c in color[::-1]])
        cv2.circle(overlay, (x, y), 1, color, -1)
    
    # Blend: 20% LiDAR + 80% image (LIGHT overlay)
    cv2.addWeighted(overlay, 0.6, img_fusion, 0.4, 0, img_fusion)
    
    # Draw detections
    table_data = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = results.names[cls]
        
        # Get distance
        min_dist, num_points = get_min_distance_in_box(points_2d, depths, x1, y1, x2, y2, img_fusion.shape)
        
        # Draw 3D box
        if min_dist:
            corners = get_3d_corners(x1, y1, x2, y2, min_dist)
            draw_3d_box(img_fusion, corners)
        
        # Draw 2D box
        cv2.rectangle(img_fusion, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Label
        if min_dist:
            text = f"{label} {min_dist:.1f}m"
            table_data.append({
                'Label': label,
                'Confidence': f"{conf:.2f}",
                'Distance': f"{min_dist:.1f}m",
                'Points': num_points
            })
        else:
            text = f"{label}"
            table_data.append({
                'Label': label,
                'Confidence': f"{conf:.2f}",
                'Distance': 'N/A',
                'Points': 0
            })
        
        # Text background
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_fusion, (x1, y1-th-10), (x1+tw+10, y1), (0,0,0), -1)
        cv2.putText(img_fusion, text, (x1+5, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    
    return image_rgb, img_fusion, table_data