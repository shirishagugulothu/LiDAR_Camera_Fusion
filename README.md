# LiDAR-Camera Fusion Project

## Overview

This project implements sensor fusion between LiDAR and camera data using the KITTI dataset. It combines 2D object detection with 3D LiDAR point clouds to measure distances and visualize objects in 3D space.

## Project Description

The system uses YOLOv8 for object detection on camera images and projects LiDAR point clouds onto the image plane. This fusion provides accurate distance measurements and creates 3D bounding boxes around detected objects. The visualization uses a jet colormap to show depth information.

## Features

- Real-time object detection using YOLOv8
- LiDAR point cloud projection onto camera images
- Distance measurement for detected objects
- 3D bounding box visualization
- Jet colormap depth visualization
- Interactive web interface using Streamlit
- Video generation from multiple frames

## Project Structure

```
LIDAR-FUSION/
│
├── kitti_dataset/
│   ├── calib/
│   │   ├── calib_cam_to_cam.txt
│   │   ├── calib_velo_to_cam.txt
│   │   └── calib_imu_to_velo.txt
│   ├── image_2/              
│   └── velodyne_points/      
│
├── fusion_logic.py            
├── app.py                     
├── create_video.py            
├── requirements.txt           
├── yolov8n.pt                 
└── README.md                  
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Steps

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download KITTI dataset:
   - Visit http://www.cvlibs.net/datasets/kitti/
   - Download the raw data (images and velodyne points)
   - Place images in `kitti_dataset/image_2/`
   - Place LiDAR files in `kitti_dataset/velodyne_points/`
   - Place calibration files in `kitti_dataset/calib/`

4. The YOLOv8 model weights will download automatically on first run

## Usage

### Running the Interactive Dashboard

To launch the Streamlit web interface:

```bash
streamlit run app.py
```

Steps to use:
1. Adjust the confidence threshold slider (0.0 to 1.0)
2. Select a frame number using the slider
3. Click "Run Fusion" button
4. View the results in two columns: Original image and Fusion result
5. Check the detection table below for object classifications and distances

### Generating Videos

To create a video file with fusion visualization:

```bash
python create_video.py
```

The script will:
- Process all available frames in the dataset
- Apply fusion visualization to each frame
- Save the output as `fusion_output.mp4` in the project directory
- Display the full file path when complete

## Technical Details

### Algorithm Pipeline

1. **Calibration Loading**: Reads KITTI calibration matrices to establish the transformation between LiDAR and camera coordinate systems

2. **Data Loading**: Loads camera images (PNG format) and LiDAR point clouds (BIN format)

3. **Coordinate Transformation**: Projects 3D LiDAR points to 2D camera image plane using calibration matrices

4. **Object Detection**: Runs YOLOv8 model on camera images to detect objects

5. **Distance Calculation**: For each detected object, finds LiDAR points within the bounding box and calculates minimum distance

6. **Visualization**: 
   - Draws 2D bounding boxes (green)
   - Draws 3D bounding boxes (cyan)
   - Overlays LiDAR points with jet colormap (20% opacity)
   - Adds distance labels and classifications

### Key Functions

**fusion_logic.py**:
- `load_calibration()`: Loads transformation matrices from KITTI calibration files
- `load_lidar()`: Reads binary LiDAR point cloud files
- `project_lidar_to_camera()`: Transforms 3D points to 2D image coordinates
- `get_3d_corners()`: Calculates 3D bounding box corner positions
- `draw_3d_box()`: Renders 3D boxes on image
- `get_min_distance_in_box()`: Finds closest LiDAR point in detection area
- `process_frame()`: Main processing pipeline

**app.py**:
- Streamlit web interface
- User controls and settings
- Image display and results table

**create_video.py**:
- Batch processing of all frames
- Video encoding and file output

## Output Description

### Visualization Elements

The fusion output includes:
- **Green boxes**: 2D object detection boundaries
- **Cyan boxes**: 3D bounding boxes showing depth perspective
- **Colored points**: LiDAR points with jet colormap
  - Red: Close objects (near camera)
  - Yellow/Green: Medium distance
  - Blue: Far objects
- **Text labels**: Object class, distance in meters, confidence score

### Detection Table

The table displays:
- Label: Object classification (Car, Person, Cyclist, etc.)
- Confidence: Detection confidence score (0-1)
- Distance: Minimum distance from camera in meters
- Points: Number of LiDAR points inside bounding box

## Configuration

### Adjustable Parameters

In `create_video.py`:
```python
CONFIDENCE = 0.5    # Detection threshold
FPS = 10            # Video frame rate
```

In `fusion_logic.py`:
```python
# Line 119: LiDAR overlay opacity
cv2.addWeighted(overlay, 0.2, img_fusion, 0.8, 0, img_fusion)
# First value (0.2) = LiDAR opacity, Second value (0.8) = Image opacity
```

## Dependencies

- streamlit: Web interface framework
- opencv-python: Image processing
- numpy: Numerical computations
- pandas: Data tables
- matplotlib: Colormaps
- ultralytics: YOLOv8 implementation
- tqdm: Progress bars

See `requirements.txt` for specific versions.

## Dataset Information

This project uses the KITTI Vision Benchmark Suite:
- **Camera**: RGB images, 1242x375 pixels
- **LiDAR**: Velodyne HDL-64E, 360-degree scans
- **Calibration**: Pre-computed transformation matrices

KITTI Dataset Citation:
```
@inproceedings{Geiger2012CVPR,
  author = {Andreas Geiger and Philip Lenz and Raquel Urtasun},
  title = {Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite},
  booktitle = {Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2012}
}
```

## Troubleshooting

**Problem**: Module not found errors
**Solution**: Ensure all packages are installed: `pip install -r requirements.txt`

**Problem**: Video appears too dark or unclear
**Solution**: Adjust the opacity values in `fusion_logic.py` line 119

**Problem**: No detections appearing
**Solution**: Lower the confidence threshold in the Streamlit interface

**Problem**: LiDAR file not found errors
**Solution**: Verify that .bin files are in `kitti_dataset/velodyne_points/` and match image filenames

**Problem**: Calibration errors
**Solution**: Ensure all three calibration files are present in `kitti_dataset/calib/`

## Limitations

- Requires KITTI dataset format
- 3D boxes are simplified projections (not full 3D reconstruction)
- Processing speed depends on number of LiDAR points
- Video quality depends on input image resolution

## Future Improvements

- Support for other dataset formats
- Real-time processing optimization
- Advanced 3D box fitting algorithms
- Point cloud filtering options
- Custom model training support

## References

1. KITTI Vision Benchmark Suite: http://www.cvlibs.net/datasets/kitti/
2. YOLOv8 Documentation: https://docs.ultralytics.com/
3. Streamlit Documentation: https://docs.streamlit.io/

## Author

Student Project - Computer Vision and Autonomous Driving

## License

This project is for educational purposes.