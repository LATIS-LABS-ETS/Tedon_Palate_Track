# Palate and Tendon Tracking System

This repository contains a specialized computer vision toolkit for tracking tendons and palates in ultrasound videos. The system employs a hybrid tracking approach that fuses **YOLOv8** object detection with a biomechanically constrained **Particle Filter** (PF) to ensure robust and smooth tracking, even in challenging imaging conditions.

## Project Structure

*   **`YOLO_PF_ARC.py`**: The core tracking engine. It implements the `TendonParticleFilter` class and the `ParticleFilterVideoProcessor`. It processes videos to track the tendon, utilizing a Constant Velocity motion model with biomechanical damping and path curvature constraints.
*   **`tendon_palate_auto_validation.py`**: A validation and analysis tool. It compares the automated tracking results against ground truth (GT) data, calculates error metrics (like Mean Symmetric Distance), and generates visualization videos. It also supports manual tendon position adjustment.
*   **`best.pt`**: (Required) The pre-trained YOLOv8 model weights file used for tendon detection.

## Key Features

1.  **Hybrid Tracking**: Combines the discrete detections from YOLO with the temporal consistency of a Particle Filter.
2.  **Biomechanical Constraints**:
    *   **Damping**: Simulates tissue resistance to smooth velocity changes.
    *   **Curvature Bias**: Applies a "circular arc" force to model the natural curved path of the tendon.
    *   **Anatomical Bounds**: Constrains predictions to plausible anatomical regions.
3.  **Adaptive Fusion**: Dynamically adjusts the trust (weights) between YOLO and the Particle Filter based on detection quality and temporal consistency.
4.  **Validation Tooling**: Includes tools for loading ground truth data (CSV), calculating MSD metrics, and visualizing the "moved palate" based on tendon motion.

## Installation

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install opencv-python numpy pandas ultralytics scipy torch
```

*Note: You may need to install the CPU or CUDA version of PyTorch depending on your hardware.*

## Usage

### 1. Running the Tracker (`YOLO_PF_ARC.py`)

To process a directory of videos or a single video file:

```bash
python YOLO_PF_ARC.py --video_dir "path/to/videos" --output_dir "path/to/output"
```

**Common Arguments:**
*   `--yolo_model`: Path to the YOLO model file (default: `best.pt`).
*   `--video_dir`: Directory containing `.mp4` or `.mov` files to process.
*   `--single_video`: (Optional) Path to a specific video file to process.
*   `--n_particles`: Number of particles for the filter (default: 200).
*   `--confidence`: Initial YOLO confidence threshold (default: 0.2).

### 2. Validating Results (`tendon_palate_auto_validation.py`)

To validate tracking against ground truth data or to visualize the palate movement:

```bash
python tendon_palate_auto_validation.py --video "path/to/video.mp4" --gt_csv "path/to/annotations.csv"
```

**Key Arguments:**
*   `--video`: Path to the video file.
*   `--gt_csv`: Path to the ground truth CSV file (optional, runs in test mode if omitted).
*   `--output`: Path to save the validation video (e.g., `output.mp4`).
*   `--rotation_sensitivity`: Sensitivity factor for palate rotation (default: determines how much the palate rotates based on tendon translation).
*   `--no_display`: Run without opening a visualization window.

## How It Works

The system uses a **Particle Filter** to estimate the state (position and velocity) of the tendon.
1.  **Prediction**: Particles propagate based on a motion model that includes damping and a tendency to move in arcs.
2.  **Correction**: When YOLO detects a tendon, particles are re-weighted based on their distance to the detection.
3.  **Fusion**: The final position is a weighted average of the Particle Filter estimate and the YOLO detection. The weights adapt in real-time; for example, if YOLO detections become erratic (large jumps), the system leans more on the Particle Filter for smoothness.
