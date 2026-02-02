"""
Particle Filter-Based Tendon Tracking Palate Validation
Features:
1. Extracts GT tendon, predicted tendon, GT palate, and moved palate positions
2. Manual tendon position adjustment
3. Outputs detailed CSV with all position data
"""

import cv2
import numpy as np
import pandas as pd
import argparse
import os
import logging
import time
import math
from pathlib import Path
from collections import deque
from ultralytics import YOLO
from scipy.signal import savgol_filter
import warnings
from YOLO_PF_ARC import TendonParticleFilter 

warnings.filterwarnings("ignore", category=FutureWarning)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s | %(message)s')
log = logging.getLogger(__name__)

# Global variables for mouse interaction
mouse_pos = None
mouse_clicked = False
adjustment_mode = False

def rotate_point(px, py, cx, cy, angle_rad):
    """Rotates a point (px, py) around a center (cx, cy) by an angle in radians."""
    s = math.sin(angle_rad)
    c = math.cos(angle_rad)

    # Translate point back to origin
    px -= cx
    py -= cy

    # Rotate point
    x_new = px * c - py * s
    y_new = px * s + py * c

    # Translate point back
    px = x_new + cx
    py = y_new + cy
    return px, py

def mouse_callback(event, x, y, flags, param):
    """Mouse callback for manual tendon adjustment."""
    global mouse_pos, mouse_clicked, adjustment_mode
    
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_pos = (x, y)
        mouse_clicked = True
        log.info(f"Mouse clicked at: ({x}, {y})")
    elif event == cv2.EVENT_MOUSEMOVE and adjustment_mode:
        mouse_pos = (x, y)

def mean_symmetric_distance(U, V, mm_per_px):
    """
    Calculate Mean Symmetric Distance (MSD) between two point sets.
    """
    if not U or not V or len(U) == 0 or len(V) == 0:
        return float('nan')
    
    u_points = np.array(U, dtype=np.float64)
    v_points = np.array(V, dtype=np.float64)
    
    distances_u_to_v = np.sqrt(np.sum((u_points[:, None, :] - v_points[None, :, :])**2, axis=2))
    distances_v_to_u = np.sqrt(np.sum((v_points[:, None, :] - u_points[None, :, :])**2, axis=2))
    
    sum_u_to_v = np.sum(np.min(distances_u_to_v, axis=1))
    sum_v_to_u = np.sum(np.min(distances_v_to_u, axis=1))
    
    msd_pixels = (sum_u_to_v + sum_v_to_u) / (len(U) + len(V))
    
    return float(msd_pixels * mm_per_px)

def to_python_type(value):
    """Convert numpy types to Python native types."""
    if value is None:
        return None
    elif isinstance(value, (np.integer, np.floating)):
        return float(value) if isinstance(value, np.floating) else int(value)
    elif isinstance(value, np.ndarray):
        return value.item() if value.size == 1 else value.tolist()
    elif math.isnan(float(value)) if isinstance(value, (int, float)) else False:
        return float('nan')
    else:
        return value

def format_point_list(points):
    """Format a list of points as a list string for CSV output."""
    if not points or len(points) == 0:
        return ""
    return str([(round(float(x), 2), round(float(y), 2)) for x, y in points])

def parse_palate_trace(trace_str):
    """Parse palate trace string to extract coordinate points."""
    if pd.isna(trace_str) or not trace_str: return []
    if str(trace_str).strip() == '[]': return []
    
    try:
        trace_clean = str(trace_str).strip()
        
        if trace_clean.startswith('""') and trace_clean.endswith('""'):
            trace_clean = trace_clean[2:-2]
        elif trace_clean.startswith('"') and trace_clean.endswith('"'):
            trace_clean = trace_clean[1:-1]
        
        if trace_clean.startswith('[') and trace_clean.endswith(']'):
            coords_str = trace_clean[1:-1]
            
            if '), (' in coords_str:
                coord_pairs = coords_str.split('), (')
                points = []
                
                for i, pair in enumerate(coord_pairs):
                    pair = pair.strip()
                    if i == 0 and pair.startswith('('):
                        pair = pair[1:]
                    if i == len(coord_pairs) - 1 and pair.endswith(')'):
                        pair = pair[:-1]
                    
                    pair = pair.replace("'", "").replace('"', '')
                    if ', ' in pair:
                        x_str, y_str = pair.split(', ')
                        try:
                            x, y = float(x_str.strip()), float(y_str.strip())
                            points.append((x, y))
                        except ValueError:
                            continue
                
                return points
        
        points_str = trace_clean.replace('[', '').replace(']', '').replace('(', '').replace(')', '')
        parts = [p.strip() for p in points_str.replace(',', ' ').split()]
        return [(float(parts[i]), float(parts[i+1])) for i in range(0, len(parts), 2)]
        
    except Exception as e:
        log.warning(f"Could not parse palate trace '{trace_str}': {e}")
        return []

def parse_malformed_csv(csv_path):
    """Parse the malformed CSV file with embedded quotes."""
    rows = []
    header = None
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
                
            if line_num == 0:
                header = line.split(',')
                continue
            
            if line.startswith('"') and '""[(' in line:
                parts = []
                line = line[1:]
                
                if '""[(' in line and ')]""' in line:
                    trace_start = line.find('""[(')
                    trace_end = line.find(')]""') + 4
                    
                    before_trace = line[:trace_start-1]
                    parts_before = before_trace.split(',')
                    
                    palate_trace = line[trace_start:trace_end]
                    
                    after_trace = line[trace_end+1:]
                    if after_trace.endswith('"'):
                        after_trace = after_trace[:-1]
                    parts_after = after_trace.split(',')
                    
                    parts = parts_before + [palate_trace] + parts_after
                else:
                    parts = line.split(',')
                    if parts[-1].endswith('"'):
                        parts[-1] = parts[-1][:-1]
            else:
                parts = line.split(',')
            
            if len(parts) == len(header):
                rows.append(parts)
            elif len(parts) > len(header):
                if len(parts) > 10:
                    merged_parts = parts[:6] + [','.join(parts[6:-3])] + parts[-3:]
                    if len(merged_parts) == len(header):
                        rows.append(merged_parts)
    
    df = pd.DataFrame(rows, columns=header)
    
    numeric_columns = ['frame', 'tendon_x', 'tendon_y', 'tendon_w', 'tendon_h', 'palate_visible']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df

def load_ground_truth(csv_path, video_path_filter):
    """Load ground truth PALATE, TENDON, and VISIBILITY data from master annotations CSV."""
    if not os.path.isfile(csv_path): 
        log.error(f"CSV file not found: {csv_path}")
        return {}, {}, {}
    
    try:
        log.info("Using custom parser for potentially malformed CSV...")
        df = parse_malformed_csv(csv_path)
        log.info(f"CSV loaded with custom parser: {len(df)} total rows")
        
        if 'video_path' in df.columns:
            unique_videos = df['video_path'].unique()
            log.info(f"Found {len(unique_videos)} unique video paths in CSV")
        else:
            log.error("Column 'video_path' not found in CSV")
            return {}, {}, {}
        
        df_filtered = df[df['video_path'] == video_path_filter]
        
        if df_filtered.empty:
            log.error(f"No data found for video_path '{video_path_filter}' in CSV.")
            log.info("Available video paths in CSV:")
            for i, vid_path in enumerate(unique_videos[:5]):
                log.info(f"  {i+1}. '{vid_path}'")
            if len(unique_videos) > 5:
                log.info(f"  ... and {len(unique_videos) - 5} more")
            
            partial_matches = [vid for vid in unique_videos if video_path_filter in vid or vid in video_path_filter]
            if partial_matches:
                log.info("Possible partial matches found:")
                for match in partial_matches:
                    log.info(f"  - '{match}'")
            
            return {}, {}, {}
        
        log.info(f"Found {len(df_filtered)} rows for video '{video_path_filter}'")
        
    except Exception as e:
        log.error(f"Error loading CSV file: {e}")
        return {}, {}, {}
    
    gt_palate, gt_tendon, palate_visibility = {}, {}, {}
    
    for _, row in df_filtered.iterrows():
        frame_idx = int(row['frame'])
        
        if 'palate_trace' in row and not pd.isna(row['palate_trace']):
            palate_points = parse_palate_trace(row['palate_trace'])
            if palate_points:
                gt_palate[frame_idx] = palate_points
        
        if ('tendon_x' in row and 'tendon_y' in row and 
            not pd.isna(row['tendon_x']) and not pd.isna(row['tendon_y'])):
            gt_tendon[frame_idx] = (float(row['tendon_x']), float(row['tendon_y']))
            
        palate_visibility[frame_idx] = bool(row.get('palate_visible', False))

    log.info(f"Loaded {len(gt_palate)} frames with palate data")
    log.info(f"Loaded {len(gt_tendon)} frames with tendon data")
    
    return gt_palate, gt_tendon, palate_visibility


# --- Enhanced Validation Class ---
class EnhancedPalateValidator:
    """Enhanced palate validator with position extraction and manual adjustment."""
    
    def __init__(self, args):
        self.args = args
        self.yolo_model = YOLO(args.yolo_model)
        self.particle_filter = TendonParticleFilter(n_particles=args.n_particles, pixel_size_mm=args.pixel_size_mm)
        
        self.confidence_threshold = args.confidence
        self.adaptive_yolo_threshold = args.confidence
        self.fusion_weights = {'yolo': 0.7, 'particle': 0.3}
        
        self.quality_history = deque(maxlen=30)
        self.yolo_history = deque(maxlen=10)
        self.fusion_history = deque(maxlen=10)
        
        self.palate = None
        self.palate_done = False
        self.ref_frame_idx = None
        self.relative_palate_shape = None
        self.manual_tendon_pos = None
        
        self.rotation_sensitivity = args.rotation_sensitivity
        self.follow = 1.0
        self.prev_tendon_pos = None
        self.moved_palate = []
        
        log.info("YOLO model loaded successfully")
        log.info(f"Particle Filter initialized with {args.n_particles} particles")

    def _run_yolo_detection(self, frame):
        try:
            results = self.yolo_model(frame, conf=self.confidence_threshold, verbose=False)
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                confidences = boxes.conf.cpu().numpy()
                best_idx = np.argmax(confidences)
                
                box = boxes.xywhn[best_idx].cpu().numpy()
                confidence = float(confidences[best_idx])
                
                return {
                    'bbox': box.tolist(),
                    'confidence': confidence,
                    'detected': True
                }
            else:
                return {'detected': False, 'bbox': None, 'confidence': 0.0}
                
        except Exception as e:
            log.error(f"YOLO detection error: {e}")
            return {'detected': False, 'bbox': None, 'confidence': 0.0}

    def _calculate_fusion_weights(self, yolo_result):
        if yolo_result and yolo_result['detected']:
            w_yolo = 0.8
            
            if hasattr(self, 'frame_results') and self.frame_results:
                prev_bbox = self.frame_results[-1].get('fused_bbox')
                if prev_bbox:
                    curr_center = np.array(yolo_result['bbox'][:2])
                    prev_center = np.array(prev_bbox[:2])
                    dist = np.linalg.norm(curr_center - prev_center)
                    
                    if dist > 0.1:
                        w_yolo = 0.6
        else:
            w_yolo = 0.0
        
        w_pf = 1.0 - w_yolo
        return w_yolo, w_pf

    def _calculate_quality_score(self, yolo_result, particle_result):
        score = 0.0
        
        if yolo_result and yolo_result['detected']:
            score += yolo_result['confidence'] * 0.4
        
        particle_conf = self.particle_filter.get_confidence()
        score += particle_conf * 0.3
        
        if yolo_result and yolo_result['detected'] and particle_result:
            distance = np.linalg.norm(
                np.array(yolo_result['bbox'][:2]) - np.array(particle_result[:2])
            )
            agreement = np.exp(-distance * 10)
            score += agreement * 0.3
        
        return min(1.0, score)

    def _adapt_parameters(self):
        if len(self.quality_history) < 5:
            return
        
        recent_quality = np.mean(list(self.quality_history)[-5:])
        
        if recent_quality > 0.7:
            self.adaptive_yolo_threshold = min(0.3, self.adaptive_yolo_threshold * 1.05)
        elif recent_quality < 0.4:
            self.adaptive_yolo_threshold = max(0.2, self.adaptive_yolo_threshold * 0.95)
        
        self.adaptive_yolo_threshold = np.clip(self.adaptive_yolo_threshold, 0.1, 0.5)
        
        recent_detections = [r for r in list(self.yolo_history)[-3:] if r['detected']]
        if recent_detections:
            yolo_reliability = np.mean([r['confidence'] for r in recent_detections])
        else:
            yolo_reliability = 0.3
        
        particle_reliability = self.particle_filter.get_confidence()
        
        if len(recent_detections) > 0:
            yolo_weight_boost = min(0.7, 0.5 + len(recent_detections) * 0.1)
            self.fusion_weights['yolo'] = yolo_weight_boost
            self.fusion_weights['particle'] = 1.0 - yolo_weight_boost
        else:
            self.fusion_weights['yolo'] = 0.3
            self.fusion_weights['particle'] = 0.7

    def _fuse_predictions(self, yolo_result, particle_result):
        self._adapt_parameters()
        
        yolo_valid = yolo_result and yolo_result['detected'] and yolo_result['confidence'] > self.adaptive_yolo_threshold
        particle_valid = particle_result is not None
        
        if yolo_valid and particle_valid:
            yolo_bbox = yolo_result['bbox']
            
            w_yolo, w_pf = self._calculate_fusion_weights(yolo_result)

            fused_bbox = [
                w_yolo * yolo_bbox[0] + w_pf * particle_result[0],
                w_yolo * yolo_bbox[1] + w_pf * particle_result[1],
                (yolo_bbox[2] + particle_result[2]) / 2,
                (yolo_bbox[3] + particle_result[3]) / 2
            ]
            confidence = (self.fusion_weights['yolo'] * yolo_result['confidence'] + 
                          self.fusion_weights['particle'] * self.particle_filter.get_confidence())
            
            source = 'fusion'
            
        elif yolo_valid:
            fused_bbox = yolo_result['bbox']
            confidence = yolo_result['confidence']
            source = 'yolo_only'
            
        elif particle_valid:
            fused_bbox = particle_result
            confidence = self.particle_filter.get_confidence()
            source = 'particle_only'
            
        else:
            return None
        
        return {
            'bbox': fused_bbox,
            'confidence': confidence,
            'source': source,
            'metadata': {
                'yolo_weight': self.fusion_weights['yolo'],
                'particle_weight': self.fusion_weights['particle'],
                'adaptive_threshold': self.adaptive_yolo_threshold,
                'particle_confidence': self.particle_filter.get_confidence()
            }
        }

    def get_tendon_prediction(self, frame):
        """Get tendon position."""
        yolo_result = self._run_yolo_detection(frame)
        self.yolo_history.append(yolo_result)
        
        particle_prediction = self.particle_filter.predict()
        
        if yolo_result['detected']:
            particle_result = self.particle_filter.update(
                yolo_result['bbox'], 
                yolo_result['confidence']
            )
        else:
            particle_result = self.particle_filter.update(None, 0.0)
        
        fused_result = self._fuse_predictions(yolo_result, particle_result)
        
        quality = self._calculate_quality_score(yolo_result, particle_result)
        self.quality_history.append(quality)
        
        if fused_result:
            return fused_result['bbox'][:2]
        else:
            return None

    def manual_tendon_adjustment(self, frame_resized, processing_w, processing_h):
        """Allow user to manually adjust tendon position."""
        global mouse_pos, mouse_clicked, adjustment_mode
        
        tendon_pred_norm = self.get_tendon_prediction(frame_resized)
        
        if tendon_pred_norm is None:
            log.warning("No initial tendon prediction available. Please click to set tendon position manually.")
            initial_pos = None
        else:
            initial_pos = (int(tendon_pred_norm[0] * processing_w), int(tendon_pred_norm[1] * processing_h))
        
        adjustment_frame = frame_resized.copy()
        window_name = "Manual Tendon Adjustment"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        adjustment_mode = True
        mouse_clicked = False
        current_pos = initial_pos
        
        log.info("=== MANUAL TENDON ADJUSTMENT ===")
        log.info("Instructions:")
        log.info("  - Click to set/adjust tendon position")
        log.info("  - Press SPACE to confirm position")
        log.info("  - Press 'r' to reset to automatic prediction")
        log.info("  - Press ESC to cancel and use automatic prediction")
        
        while True:
            display_frame = adjustment_frame.copy()
            
            if current_pos:
                cv2.circle(display_frame, current_pos, 8, (0, 255, 0), -1)
                cv2.circle(display_frame, current_pos, 12, (255, 255, 255), 2)
                
                coord_text = f"Tendon: ({current_pos[0]}, {current_pos[1]})"
                cv2.putText(display_frame, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if initial_pos and current_pos != initial_pos:
                cv2.circle(display_frame, initial_pos, 6, (0, 0, 255), -1)
                cv2.putText(display_frame, "Auto", (initial_pos[0] + 10, initial_pos[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            instructions = [
                "Click: Set position",
                "SPACE: Confirm",
                "R: Reset to auto",
                "ESC: Cancel"
            ]
            for i, instruction in enumerate(instructions):
                cv2.putText(display_frame, instruction, (10, processing_h - 80 + i*20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            cv2.imshow(window_name, display_frame)
            
            if mouse_clicked:
                current_pos = mouse_pos
                mouse_clicked = False
                log.info(f"Tendon position set to: {current_pos}")
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                if current_pos:
                    norm_x = current_pos[0] / processing_w
                    norm_y = current_pos[1] / processing_h
                    self.manual_tendon_pos = [norm_x, norm_y]
                    log.info(f"✅ Manual tendon position confirmed: ({norm_x:.3f}, {norm_y:.3f})")
                else:
                    log.warning("No position set. Using automatic prediction.")
                    self.manual_tendon_pos = tendon_pred_norm
                break
            elif key == ord('r'):
                current_pos = initial_pos
                log.info("Reset to automatic prediction")
            elif key == 27:
                log.info("Manual adjustment cancelled. Using automatic prediction.")
                self.manual_tendon_pos = tendon_pred_norm
                break
        
        adjustment_mode = False
        cv2.destroyWindow(window_name)
        
        return self.manual_tendon_pos

    def run_validation(self):
        """Main validation loop with enhanced position extraction."""
        cap = cv2.VideoCapture(self.args.video)
        if not cap.isOpened():
            log.error(f"Cannot open video: {self.args.video}"); return
        
        original_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.
        nF = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        target_size = 640
        scale = target_size / max(original_w, original_h)
        processing_w = int(original_w * scale)
        processing_h = int(original_h * scale)
        
        log.info(f"Video: {original_w}x{original_h} -> {processing_w}x{processing_h} (scale: {scale:.3f})")

        gt_palate, gt_tendon, palate_visibility = {}, {}, {}
        if hasattr(self.args, 'gt_csv') and self.args.gt_csv:
            gt_palate, gt_tendon, palate_visibility = load_ground_truth(self.args.gt_csv, self.args.video)
            if gt_palate:
                log.info(f"✅ Loaded GT palate data for {len(gt_palate)} frames.")
                log.info(f"✅ Loaded GT tendon data for {len(gt_tendon)} frames.")
            else:
                log.warning(f"❌ No ground truth palate data found for this video")
        else:
            log.info("Running in test mode without ground truth data.")

        if gt_palate:
            self._initialize_palate(cap, nF, gt_palate)
            if not self.palate_done:
                log.info("Palate initialization cancelled or failed. Exiting."); return
        else:
            log.info("Test mode: Creating dummy palate for tracking demonstration.")
            self.ref_frame_idx = 0
            self.palate = [(original_w*0.3, original_h*0.4), (original_w*0.7, original_h*0.4), 
                           (original_w*0.7, original_h*0.6), (original_w*0.3, original_h*0.6)]
            self.palate_done = True

        self._register_palate_tendon_relationship_with_manual_adjustment(cap, original_w, original_h, processing_w, processing_h, scale)
        if not self.relative_palate_shape:
            log.error("Failed to register palate-tendon relationship. Exiting."); return

        out = None
        if self.args.output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(self.args.output, fourcc, fps, (processing_w, processing_h))

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        results_data = []
        self.frame_results = []
        
        # In run_validation()

        # Initialize moved_palate and previous tendon state
        if self.palate_done and hasattr(self, 'ref_tendon_pos') and self.ref_tendon_pos:
            tendon_ref = self.ref_tendon_pos

            # Get predicted tendon at the first frame to calculate initial transform
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_first, frame_first = cap.read()
            
            if ret_first:
                frame_first_resized = cv2.resize(frame_first, (processing_w, processing_h))
                tendon_first_norm = self.get_tendon_prediction(frame_first_resized)
                
                if tendon_first_norm is not None:
                    tendon_first = (tendon_first_norm[0] * original_w, tendon_first_norm[1] * original_h)
                    
                    # Apply transformation from reference frame to first frame
                    dx_initial = (tendon_first[0] - tendon_ref[0]) * self.follow
                    dy_initial = (tendon_first[1] - tendon_ref[1]) * self.follow
                    angle_initial = dx_initial * self.rotation_sensitivity
                    
                    # 1. Translate palate based on initial displacement
                    translated_palate = [(px + dx_initial, py + dy_initial) for px, py in self.palate]
                    
                    # 2. Rotate the translated palate around the first frame's tendon
                    self.moved_palate = [rotate_point(px, py, tendon_first[0], tendon_first[1], angle_initial)
                                         for px, py in translated_palate]
                    
                    # Set the previous tendon position to the first frame's tendon
                    self.prev_tendon_pos = tendon_first
                    log.info(f"Initialized palate position for frame 0 from reference {self.ref_frame_idx}.")
                else:
                    log.warning("No tendon at frame 0. Initializing palate at reference position.")
                    self.moved_palate = self.palate[:]
                    self.prev_tendon_pos = tendon_ref
            else:
                log.warning("Could not read frame 0. Initializing palate at reference position.")
                self.moved_palate = self.palate[:]
                self.prev_tendon_pos = tendon_ref
        else:
            log.error("Cannot initialize palate tracking state. Missing reference tendon.")
        video_path = Path(self.args.video)
        parent_folder = video_path.parent.name
        video_stem = video_path.stem
        output_filename_base = f"{parent_folder}_{video_stem}"
        
        log.info(f"Starting validation process for '{output_filename_base}'...")
        
        while True:
            ret, frame = cap.read()
            if not ret: break

            frame_resized = cv2.resize(frame, (processing_w, processing_h))
            tendon_pred_norm = self.get_tendon_prediction(frame_resized)
            
            msd_value = np.nan
            tendon_error_mm = np.nan
            pal_vis = palate_visibility.get(frame_idx, False)
            
            gt_tendon_pos = gt_tendon.get(frame_idx, None)
            gt_palate_points = gt_palate.get(frame_idx, None)
            
            pred_tendon_pos = None
            if tendon_pred_norm is not None:
                pred_tendon_pos = (tendon_pred_norm[0] * original_w, tendon_pred_norm[1] * original_h)
            
            # Get current tendon position
            current_tendon = None
            if tendon_pred_norm is not None:
                current_tendon = (tendon_pred_norm[0] * original_w, tendon_pred_norm[1] * original_h)
            
            # Apply transformation if we have current and previous tendon positions
            if current_tendon is not None and self.prev_tendon_pos is not None:
                # Calculate displacement with follow factor
                dx = (current_tendon[0] - self.prev_tendon_pos[0]) * self.follow
                dy = (current_tendon[1] - self.prev_tendon_pos[1]) * self.follow
                
                # 1. Translate the palate
                self.moved_palate = [(px + dx, py + dy) for px, py in self.moved_palate]
                
                # 2. Calculate rotation angle based on horizontal movement
                angle = dx * self.rotation_sensitivity
                
                # 3. Rotate the palate around the current tendon position
                self.moved_palate = [rotate_point(px, py, current_tendon[0], current_tendon[1], angle)
                                     for px, py in self.moved_palate]
            
            # Update previous tendon position for next iteration
            if current_tendon is not None:
                self.prev_tendon_pos = current_tendon
            
            # Assign to local variable for use in visualization/output
            moved_palate = self.moved_palate

            if moved_palate and gt_palate_points:
                msd_value = mean_symmetric_distance(moved_palate, gt_palate_points, self.args.pixel_size_mm)
            
            if pred_tendon_pos is not None and gt_tendon_pos is not None:
                tendon_error_px = np.linalg.norm(np.array(pred_tendon_pos) - np.array(gt_tendon_pos))
                tendon_error_mm = tendon_error_px * self.args.pixel_size_mm

            self.frame_results.append({
                'frame_idx': frame_idx,
                'fused_bbox': tendon_pred_norm + [0.05, 0.05] if tendon_pred_norm else None
            })

            yolo_confidence = float('nan')
            fusion_confidence = float('nan')
            
            if self.yolo_history:
                latest_yolo = self.yolo_history[-1]
                if latest_yolo['detected']:
                    yolo_confidence = to_python_type(latest_yolo['confidence'])
            
            if hasattr(self, 'frame_results') and self.frame_results:
                yolo_result = self.yolo_history[-1] if self.yolo_history else {'detected': False}
                particle_result = self.particle_filter.get_estimate()
                fused_result = self._fuse_predictions(yolo_result, particle_result)
                if fused_result:
                    fusion_confidence = to_python_type(fused_result['confidence'])

            results_data.append({
                'Frame': int(frame_idx),
                'GT_Tendon_X': to_python_type(gt_tendon_pos[0]) if gt_tendon_pos else float('nan'),
                'GT_Tendon_Y': to_python_type(gt_tendon_pos[1]) if gt_tendon_pos else float('nan'),
                'Pred_Tendon_X': to_python_type(pred_tendon_pos[0]) if pred_tendon_pos else float('nan'),
                'Pred_Tendon_Y': to_python_type(pred_tendon_pos[1]) if pred_tendon_pos else float('nan'),
                'GT_Palate_Points': format_point_list(gt_palate_points) if gt_palate_points else "",
                'Moved_Palate_Points': format_point_list(moved_palate) if moved_palate else "",
                'MSD_mm': to_python_type(msd_value) if not math.isnan(msd_value) else float('nan'),
                'Tendon_Error_mm': to_python_type(tendon_error_mm) if not math.isnan(tendon_error_mm) else float('nan'),
                'Palate_Visible': bool(pal_vis),
                'YOLO_Confidence': yolo_confidence,
                'Fusion_Confidence': fusion_confidence,
                'Particle_Confidence': to_python_type(self.particle_filter.get_confidence()),
                'Effective_Particles': to_python_type(self.particle_filter.effective_particles)
            })

            vis = frame_resized.copy()
            
            if moved_palate:
                moved_palate_resized = [(x * scale, y * scale) for x, y in moved_palate]
                pts = np.array(moved_palate_resized, dtype=np.int32)
                cv2.polylines(vis, [pts], False, (0, 0, 255), 2)
            
            if gt_palate_points:
                gt_palate_resized = [(x * scale, y * scale) for x, y in gt_palate_points]
                gt_pts = np.array(gt_palate_resized, dtype=np.int32)
                cv2.polylines(vis, [gt_pts], False, (0, 255, 0), 2)
            
            if gt_tendon_pos:
                gt_pos_resized = (int(gt_tendon_pos[0] * scale), int(gt_tendon_pos[1] * scale))
                cv2.circle(vis, gt_pos_resized, 5, (0, 255, 255), -1)
            
            if tendon_pred_norm is not None:
                pred_pos = (int(tendon_pred_norm[0] * processing_w), int(tendon_pred_norm[1] * processing_h))
                cv2.circle(vis, pred_pos, 5, (255, 0, 0), -1)

            cv2.putText(vis, f"Frame: {frame_idx}", (10, 30), 0, 1, (255, 255, 255), 2)

            if out: out.write(vis)
            if not self.args.no_display:
                cv2.imshow("Enhanced Particle Filter Validation", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
            
            frame_idx += 1

        cap.release()
        cv2.destroyAllWindows()
        if out: out.release()
        self._save_detailed_results(results_data, output_filename_base)

    def _initialize_palate(self, cap, nF, gt_palate):
        """Initialize palate shape from ground truth."""
        if self.args.ref_frame is not None:
            log.info(f"Using specified reference frame: {self.args.ref_frame}")
            self.ref_frame_idx = self.args.ref_frame
            if self.ref_frame_idx in gt_palate:
                self.palate = gt_palate[self.ref_frame_idx].copy()
                self.palate_done = True
                log.info(f"Loaded GT palate from frame {self.ref_frame_idx} with {len(self.palate)} points.")
            else:
                log.error(f"No ground truth palate data found for specified reference frame {self.ref_frame_idx}.")
                self.palate_done = False
            return

        if gt_palate:
            available_frames = sorted(gt_palate.keys())
            self.ref_frame_idx = available_frames[0]
            log.info(f"No reference frame specified. Auto-selecting frame {self.ref_frame_idx} (first available).")
            
            self.palate = gt_palate[self.ref_frame_idx].copy()
            self.palate_done = True
            log.info(f"✅ Loaded GT palate from auto-selected frame {self.ref_frame_idx} with {len(self.palate)} points.")
        else:
            log.error("❌ No ground truth palate data available for auto-selection.")
            self.palate_done = False

    def _register_palate_tendon_relationship_with_manual_adjustment(self, cap, original_w, original_h, processing_w, processing_h, scale):
        """Register the spatial relationship between palate and tendon with manual adjustment option."""
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.ref_frame_idx)
        ok, ref_frame = cap.read()
        if not ok:
            log.error(f"Cannot read reference frame {self.ref_frame_idx}")
            return

        ref_frame_resized = cv2.resize(ref_frame, (processing_w, processing_h))

        if self.args.manual_adjustment:
            log.info("🎯 Manual tendon adjustment enabled")
            tendon_pred_norm = self.manual_tendon_adjustment(ref_frame_resized, processing_w, processing_h)
        else:
            tendon_pred_norm = self.get_tendon_prediction(ref_frame_resized)
            log.info("🤖 Using automatic tendon prediction")
        
        if tendon_pred_norm is None:
            log.error("No tendon prediction available at reference frame")
            return

        tendon_pred_original = (tendon_pred_norm[0] * original_w, tendon_pred_norm[1] * original_h)
        self.ref_tendon_pos = tendon_pred_original
        self.relative_palate_shape = []
        for px, py in self.palate:
            rel_x = px - tendon_pred_original[0]
            rel_y = py - tendon_pred_original[1]
            self.relative_palate_shape.append((rel_x, rel_y))

        log.info(f"Registered palate-tendon relationship with {len(self.relative_palate_shape)} relative vectors")
        log.info(f"Reference tendon position: ({tendon_pred_original[0]:.1f}, {tendon_pred_original[1]:.1f})")

    def _save_detailed_results(self, results_data, output_filename_base):
        """Save detailed results with all position data."""
        df = pd.DataFrame(results_data)
        
        valid_msd = df['MSD_mm'].dropna()
        valid_tendon_err = df['Tendon_Error_mm'].dropna()
        
        log.info("\n" + "="*60)
        log.info("ENHANCED PARTICLE FILTER VALIDATION RESULTS")
        log.info("="*60)
        log.info(f"Video: {output_filename_base}")
        log.info(f"Total frames processed: {len(df)}")
        log.info(f"Frames with valid MSD: {len(valid_msd)}")
        log.info(f"Frames with valid tendon error: {len(valid_tendon_err)}")
        
        if len(valid_msd) > 0:
            log.info(f"Mean MSD: {valid_msd.mean():.3f} ± {valid_msd.std():.3f} mm")
            log.info(f"Median MSD: {valid_msd.median():.3f} mm")
        
        if len(valid_tendon_err) > 0:
            log.info(f"Mean Tendon Error: {valid_tendon_err.mean():.3f} ± {valid_tendon_err.std():.3f} mm")
            log.info(f"Median Tendon Error: {valid_tendon_err.median():.3f} mm")
        
        log.info(f"Mean Particle Filter Confidence: {df['Particle_Confidence'].mean():.3f} ± {df['Particle_Confidence'].std():.3f}")
        log.info(f"Mean Effective Particles: {df['Effective_Particles'].mean():.1f}")
        log.info("="*60)
        
        output_csv = f"C:/Users/AU20510/Desktop/Tempo_YOLO/Recurrent_YOLO/AnalysisJournal/Auto_Tendon_palate_movement/Results_validation_arc/{output_filename_base}_detailed_positions.csv"
        
        numeric_columns = ['GT_Tendon_X', 'GT_Tendon_Y', 'Pred_Tendon_X', 'Pred_Tendon_Y', 
                           'MSD_mm', 'Tendon_Error_mm', 'YOLO_Confidence', 'Fusion_Confidence',
                           'Particle_Confidence', 'Effective_Particles']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: to_python_type(x) if not pd.isna(x) else float('nan'))
        
        df.to_csv(output_csv, index=False)
        log.info(f"📊 Detailed results saved to: {output_csv}")
        
        summary_data = {
            'Video': output_filename_base,
            'Total_Frames': len(df),
            'Frames_with_GT_Palate': len(df[df['GT_Palate_Points'].notna()]),
            'Frames_with_GT_Tendon': len(df[df['GT_Tendon_X'].notna()]),
            'Frames_with_Pred_Tendon': len(df[df['Pred_Tendon_X'].notna()]),
            'Frames_with_Moved_Palate': len(df[df['Moved_Palate_Points'].notna()]),
            'Mean_MSD_mm': valid_msd.mean() if len(valid_msd) > 0 else np.nan,
            'Std_MSD_mm': valid_msd.std() if len(valid_msd) > 0 else np.nan,
            'Median_MSD_mm': valid_msd.median() if len(valid_msd) > 0 else np.nan,
            'Mean_Tendon_Error_mm': valid_tendon_err.mean() if len(valid_tendon_err) > 0 else np.nan,
            'Std_Tendon_Error_mm': valid_tendon_err.std() if len(valid_tendon_err) > 0 else np.nan,
            'Median_Tendon_Error_mm': valid_tendon_err.median() if len(valid_tendon_err) > 0 else np.nan,
            'Mean_Particle_Confidence': df['Particle_Confidence'].mean(),
            'Mean_Effective_Particles': df['Effective_Particles'].mean()
        }
        
        summary_df = pd.DataFrame([summary_data])
        summary_csv = f"C:/Users/AU20510/Desktop/Tempo_YOLO/Recurrent_YOLO/AnalysisJournal/Auto_Tendon_palate_movement/Results_validation_arc/{output_filename_base}_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        log.info(f"📋 Summary saved to: {summary_csv}")

def main():
    parser = argparse.ArgumentParser(description='Enhanced Particle Filter Palate Validation with Position Extraction')
    parser.add_argument('--video', required=True, help='Path to input video')
    parser.add_argument('--yolo-model', default='best.pt', help='Path to YOLO model (.pt file)')
    parser.add_argument('--gt-csv', default='C:/Users/AU20510/Desktop/Visibility_palate_tendon/master_annotations_new.csv', help='Path to ground truth CSV file')
    parser.add_argument('--ref-frame', type=int, help='Reference frame for palate initialization')
    parser.add_argument('--output', help='Path to output video (optional)')
    parser.add_argument('--confidence', type=float, default=0.2, help='YOLO confidence threshold')
    parser.add_argument('--pixel-size-mm', type=float, default=0.083, help='Pixel size in millimeters')
    parser.add_argument('--n-particles', type=int, default=200, help='Number of particles for particle filter')
    parser.add_argument('--rotation-sensitivity', type=float, default=0.003, help='Sensitivity factor for palate rotation based on horizontal tendon movement.')
    parser.add_argument('--no-display', action='store_true', help='Disable video display')
    parser.add_argument('--manual-adjustment', action='store_true', help='Enable manual tendon position adjustment')
    parser.add_argument('--test-mode', action='store_true', help='Run in test mode without ground truth data')
    
    args = parser.parse_args()
    
    if not os.path.isfile(args.video):
        log.error(f"Video file not found: {args.video}")
        return
    if not os.path.isfile(args.yolo_model):
        log.error(f"YOLO model file not found: {args.yolo_model}")
        return
    if args.gt_csv and not os.path.isfile(args.gt_csv):
        log.error(f"Ground truth CSV file not found: {args.gt_csv}")
        return
    
    if not args.gt_csv:
        args.test_mode = True
        log.info("No ground truth CSV provided. Running in test mode.")
    
    try:
        validator = EnhancedPalateValidator(args)
        validator.run_validation()
    except Exception as e:
        log.error(f"Validation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()