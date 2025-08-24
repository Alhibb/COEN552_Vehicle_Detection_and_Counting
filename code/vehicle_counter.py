
"""
YOLOv5 Vehicle Detection and Counting in Google Colab
Course: COEN552: Computer Vision
Department: Computer Engineering Department, Ahmadu Bello University Zaria
Group: Group 15
"""

import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import math
from IPython.display import YouTubeVideo, display, FileLink
import time
import warnings

# Suppress the specific FutureWarning about torch.cuda.amp.autocast
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=FutureWarning, message="`torch.cuda.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('cuda', args...)` instead.")

print("Starting environment setup...")

# --- 1. Google Colab Setup ---
# Install yt-dlp and opencv-python-headless
# YOLOv5 requirements are handled by its own requirements.txt
!pip install yt-dlp
!pip install --upgrade opencv-python-headless matplotlib

# Clone YOLOv5 repository and install its dependencies
print("\nCloning YOLOv5 repository...")
# Check if yolov5 directory already exists to prevent 'fatal: destination path' error on re-run
if not os.path.exists('yolov5'):
    !git clone https://github.com/ultralytics/yolov5
else:
    print("YOLOv5 repository already exists. Skipping clone.")

%cd yolov5
!pip install -r requirements.txt
%cd ..
print("YOLOv5 repository cloned and dependencies installed successfully.")

# --- 2. Download Video ---
youtube_url = "https://www.youtube.com/watch?v=MNn9qKG2UFI"
video_filename = "traffic_video.mp4"
output_video_path = "output_traffic_counting.mp4"

print(f"\nDownloading video from {youtube_url}...")
# Using yt-dlp to download the best quality MP4 video
!yt-dlp -f 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]' -o {video_filename} {youtube_url}

if not os.path.exists(video_filename):
    print(f"Error: Video file '{video_filename}' not found after download.")
else:
    print(f"Video '{video_filename}' downloaded successfully.")
    print("\nOriginal Video Preview:")
    display(YouTubeVideo(youtube_url, width=800, height=450))

# --- 3. YOLOv5 Model Loading ---
print("\nLoading pre-trained YOLOv5s model...")
model = torch.hub.load('yolov5', 'yolov5s', source='local', pretrained=True, _verbose=False)

model.conf = 0.4  # NMS confidence threshold
model.iou = 0.5   # NMS IoU threshold
# model.to('cuda' if torch.cuda.is_available() else 'cpu') # Uncomment to set device

model.eval()

class_names = model.names
print(f"YOLOv5 model loaded with {len(class_names)} classes.")
print(f"Available classes: {class_names}")

vehicle_class_names = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']

vehicle_class_ids = []
for idx, name_in_model in class_names.items():
    if name_in_model in vehicle_class_names:
        vehicle_class_ids.append(idx)

if not vehicle_class_ids:
    print(f"Warning: None of the specified vehicle classes {vehicle_class_names} found in model's class list.")
else:
    print(f"Target vehicle classes for counting: {', '.join([class_names[idx] for idx in vehicle_class_ids])}")


# --- 4. Vehicle Counting Logic (Centroid Tracking) ---
class ObjectTracker:
    def __init__(self, max_distance_threshold=100, max_unseen_frames=20):
        """
        Initializes the tracker.

        Args:
            max_distance_threshold (int): Max pixel distance a centroid can move between frames.
            max_unseen_frames (int): Number of frames an object can be missed before loss.
        """
        self.next_object_id = 0
        self.tracked_objects = {}
        self.max_distance_threshold = max_distance_threshold
        self.max_unseen_frames = max_unseen_frames
        self.total_counts = defaultdict(int)

    def _get_distance(self, p1, p2):
        """Calculates Euclidean distance between two points."""
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def update(self, detections):
        """
        Updates the tracker with new detections from the current frame.

        Args:
            detections (list): List of (x1, y1, x2, y2, class_name, confidence) tuples.
        """
        current_centroids_data = []
        for det in detections:
            x1, y1, x2, y2, class_name = det[0], det[1], det[2], det[3], det[4]
            centroid_x = int((x1 + x2) / 2)
            centroid_y = int((y1 + y2) / 2)
            current_centroids_data.append({
                'centroid': (centroid_x, centroid_y),
                'class_name': class_name,
                'bbox': (x1, y1, x2, y2)
            })

        matched_detection_indices = set()
        updated_object_ids = set()

        for obj_id, obj_data in list(self.tracked_objects.items()):
            min_dist = float('inf')
            matched_idx = -1

            for i, current_det_data in enumerate(current_centroids_data):
                if i in matched_detection_indices:
                    continue

                dist = self._get_distance(obj_data['centroid'], current_det_data['centroid'])
                if dist < min_dist:
                    min_dist = dist
                    matched_idx = i

            if matched_idx != -1 and min_dist < self.max_distance_threshold:
                self.tracked_objects[obj_id]['centroid'] = current_centroids_data[matched_idx]['centroid']
                self.tracked_objects[obj_id]['frames_since_last_seen'] = 0
                self.tracked_objects[obj_id]['bbox'] = current_centroids_data[matched_idx]['bbox']
                self.tracked_objects[obj_id]['class_name'] = current_det_data['class_name']
                updated_object_ids.add(obj_id)
                matched_detection_indices.add(matched_idx)

                if not self.tracked_objects[obj_id]['counted']:
                    self.total_counts[self.tracked_objects[obj_id]['class_name']] += 1
                    self.tracked_objects[obj_id]['counted'] = True
            else:
                self.tracked_objects[obj_id]['frames_since_last_seen'] += 1

        for i, current_det_data in enumerate(current_centroids_data):
            if i not in matched_detection_indices:
                new_id = self.next_object_id
                self.tracked_objects[new_id] = {
                    'centroid': current_det_data['centroid'],
                    'class_name': current_det_data['class_name'],
                    'frames_since_last_seen': 0,
                    'counted': True,
                    'bbox': current_det_data['bbox']
                }
                self.total_counts[current_det_data['class_name']] += 1
                self.next_object_id += 1
                updated_object_ids.add(new_id)

        objects_to_remove = []
        for obj_id, obj_data in self.tracked_objects.items():
            if obj_data['frames_since_last_seen'] > self.max_unseen_frames:
                objects_to_remove.append(obj_id)

        for obj_id in objects_to_remove:
            del self.tracked_objects[obj_id]

    def get_tracked_objects_data(self):
        """Returns data for all currently tracked objects."""
        data = []
        for obj_id, obj_data in self.tracked_objects.items():
            data.append((obj_id, obj_data['centroid'], obj_data['class_name'], obj_data['bbox']))
        return data

    def get_total_counts(self):
        """Returns the total cumulative counts for each vehicle class."""
        return self.total_counts

tracker = ObjectTracker(max_distance_threshold=100, max_unseen_frames=25)


# --- 5. Video Processing Loop ---
cap = cv2.VideoCapture(video_filename)

if not cap.isOpened():
    print(f"Error: Could not open video file '{video_filename}'. Please check the path and download status.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

print(f"\nStarting video processing. Total frames: {total_frames}, FPS: {fps}")
print(f"Output video will be saved to: {output_video_path}")

frame_count = 0
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    results = model(frame, size=640)

    current_frame_detections = []
    for *xyxy, conf, cls in results.xyxy[0]:
        class_id = int(cls)
        if class_id in vehicle_class_ids:
            x1, y1, x2, y2 = map(int, xyxy)
            class_name = class_names[class_id]
            current_frame_detections.append((x1, y1, x2, y2, class_name, float(conf)))

    tracker.update(current_frame_detections)

    tracked_objects_data = tracker.get_tracked_objects_data()
    for obj_id, centroid, class_name, bbox in tracked_objects_data:
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{class_name}-{obj_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.circle(frame, centroid, 5, (0, 0, 255), -1)

    total_counts_text = "Total Counts:\n"
    for cls_name, count in tracker.get_total_counts().items():
        total_counts_text += f" {cls_name}: {count}\n"

    y_offset = 30
    for i, line in enumerate(total_counts_text.split('\n')):
        if line.strip():
            cv2.putText(frame, line.strip(), (10, y_offset + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    out.write(frame)

    if frame_count % 100 == 0:
        elapsed_time = time.time() - start_time
        fps_current = frame_count / elapsed_time if elapsed_time > 0 else 0
        print(f"Processed {frame_count}/{total_frames} frames. Current FPS: {fps_current:.2f}")

cap.release()
out.release()
print(f"\nVideo processing finished. Output video saved to '{output_video_path}'.")

display(FileLink(output_video_path))


# --- 6. Post-processing and Visualization (Plotting Total Counts) ---
final_counts = tracker.get_total_counts()

print("\n--- Final Vehicle Counts by Class ---")
if final_counts:
    classes = list(final_counts.keys())
    counts = list(final_counts.values())

    sorted_indices = np.argsort(counts)[::-1]
    classes = [classes[i] for i in sorted_indices]
    counts = [counts[i] for i in sorted_indices]

    for cls_name, count in zip(classes, counts):
        print(f"- {cls_name.capitalize()}: {count}")

    plt.figure(figsize=(10, 6))
    plt.bar(classes, counts, color='skyblue', width=0.7)
    plt.xlabel('Vehicle Class', fontsize=12)
    plt.ylabel('Total Count', fontsize=12)
    plt.title('Total Unique Vehicle Counts by Class', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    plt.show()
else:
    print("No vehicles were counted in the video.")

