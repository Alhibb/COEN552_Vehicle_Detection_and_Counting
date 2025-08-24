# Vehicle Detection and Counting using YOLOv5

This folder contains the Python script (`vehicle_counter.py`) for detecting and counting different classes of vehicles in a traffic video using a pre-trained YOLOv5 model. It includes logic to prevent double-counting and visualizes the total counts.

## Project Overview

The `vehicle_counter.py` script performs the following steps:
1.  **Environment Setup**: Installs necessary Python packages and clones the official YOLOv5 repository.
2.  **Video Download**: Downloads a specified YouTube traffic video for analysis.
3.  **Model Loading**: Loads a pre-trained YOLOv5s model, configured for vehicle detection.
4.  **Vehicle Tracking**: Implements a centroid-based tracking algorithm to assign unique IDs to vehicles and prevent double-counting across frames.
5.  **Video Processing**: Iterates through video frames, performs object detection, updates the tracker, and annotates the frames with bounding boxes, object IDs, and real-time total counts.
6.  **Results Visualization**: Generates a bar chart showing the final cumulative count for each vehicle class detected in the entire video.
7.  **Discussion**: Provides a detailed discussion on challenges faced in vehicle detection and counting.

## How to Run

### Prerequisites

*   Google Colab environment (recommended for GPU access).
*   Internet connection to download the video and model weights.

### Steps:

1.  **Upload `vehicle_counter.py` to Google Colab**:
    *   Open Google Colab.
    *   Go to `File > Upload notebook` and select `vehicle_counter.py`. (Alternatively, create a new notebook and paste the code).
2.  **Run the Code Cells**:
    *   Ensure your Colab runtime type is set to `GPU` (Runtime > Change runtime type > Hardware accelerator > GPU).
    *   Run all cells sequentially. The script will:
        *   Install dependencies (`yt-dlp`, `opencv-python-headless`, `matplotlib`).
        *   Clone the YOLOv5 repository and install its specific requirements.
        *   Download the traffic video from the specified YouTube URL.
        *   Load the YOLOv5s model (downloading weights if not cached).
        *   Process the video frame-by-frame, performing detection and tracking. This will print progress updates.
        *   Save the processed video as `output_traffic_counting.mp4`.
        *   Display a download link for the processed video.
        *   Show the final vehicle counts and a bar chart visualization.
        *   Print the discussion on challenges and recommendations.

### Output Files:

*   **`traffic_video.mp4`**: The downloaded input video file.
*   **`output_traffic_counting.mp4`**: The processed video with detections, tracking IDs, and real-time counts.
*   **`total_counts_bar_chart.png`**: (This will be displayed in Colab and can be saved manually from the output.) A bar chart representing the final unique counts per vehicle class.

## Dependencies (Directly installed by script):

*   `yt-dlp`
*   `opencv-python-headless`
*   `matplotlib`

**Note**: The script also handles cloning the YOLOv5 repository and installing its `requirements.txt` which covers `torch`, `torchvision`, `numpy`, `scipy`, `PyYAML`, `requests`, `gitpython`, `tqdm`, `ultralytics`, `pandas`, `seaborn`, `psutil`, `pillow`, `thop`, `setuptools`, and `packaging`.