# Data Used in Project

This folder contains the primary input data used for the vehicle detection and counting project.

## Contents:

1.  **`traffic_video.mp4`**:
    *   **Description**: This is the YouTube traffic video (`https://www.youtube.com/watch?v=MNn9qKG2UFI`) used as input for the vehicle detection and counting system. It features various types of vehicles (cars, trucks, buses, motorcycles, and potentially bicycles) moving in a dynamic traffic environment.
    *   **Purpose**: It serves as the real-world scenario on which the YOLOv5 model and tracking algorithm are applied to demonstrate their functionality.
    *   **Source**: Downloaded programmatically using `yt-dlp` from the specified YouTube URL.

## Training Data:

*   **No custom annotated datasets or training data were used by Group 15 for this project.**
*   The project leverages a **pre-trained YOLOv5s model**, which was originally trained on the large-scale **COCO (Common Objects in Context) dataset**. The COCO dataset contains 80 object categories, including a comprehensive set of vehicle classes, making it suitable for this task without requiring additional fine-tuning or custom training data.