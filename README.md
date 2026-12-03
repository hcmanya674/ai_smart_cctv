AI-Powered Smart CCTV Surveillance and Event Retrieval System

1. Project Overview

This project aims to develop an AI-powered CCTV surveillance system that analyzes recorded video footage using computer vision and deep learning techniques.

The system combines multiple AI models to support semantic video search, image captioning, object detection, object tracking, movement analysis, and event detection.

The project is designed to run on CPU-based systems.

2. Technologies Used

Python

OpenCV

PyTorch

OpenCLIP (CLIP)

Florence-2

Grounding DINO

ByteTrack

Supervision

NumPy

Pandas

Matplotlib

3. Current Features

Video frame extraction

Natural-language semantic video search using CLIP

Image caption generation using Florence-2

Zero-shot object detection using Grounding DINO

Object tracking using ByteTrack

Object movement analysis

Event classification and CSV report generation

4. Project Structure

ai_smart_cctv/
│
├── videos/
│   ├── entrance/
│   ├── parking/
│   └── reception/
│
├── extracted_frames/
├── metadata/
│   ├── frames.csv
│   ├── movement_data.csv
│   └── events.csv
│
├── test_images/
├── tracking_output/
├── models/
│
├── extract_frames.py
├── clip_search.py
├── clip_test.py
├── clip_video_search.py
├── florence_caption.py
├── grounding_dino_test.py
├── bytetrack_test.py
├── movement_analysis.py
├── event_detection.py
│
├── requirements.txt
├── README.md
└── .gitignore

5. Installation

Step 1: Clone the repository

git clone https://github.com/hcmanya674/ai_smart_cctv.git
cd ai_smart_cctv

Step 2: Create a virtual environment

python -m venv .venv

Step 3: Activate the environment

Windows PowerShell:

.\.venv\Scripts\Activate.ps1

Step 4: Install dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt

Install a compatible CPU version of PyTorch and torchvision if required by your system.

6. Running the Project

Run the individual Python scripts from the project root directory.

Extract video frames:

python extract_frames.py

Run semantic video search:

python clip_video_search.py

Run Florence-2 captioning:

python florence_caption.py

Run object detection:

python grounding_dino_test.py

Run object tracking:

python bytetrack_test.py

Run movement analysis:

python movement_analysis.py

Run event detection:

python event_detection.py

Some scripts require their corresponding input files and downloaded AI models.

7. AI Models

The project uses the following models:

OpenCLIP: Semantic image and text matching.

Florence-2: Image caption generation.

Grounding DINO: Text-prompt-based object detection.

ByteTrack: Multi-object tracking.

Models are downloaded separately when required. Model weights are not included in this repository.

8. Hardware Requirements

Python environment compatible with the listed dependencies.

Recommended RAM: 16 GB.

CPU-based execution supported.

NVIDIA GPU is not mandatory, although inference may be slower on CPU.

9. Future Enhancements

Natural-language prompt-to-video clip extraction.

Improved object attribute recognition.

Cross-camera object tracking.

Real-time CCTV stream integration.

Interactive surveillance dashboard.

10. Repository

GitHub: https://github.com/hcmanya674/ai_smart_cctv