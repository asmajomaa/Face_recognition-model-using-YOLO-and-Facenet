# Face Recognition and Attendance System

A local Flask application that uses a webcam to detect and recognize faces, record attendance, and display attendance records in a browser. The project includes a FaceNet-based embedding workflow and an alternate YOLO-based camera application.

## Features

- Webcam video feed and face detection.
- Capture face images locally and create FaceNet embeddings.
- Match detected faces against a locally stored face database.
- Record attendance in a CSV file and view it in the web interface.
- Optional YOLO-based detection using `app.py`.

## Requirements

- Windows, macOS, or Linux with a working webcam.
- Python 3.8 or 3.9 is recommended for the pinned, older dependency versions.

## Setup

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

Start the web application with dataset capture and face-training controls:

```powershell
python simple_web_app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser, allow camera access, and use the page controls to start the camera. Capture images for a person and use the training control to create the face database. The application stores captured images under `dataset/` and embeddings in `models/face_database.pkl`.

An alternate YOLO-based application is available with:

```powershell
python app.py
```

The first run may download model weights. `app.py` expects the face database at `models/face_database.pkl`; it is not included in this repository, so recognition requires creating a database first with the capture/training workflow.

## Local data and privacy

No face dataset or trained face database is included. Captured face images, model `.pkl` files, attendance CSVs, and discipline reports are ignored by Git and remain local. Only collect or use biometric data with the appropriate consent and safeguards. This project is a local demo; do not expose the Flask development server to the public internet.

## Notebooks

The Jupyter notebooks in the repository contain data collection, registration, and face-recognition experiments. They are supplementary to the Flask applications.
