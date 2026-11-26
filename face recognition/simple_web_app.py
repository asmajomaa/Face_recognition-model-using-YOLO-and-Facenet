import os
import cv2
import numpy as np
import datetime
import pickle
from flask import Flask, render_template, Response, jsonify, request

app = Flask(__name__)

# Load the existing face recognition system
import sys
import importlib.util
import pandas as pd

# Global variables
camera = None
is_running = False
recognized_students = set()
already_recognized = set()
last_face_detected_time = None
auto_shutdown_seconds = 30

# Face detection (Haar cascade) initialized once
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Dataset capture state
dataset_mode = False
dataset_target_name = ''
dataset_save_count = 0
dataset_max_images = 50

# Load the face database
def load_database(database_path='models/face_database.pkl'):
    if os.path.exists(database_path):
        with open(database_path, 'rb') as f:
            return pickle.load(f)
    else:
        return {}

# Initialize database
face_database = load_database()

# Optional FaceNet embedding support
facenet = None
try:
    from facenet_pytorch import InceptionResnetV1
    import torch
    facenet = InceptionResnetV1(pretrained='vggface2').eval()
    def get_embedding_from_face(face_bgr):
        try:
            img = cv2.resize(face_bgr, (160, 160))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(img).permute(2, 0, 1).float()
            tensor = (tensor - 127.5) / 128.0
            tensor = tensor.unsqueeze(0)
            with torch.no_grad():
                embedding = facenet(tensor)
            return embedding.numpy()[0]
        except Exception as e:
            print(f"Embedding error: {e}")
            return None
except Exception as e:
    print("FaceNet not available:", e)
    facenet = None

# Record attendance
def record_attendance(person_id):
    # Create attendance directory if it doesn't exist
    os.makedirs('attendance', exist_ok=True)
    
    # Create attendance file if it doesn't exist
    attendance_file = os.path.join('attendance', 'attendance.csv')
    if not os.path.exists(attendance_file):
        with open(attendance_file, 'w') as f:
            f.write('name,timestamp,confidence\n')
            
    # Record attendance
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(attendance_file, 'a') as f:
        f.write(f'{person_id},{timestamp},1.0\n')
        
    print(f"✅ Attendance recorded for {person_id}")

# Record discipline issue
def record_discipline_issue(person_id, issue_description):
    # Create discipline file if it doesn't exist
    discipline_file = 'discipline_report.csv'
    if not os.path.exists(discipline_file):
        with open(discipline_file, 'w') as f:
            f.write('name,timestamp,issue\n')
            
    # Record discipline issue
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(discipline_file, 'a') as f:
        f.write(f'{person_id},{timestamp},{issue_description}\n')
        
    print(f"📝 Discipline issue recorded for {person_id}")

# Start camera
def start_camera():
    global camera, is_running, last_face_detected_time, recognized_students, already_recognized
    
    if camera is None:
        camera = cv2.VideoCapture(0)
        
        # If camera doesn't open, try with DirectShow backend (Windows)
        if not camera.isOpened():
            print("⚠️ Failed to open camera with default backend, trying DirectShow...")
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            
        if not camera.isOpened():
            print("❌ Error: Could not open camera")
            return False
            
        is_running = True
        last_face_detected_time = None
        recognized_students = set()
        already_recognized = set()
        return True
    return False

# Stop camera
def stop_camera():
    global camera, is_running, recognized_students, already_recognized, last_face_detected_time
    
    if camera is not None and is_running:
        camera.release()
        camera = None
        is_running = False
        
        # Log attendance in discipline report for all recognized students
        for student_id in recognized_students:
            record_discipline_issue(student_id, "Attendance recorded by system shutdown")
        
        # Reset variables
        recognized_students = set()
        already_recognized = set()
        last_face_detected_time = None
        
        return True
    return False

# Process frame for face recognition
def process_frame(frame):
    global last_face_detected_time, recognized_students, already_recognized
    
    # Placeholder for face detection - in a real app, use your existing face detection code
    # For demo purposes, we'll simulate face detection with a simple gray conversion
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Update last face detection time if faces are found
    if len(faces) > 0:
        last_face_detected_time = datetime.datetime.now()
    
    # Dataset capture if enabled
    if dataset_mode and len(faces) > 0:
        os.makedirs(os.path.join('dataset', dataset_target_name), exist_ok=True)
        for (x, y, w, h) in faces:
            face_crop = frame[y:y+h, x:x+w]
            save_path = os.path.join('dataset', dataset_target_name, f"{dataset_target_name}_{dataset_save_count}.jpg")
            cv2.imwrite(save_path, face_crop)
            dataset_save_count += 1
            # Draw progress
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 165, 0), 2)
            cv2.putText(frame, f"Saving {dataset_target_name}: {dataset_save_count}/{dataset_max_images}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            if dataset_save_count >= dataset_max_images:
                # Auto-stop dataset capture
                print(f"✅ Dataset capture completed for {dataset_target_name} ({dataset_save_count} images)")
                stop_dataset_capture()
                break

    # Process each face for recognition
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        person_id = None
        similarity = 0.0
        face_crop = frame[y:y+h, x:x+w]

        # Try FaceNet + database if available
        if facenet is not None and face_database:
            emb = get_embedding_from_face(face_crop)
            if emb is not None:
                best_name = None
                best_sim = 0.0
                for name, embeddings in face_database.items():
                    for stored_emb in embeddings:
                        denom = (np.linalg.norm(emb) * np.linalg.norm(stored_emb))
                        if denom == 0:
                            continue
                        sim = float(np.dot(emb, stored_emb) / denom)
                        if sim > best_sim:
                            best_sim = sim
                            best_name = name
                if best_name is not None and best_sim >= 0.6:
                    person_id = best_name
                    similarity = best_sim

        # Fallback: simple placeholder when no model
        if person_id is None:
            person_id = "Unknown"
            similarity = 0.0

        # Add to recognized students set when known
        if person_id != "Unknown":
            recognized_students.add(person_id)

        # Visuals and attendance
        if person_id != "Unknown":
            if person_id in already_recognized:
                # Already registered
                cv2.rectangle(frame, (x, y), (x+w, y+h), (150, 150, 150), 2)
                cv2.putText(frame, f"{person_id} (Already Registered)", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
            else:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"{person_id} ({similarity:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if similarity >= 0.6:
                    record_attendance(person_id)
                    already_recognized.add(person_id)
                    print(f"✅ {person_id} recognized with {similarity:.2f} accuracy and marked as registered")
        else:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, f"Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Check for auto-shutdown (if faces were detected at least once)
    if last_face_detected_time is not None:
        time_since_last_face = (datetime.datetime.now() - last_face_detected_time).total_seconds()
        
        # Display countdown if no faces detected for a while
        if time_since_last_face > 5:  # Start showing countdown after 5 seconds
            remaining = auto_shutdown_seconds - time_since_last_face
            if remaining > 0:
                countdown_text = f"Auto-shutdown in {int(remaining)} seconds..."
                cv2.putText(frame, countdown_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Auto-shutdown after specified duration with no faces
        if time_since_last_face >= auto_shutdown_seconds:
            print(f"✅ Auto-shutdown triggered after {auto_shutdown_seconds} seconds with no faces detected")
            stop_camera()
            return None
    
    return frame

# Generate frames
def generate_frames():
    global camera, is_running
    
    while is_running and camera is not None:
        success, frame = camera.read()
        if not success:
            break
        
        # Process frame for face recognition
        processed_frame = process_frame(frame)
        if processed_frame is None:
            break
        
        # Encode frame to JPEG
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def start_camera_route():
    if start_camera():
        return jsonify({'status': 'success', 'message': 'Camera started'})
    else:
        return jsonify({'status': 'error', 'message': 'Failed to start camera'})

@app.route('/stop_camera', methods=['POST'])
def stop_camera_route():
    print("🛑 Stop camera request received")
    if stop_camera():
        print("✅ Camera stopped successfully")
        return jsonify({'status': 'success', 'message': 'Camera stopped'})
    else:
        print("❌ Failed to stop camera - camera not running")
        return jsonify({'status': 'error', 'message': 'Camera not running'})

@app.route('/status', methods=['GET'])
def status():
    """Return simple system status for frontend polling"""
    return jsonify({
        'status': 'success',
        'is_running': is_running,
        'recognized_count': len(recognized_students),
        'dataset_mode': dataset_mode,
        'dataset_target_name': dataset_target_name,
        'dataset_save_count': dataset_save_count,
        'dataset_max_images': dataset_max_images
    })

# Dataset capture controls
def stop_dataset_capture():
    global dataset_mode, dataset_target_name, dataset_save_count
    dataset_mode = False
    print(f"🛑 Dataset capture stopped for {dataset_target_name} at {dataset_save_count} images")
    dataset_target_name = ''
    dataset_save_count = 0

@app.route('/start_dataset', methods=['POST'])
def start_dataset():
    global dataset_mode, dataset_target_name, dataset_save_count, dataset_max_images
    data = request.get_json(force=True) or {}
    name = data.get('name', '').strip()
    max_images = int(data.get('max_images', 50))
    if not name:
        return jsonify({'status': 'error', 'message': 'Name is required'}), 400
    os.makedirs(os.path.join('dataset', name), exist_ok=True)
    dataset_mode = True
    dataset_target_name = name
    dataset_save_count = 0
    dataset_max_images = max_images
    return jsonify({'status': 'success', 'message': f'Dataset capture started for {name}', 'max_images': max_images})

@app.route('/stop_dataset', methods=['POST'])
def stop_dataset():
    stop_dataset_capture()
    return jsonify({'status': 'success', 'message': 'Dataset capture stopped'})

@app.route('/train_faces', methods=['POST'])
def train_faces():
    """Compute embeddings for dataset images and update face_database.pkl"""
    global face_database
    if facenet is None:
        return jsonify({'status': 'error', 'message': 'facenet-pytorch not installed. Please install to train embeddings.'}), 500
    db = {}
    dataset_root = 'dataset'
    if not os.path.isdir(dataset_root):
        return jsonify({'status': 'error', 'message': 'No dataset directory found'}), 404
    for name in os.listdir(dataset_root):
        person_dir = os.path.join(dataset_root, name)
        if not os.path.isdir(person_dir):
            continue
        embeddings = []
        for fname in os.listdir(person_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(person_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            emb = get_embedding_from_face(img)
            if emb is not None:
                embeddings.append(emb)
        if embeddings:
            db[name] = embeddings
    if not db:
        return jsonify({'status': 'error', 'message': 'No embeddings computed. Ensure dataset images exist.'}), 400
    os.makedirs('models', exist_ok=True)
    with open(os.path.join('models', 'face_database.pkl'), 'wb') as f:
        pickle.dump(db, f)
    face_database = db
    return jsonify({'status': 'success', 'message': 'Face database updated', 'persons': list(db.keys())})

@app.route('/get_attendance', methods=['GET'])
def get_attendance():
    # Prefer new path, but fallback to legacy root-level file
    attendance_file = os.path.join('attendance', 'attendance.csv')
    if not os.path.exists(attendance_file):
        legacy_file = 'attendance.csv'
        attendance_file = legacy_file if os.path.exists(legacy_file) else attendance_file
    if os.path.exists(attendance_file):
        try:
            df = pd.read_csv(attendance_file)
            # Ensure expected columns
            for col in ['name', 'timestamp', 'confidence']:
                if col not in df.columns:
                    df[col] = ''
            # Limit to expected columns to avoid NaN in unknown extra columns
            df = df[['name', 'timestamp', 'confidence']]
            # Clean confidence
            df['confidence'] = pd.to_numeric(df['confidence'], errors='coerce').fillna(0.0).round(2)
            # Replace NaN in string columns
            for col in ['name', 'timestamp']:
                if col in df.columns:
                    df[col] = df[col].astype(str).replace(['NaN', 'nan', 'NaT'], '')
            # Sort latest first
            if 'timestamp' in df.columns:
                try:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                    df = df.sort_values('timestamp', ascending=False)
                    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
                    df['timestamp'] = df['timestamp'].fillna('')
                except Exception:
                    pass
            return jsonify({'status': 'success', 'data': df.to_dict('records')})
        except Exception as e:
            return jsonify({'status': 'error', 'message': f'Failed to read attendance: {e}'})
    else:
        return jsonify({'status': 'error', 'message': 'No attendance records found'})

@app.route('/get_discipline', methods=['GET'])
def get_discipline():
    discipline_file = 'discipline_report.csv'
    if os.path.exists(discipline_file):
        try:
            df = pd.read_csv(discipline_file)
            # Ensure columns exist
            for col in ['name', 'timestamp', 'issue']:
                if col not in df.columns:
                    df[col] = ''
            # Limit to expected columns
            df = df[['name', 'timestamp', 'issue']]
            # Replace NaN in string columns
            for col in ['name', 'timestamp', 'issue']:
                if col in df.columns:
                    df[col] = df[col].astype(str).replace(['NaN', 'nan', 'NaT'], '')
            # Sort latest first
            if 'timestamp' in df.columns:
                try:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                    df = df.sort_values('timestamp', ascending=False)
                    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
                    df['timestamp'] = df['timestamp'].fillna('')
                except Exception:
                    pass
            return jsonify({'status': 'success', 'data': df.to_dict('records')})
        except Exception as e:
            return jsonify({'status': 'error', 'message': f'Failed to read discipline report: {e}'})
    else:
        return jsonify({'status': 'error', 'message': 'No discipline records found'})

if __name__ == '__main__':
    app.run(debug=True)