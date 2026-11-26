import os
import cv2
import torch
import pickle
import numpy as np
import pandas as pd
import datetime
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

app = Flask(__name__)

class FaceRecognitionSystem:
    def __init__(self, database_path='models/face_database.pkl', 
                 model_path='yolov8n.pt',
                 similarity_threshold=0.6):
        # Load YOLO model for face detection
        self.model = YOLO(model_path)
        
        # Load FaceNet model for face embedding
        self.facenet = InceptionResnetV1(pretrained='vggface2').eval()
        
        # Set threshold
        self.similarity_threshold = similarity_threshold
        
        # Database path
        self.database_path = database_path
        
        # Load database if exists
        self.database = self.load_database()
        
        # Create attendance directory if it doesn't exist
        os.makedirs('attendance', exist_ok=True)
        
        # Initialize variables
        self.camera = None
        self.recognized_students = set()
        self.already_recognized = set()
        self.last_face_detected_time = None
        self.auto_shutdown_seconds = 30
        self.is_running = False
        
    def load_database(self):
        """Load face database from file"""
        if os.path.exists(self.database_path):
            with open(self.database_path, 'rb') as f:
                return pickle.load(f)
        else:
            return {}
            
    def detect_faces_yolo(self, image):
        """Detect faces using YOLO"""
        results = self.model(image, classes=0)  # class 0 is person
        faces = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                # Calculate face area
                face_area = (x2 - x1) * (y2 - y1)
                
                # Skip if face is too small
                if face_area < 1000:
                    continue
                    
                # Add face to list
                faces.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': float(box.conf[0])
                })
                
        return faces
        
    def extract_embedding(self, image, bbox):
        """Extract face embedding using FaceNet"""
        try:
            # Extract face from image
            x1, y1, x2, y2 = bbox
            face = image[y1:y2, x1:x2]
            
            # Resize face to 160x160
            face = cv2.resize(face, (160, 160))
            
            # Convert to RGB
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            
            # Convert to tensor
            face = torch.from_numpy(face).permute(2, 0, 1).float()
            
            # Normalize
            face = (face - 127.5) / 128.0
            
            # Add batch dimension
            face = face.unsqueeze(0)
            
            # Extract embedding
            with torch.no_grad():
                embedding = self.facenet(face)
                
            return embedding.numpy()[0]
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
            
    def recognize_face(self, embedding):
        """Recognize face from embedding"""
        if not self.database:
            return None, 0.0
            
        max_similarity = 0.0
        recognized_person = None
        
        for person_id, stored_embeddings in self.database.items():
            for stored_embedding in stored_embeddings:
                # Calculate cosine similarity
                similarity = np.dot(embedding, stored_embedding) / (np.linalg.norm(embedding) * np.linalg.norm(stored_embedding))
                
                if similarity > max_similarity:
                    max_similarity = similarity
                    recognized_person = person_id
                    
        # Return None if similarity is below threshold
        if max_similarity < self.similarity_threshold:
            return None, max_similarity
            
        return recognized_person, max_similarity
        
    def record_attendance(self, person_id):
        """Record attendance in CSV file"""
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
        
    def record_discipline_issue(self, person_id, issue_description):
        """Record discipline issue in CSV file"""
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
    
    def start_camera(self):
        """Start the camera"""
        if self.camera is None:
            self.camera = cv2.VideoCapture(0)
            
            # If camera doesn't open, try with DirectShow backend (Windows)
            if not self.camera.isOpened():
                print("⚠️ Failed to open camera with default backend, trying DirectShow...")
                self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                
            if not self.camera.isOpened():
                print("❌ Error: Could not open camera")
                return False
                
            self.is_running = True
            self.last_face_detected_time = None
            self.recognized_students = set()
            self.already_recognized = set()
            return True
        return False
    
    def stop_camera(self):
        """Stop the camera"""
        if self.camera is not None and self.is_running:
            self.camera.release()
            self.camera = None
            self.is_running = False
            
            # Log attendance in discipline report for all recognized students
            for student_id in self.recognized_students:
                self.record_discipline_issue(student_id, "Attendance recorded by system shutdown")
            
            return True
        return False
    
    def get_frame(self):
        """Get a frame from the camera with face recognition"""
        if self.camera is None or not self.is_running:
            return None
            
        ret, frame = self.camera.read()
        if not ret:
            return None
            
        # Detect faces
        faces = self.detect_faces_yolo(frame)
        
        # Update last face detection time if faces are found
        if faces:
            self.last_face_detected_time = datetime.datetime.now()
        
        # Process each face
        for face in faces:
            bbox = face['bbox']
            x1, y1, x2, y2 = bbox
            
            # Extract embedding
            embedding = self.extract_embedding(frame, bbox)
            
            if embedding is not None:
                # Recognize face
                person_id, similarity = self.recognize_face(embedding)
                
                # Draw rectangle around face
                if person_id is not None:
                    # Add to recognized students set
                    self.recognized_students.add(person_id)
                    
                    # Check if this person was already recognized with high accuracy
                    if person_id in self.already_recognized:
                        # Gray for already recognized faces
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 150, 150), 2)
                        text = f"{person_id} (Already Registered)"
                        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
                    else:
                        # Green for newly recognized faces
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        text = f"{person_id} ({similarity:.2f})"
                        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # If similarity is above threshold, record attendance and mark as recognized
                        if similarity >= self.similarity_threshold:
                            self.record_attendance(person_id)
                            self.already_recognized.add(person_id)
                            print(f"✅ {person_id} recognized with {similarity:.2f} accuracy and marked as registered")
                else:
                    # Red for unknown faces
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    text = f"Unknown ({similarity:.2f})"
                    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Check for auto-shutdown (if faces were detected at least once)
        if self.last_face_detected_time is not None:
            time_since_last_face = (datetime.datetime.now() - self.last_face_detected_time).total_seconds()
            
            # Display countdown if no faces detected for a while
            if time_since_last_face > 5:  # Start showing countdown after 5 seconds
                remaining = self.auto_shutdown_seconds - time_since_last_face
                if remaining > 0:
                    countdown_text = f"Auto-shutdown in {int(remaining)} seconds..."
                    cv2.putText(frame, countdown_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Auto-shutdown after specified duration with no faces
            if time_since_last_face >= self.auto_shutdown_seconds:
                print(f"✅ Auto-shutdown triggered after {self.auto_shutdown_seconds} seconds with no faces detected")
                self.stop_camera()
                return None
        
        # Encode the frame in JPEG format
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()

# Initialize the face recognition system
face_system = FaceRecognitionSystem(database_path='models/face_database.pkl', model_path='yolov8n.pt')

@app.route('/')
def index():
    """Render the home page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        while face_system.is_running:
            frame = face_system.get_frame()
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                break
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    """Start the camera"""
    if face_system.start_camera():
        return jsonify({'status': 'success', 'message': 'Camera started'})
    else:
        return jsonify({'status': 'error', 'message': 'Failed to start camera'})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop the camera"""
    if face_system.stop_camera():
        return jsonify({'status': 'success', 'message': 'Camera stopped'})
    else:
        return jsonify({'status': 'error', 'message': 'Camera not running'})

@app.route('/get_attendance', methods=['GET'])
def get_attendance():
    """Get attendance data"""
    attendance_file = os.path.join('attendance', 'attendance.csv')
    if os.path.exists(attendance_file):
        df = pd.read_csv(attendance_file)
        return jsonify({'status': 'success', 'data': df.to_dict('records')})
    else:
        return jsonify({'status': 'error', 'message': 'No attendance records found'})

@app.route('/get_discipline', methods=['GET'])
def get_discipline():
    """Get discipline data"""
    discipline_file = 'discipline_report.csv'
    if os.path.exists(discipline_file):
        df = pd.read_csv(discipline_file)
        return jsonify({'status': 'success', 'data': df.to_dict('records')})
    else:
        return jsonify({'status': 'error', 'message': 'No discipline records found'})

if __name__ == '__main__':
    app.run(debug=True)