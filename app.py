from flask import Flask, render_template, Response, request, jsonify
import cv2
import os
import threading
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Initialize camera
camera = cv2.VideoCapture(0)
lock = threading.Lock()

# Face detection classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Global variables
capture_mode = False
current_student_id = None
capture_count = 0
capture_limit = 100
recognition_active = False
recognizer = cv2.face.LBPHFaceRecognizer_create()
labels = {}

def load_labels():
    global labels
    labels = {}
    if os.path.exists('labels.txt'):
        with open('labels.txt', 'r') as f:
            for line in f.readlines():
                if ':' in line:
                    label_id, student_id = line.strip().split(':')
                    labels[int(label_id)] = student_id

def gen_frames():
    global capture_mode, current_student_id, capture_count, recognition_active, recognizer, labels
    
    while True:
        with lock:
            success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        # Face capture mode
        if capture_mode and current_student_id is not None:
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                save_dir = os.path.join('dataset', current_student_id)
                os.makedirs(save_dir, exist_ok=True)
                img_path = os.path.join(save_dir, f"{capture_count}.jpg")
                face_img = cv2.resize(face_img, (200, 200))
                cv2.imwrite(img_path, face_img)

                capture_count += 1
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Capturing {capture_count}/{capture_limit}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                if capture_count >= capture_limit:
                    stop_capture()
                    break
        
        # Recognition mode
        elif recognition_active:
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (200, 200))
                
                label_id, confidence = recognizer.predict(face_img)
                student_id = labels.get(label_id, "Unknown")
                
                color = (0, 255, 0) if confidence < 70 else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{student_id} ({int(confidence)})", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Just face detection
        else:
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

def stop_capture():
    global capture_mode, current_student_id, capture_count
    capture_mode = False
    current_student_id = None
    capture_count = 0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/recognize_feed')
def recognize_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_capture', methods=['POST'])
def start_capture():
    global capture_mode, current_student_id, capture_count
    data = request.json
    student_id = data.get('student_id')
    
    if not student_id:
        return jsonify({"status": "error", "message": "No student ID provided"}), 400
    
    os.makedirs('dataset', exist_ok=True)
    
    capture_mode = True
    current_student_id = student_id
    capture_count = 0
    
    return jsonify({
        "status": "success", 
        "message": f"Started capturing photos for {student_id}",
        "count": capture_count,
        "limit": capture_limit
    })

@app.route('/stop_capture', methods=['POST'])
def stop_capture_endpoint():
    stop_capture()
    return jsonify({"status": "success", "message": "Capture stopped"})

@app.route('/get_capture_status', methods=['GET'])
def get_capture_status():
    return jsonify({
        "status": "success",
        "count": capture_count,
        "limit": capture_limit,
        "capturing": capture_mode
    })

@app.route('/train', methods=['POST'])
def train():
    global recognizer, labels
    try:
        data_path = 'dataset'
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces = []
        labels_list = []
        label_map = {}

        if not os.path.exists(data_path):
            return jsonify({"status": "error", "message": "Dataset directory not found"}), 400

        student_folders = os.listdir(data_path)
        if not student_folders:
            return jsonify({"status": "error", "message": "No dataset found to train."}), 400

        for label_id, student_id in enumerate(student_folders):
            student_path = os.path.join(data_path, student_id)
            label_map[label_id] = student_id

            for image_name in os.listdir(student_path):
                img_path = os.path.join(student_path, image_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                faces.append(img)
                labels_list.append(label_id)

        if not faces:
            return jsonify({"status": "error", "message": "No face images found."}), 400

        recognizer.train(faces, np.array(labels_list))
        recognizer.save('trainer.yml')

        with open("labels.txt", "w") as f:
            for label_id, student_id in label_map.items():
                f.write(f"{label_id}:{student_id}\n")

        load_labels()  # Reload labels after training
        return jsonify({"status": "success", "message": "Training completed."})
    
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/start_recognition', methods=['POST'])
def start_recognition():
    global recognition_active, recognizer
    try:
        if not os.path.exists('trainer.yml'):
            return jsonify({"status": "error", "message": "Model not trained yet"}), 400
        
        recognizer.read('trainer.yml')
        load_labels()
        recognition_active = True
        return jsonify({"status": "success", "message": "Recognition started"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/stop_recognition', methods=['POST'])
def stop_recognition():
    global recognition_active
    recognition_active = False
    return jsonify({"status": "success", "message": "Recognition stopped"})

@app.route('/get_students', methods=['GET'])
def get_students():
    if not os.path.exists('dataset'):
        return jsonify({"status": "error", "message": "Dataset not found", "students": []})
    
    students = os.listdir('dataset')
    return jsonify({
        "status": "success",
        "students": students,
        "count": len(students)
    })

if __name__ == '__main__':
    os.makedirs('dataset', exist_ok=True)
    load_labels()
    app.run(debug=True, host='0.0.0.0')