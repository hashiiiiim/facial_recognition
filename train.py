import os
import cv2
import numpy as np

def train_model():
    data_path = 'dataset'
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    faces = []
    labels = []
    label_map = {}

    student_folders = os.listdir(data_path)

    for label_id, student_id in enumerate(student_folders):
        student_path = os.path.join(data_path, student_id)
        label_map[label_id] = student_id

        for image_name in os.listdir(student_path):
            img_path = os.path.join(student_path, image_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            faces.append(img)
            labels.append(label_id)

    if not faces:
        print("[ERROR] No face data found.")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save('trainer.yml')

    # Save label mapping
    with open("labels.txt", "w") as f:
        for label_id, student_id in label_map.items():
            f.write(f"{label_id}:{student_id}\n")

    print("[INFO] Training complete. Model saved as 'trainer.yml'")

if __name__ == "__main__":
    train_model()
