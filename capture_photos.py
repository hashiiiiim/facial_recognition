import cv2
import os
import sys

def capture_images(student_id):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Cannot open camera")
        return

    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    folder = os.path.join('dataset', student_id)
    os.makedirs(folder, exist_ok=True)

    print("[INFO] Press 'C' to capture photo, 'Q' to quit.")
    count = 0

    while True:
        ret, frame = cam.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(frame, f"Photos Captured: {count}/100", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Capture Photos (Press C to capture, Q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and len(faces) > 0 and count < 100:
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (200, 200))
                filename = os.path.join(folder, f"{count}.jpg")
                cv2.imwrite(filename, face_img)
                print(f"[INFO] Captured: {filename}")
                count += 1

        elif key == ord('q') or count >= 100:
            print("[INFO] Exiting capture...")
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python capture_photos.py <student_id>")
    else:
        capture_images(sys.argv[1])
