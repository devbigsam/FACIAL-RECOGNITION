import cv2
import os

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load recognizer
if not os.path.exists('trainer.yml'):
    print("No trained model found. Please train first.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer.yml')

# Load labels
labels = {}
with open('labels.txt', 'r') as f:
    for line in f:
        id, user = line.strip().split(':')
        labels[int(id)] = user

def unlock():
    cap = cv2.VideoCapture(0)
    print("Press 'u' to unlock, 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            # Predict
            id, confidence = recognizer.predict(face)

            if confidence < 100:  # Lower confidence means better match
                user = labels.get(id, "Unknown")
                cv2.putText(frame, f"{user} ({confidence:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow('Unlock', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('u') and len(faces) > 0:
            id, confidence = recognizer.predict(face)
            if confidence < 50:  # Threshold
                user = labels.get(id, "Unknown")
                print(f"Welcome, {user}! Unlocked.")
                break
            else:
                print("Face not recognized. Access denied.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    unlock()
