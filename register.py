import cv2
import os
import time

# Create dataset folder if not exists
if not os.path.exists('dataset'):
    os.makedirs('dataset')

# Load Haar cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

def draw_progress_bar(frame, progress):
    bar_width = 300
    bar_height = 20
    x, y = 50, frame.shape[0] - 50
    cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), (255, 255, 255), 2)
    cv2.rectangle(frame, (x, y), (x + int(bar_width * progress / 100), y + bar_height), (0, 255, 0), -1)
    cv2.putText(frame, f"{progress}%", (x + bar_width + 10, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def capture_faces(user_id):
    cap = cv2.VideoCapture(0)
    user_folder = f'dataset/user_{user_id}'
    if not os.path.exists(user_folder):
        os.makedirs(user_folder)

    # Steps
    steps = [
        "Look straight at the camera",
        "Slowly turn your head to the left",
        "Slowly turn your head to the right",
        "Blink your eyes"
    ]
    captured = [False] * 4
    progress = 0
    step = 0
    blink_start = None
    last_capture = time.time()

    cv2.namedWindow('Facial ID', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Facial ID', 640, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip horizontally to correct mirror effect
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]
        center_x = w // 2

        face_detected = False
        blink = False
        face_x = center_x

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) > 0:
            face_detected = True
            x, y, w_face, h_face = faces[0]
            face_x = x + w_face // 2

            # Detect eyes in face ROI
            roi_gray = gray[y:y+h_face, x:x+w_face]
            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
            if len(eyes) < 2:
                if blink_start is None:
                    blink_start = time.time()
                elif time.time() - blink_start > 0.5:
                    blink = True
            else:
                blink_start = None

            # Draw oval guide
            center = (face_x, y + h_face // 2)
            axes = (w_face // 2, int(h_face * 0.7))

        # Instructions
        cv2.putText(frame, "Facial ID Registration", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if step < 4:
            cv2.putText(frame, steps[step], (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Check steps
        if step == 0 and face_detected:
            if not captured[0]:
                captured[0] = True
                progress += 25
                step += 1
                # Capture face ROI
                roi_gray = gray[y:y+h_face, x:x+w_face]
                cv2.imwrite(f'{user_folder}/face_front.jpg', roi_gray)
        elif step == 1 and face_x < center_x - 100:
            if not captured[1]:
                captured[1] = True
                progress += 25
                step += 1
                roi_gray = gray[y:y+h_face, x:x+w_face]
                cv2.imwrite(f'{user_folder}/face_left.jpg', roi_gray)
        elif step == 2 and face_x > center_x + 100:
            if not captured[2]:
                captured[2] = True
                progress += 25
                step += 1
                roi_gray = gray[y:y+h_face, x:x+w_face]
                cv2.imwrite(f'{user_folder}/face_right.jpg', roi_gray)
        elif step == 3 and blink:
            if not captured[3]:
                captured[3] = True
                progress += 25
                step += 1
                roi_gray = gray[y:y+h_face, x:x+w_face]
                cv2.imwrite(f'{user_folder}/face_blink.jpg', roi_gray)

        # Progress bar
        draw_progress_bar(frame, progress)

        cv2.imshow('Facial ID', frame)

        if progress >= 100:
            cv2.putText(frame, "Registration Complete!", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Facial ID', frame)
            cv2.waitKey(2000)
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    user_id = input("Enter user ID: ")
    capture_faces(user_id)
