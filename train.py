import cv2
import os
import numpy as np

# Function to get images and labels
def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    faces = []
    labels = []
    label_dict = {}
    label_id = 0

    for image_path in image_paths:
        # Extract user id from folder name
        user_folder = os.path.basename(os.path.dirname(image_path))
        if user_folder not in label_dict:
            label_dict[user_folder] = label_id
            label_id += 1

        label = label_dict[user_folder]

        # Read image
        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces.append(gray)
        labels.append(label)

    return faces, labels, label_dict

# Train the recognizer
def train_recognizer():
    faces, labels, label_dict = get_images_and_labels('dataset')

    if len(faces) == 0:
        print("No faces found in dataset. Please register first.")
        return

    # Create LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # Train
    recognizer.train(faces, np.array(labels))

    # Save the model
    recognizer.save('trainer.yml')

    # Save label dict
    with open('labels.txt', 'w') as f:
        for user, id in label_dict.items():
            f.write(f"{id}:{user}\n")

    print("Training completed. Model saved.")

if __name__ == "__main__":
    train_recognizer()
