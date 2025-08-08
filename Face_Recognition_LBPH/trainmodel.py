import cv2
import os
import numpy as np

dataset_path = "dataset"
labels = []
faces = []
label_dict = {}  # name -> label
label_id = 0

for person_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_path):
        continue

    if person_name not in label_dict:
        label_dict[person_name] = label_id
        label_id += 1

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        faces.append(img)
        labels.append(label_dict[person_name])

# Train the recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

recognizer.save("face_model.yml")

# Save label map
with open("labels.txt", "w") as f:
    for name, id_ in label_dict.items():
        f.write(f"{id_},{name}\n")

print("Model trained and saved.")
