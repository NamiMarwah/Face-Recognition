import numpy as np
import cv2
import os


def compute_euclidean_distance(face1, face2):
    """
    Calculates the 'distance' between two face vectors using Euclidean formula.
    This tells us how similar or different two faces are.
    """
    return np.sqrt(np.sum((face1 - face2) ** 2))


def knn_classifier(training_data, input_face, k=5):
    """
    Custom KNN implementation to predict who the input face belongs to,
    by comparing with already saved face data.
    """

    # Store distances and their corresponding labels
    distances = []

    for i in range(training_data.shape[0]):
        # Split each row in the dataset: features vs label
        known_face_vector = training_data[i, :-1]  # all pixels except the label
        label = training_data[i, -1]               # the last value (person's class)

        # Compare input face to known face
        diff = compute_euclidean_distance(input_face, known_face_vector)
        distances.append([diff, label])

    # Sort by distance (smallest = closest match) and take top K
    sorted_neighbors = sorted(distances, key=lambda x: x[0])[:k]

    # Extract only the labels from these k nearest neighbors
    neighbors_labels = np.array(sorted_neighbors)[:, -1]

    # Count how many times each label appears in the top K
    unique_labels, counts = np.unique(neighbors_labels, return_counts=True)

    # Pick the label with the highest count (majority voting)
    predicted_label = unique_labels[np.argmax(counts)]

    return predicted_label

# ------------------------- FACE DATA LOADING -------------------------

# Start webcam
camera = cv2.VideoCapture(0)

# Load the HaarCascade for frontal face detection
detector = cv2.CascadeClassifier("haarcascade_frontalface_alt.xml")

# Path to folder containing saved face .npy files
data_directory = "./face_dataset/"

# Containers for loading data
image_vectors = []
image_labels = []
class_index = 0
name_mapping = {}

# Loop through all .npy files in dataset
for filename in os.listdir(data_directory):
    if filename.endswith('.npy'):
        name_mapping[class_index] = filename[:-4]  # Strip ".npy" to get name
        data = np.load(os.path.join(data_directory, filename))

        image_vectors.append(data)

        # Create label array (e.g., [0, 0, 0,...] if class_id is 0)
        label_array = class_index * np.ones((data.shape[0],))
        image_labels.append(label_array)

        class_index += 1

# Combine all people’s face data into one big array
all_faces = np.concatenate(image_vectors, axis=0)  # shape: (num_samples, 100x100x3)
all_labels = np.concatenate(image_labels, axis=0).reshape((-1, 1))  # shape: (num_samples, 1)

# Display shape info
print("Labels shape:", all_labels.shape)
print("Face data shape:", all_faces.shape)

# Combine data and labels side-by-side: Final training dataset
training_dataset = np.concatenate((all_faces, all_labels), axis=1)  # shape: (num_samples, num_features + 1)
print("Training dataset shape:", training_dataset.shape)

# ------------------------- LIVE FACE RECOGNITION -------------------------

# Font for label on video frame
font_style = cv2.FONT_HERSHEY_SIMPLEX

while True:
    ret, frame = camera.read()  # Grab current frame from webcam

    if not ret:
        continue  # If frame not read properly, skip iteration

    # Convert image to grayscale for face detection
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect all visible faces in the frame
    detected_faces = detector.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    # Loop through each detected face
    for (x, y, w, h) in detected_faces:

        # Crop the region around the detected face from color frame
        padding = 5
        face_region = frame[y - padding: y + h + padding, x - padding: x + w + padding]

        # Resize cropped face to 100x100 for model consistency
        standardized_face = cv2.resize(face_region, (100, 100))

        # Flatten the image to 1D array
        flat_face = standardized_face.flatten()

        # Use KNN to predict who the face belongs to
        predicted_id = knn_classifier(training_dataset, flat_face)

        # Retrieve the name from mapping dictionary
        predicted_name = name_mapping[int(predicted_id)]

        # Display name label and rectangle on video frame
        cv2.putText(frame, predicted_name, (x, y - 10), font_style, 1, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)

    # Show webcam output with labeled faces
    cv2.imshow("Face Recognition Feed", frame)

    # Exit when 'q' key is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# Cleanup: Close camera and destroy windows
camera.release()
cv2.destroyAllWindows()
