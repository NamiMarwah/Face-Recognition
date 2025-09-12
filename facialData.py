import cv2
import numpy as np

# Initialize webcam using default device index (0)
camera_feed = cv2.VideoCapture(0)

# Load Haar Cascade model to detect frontal faces
face_detector = cv2.CascadeClassifier("haarcascade_frontalface_alt.xml")

# Directory to save captured faces
save_directory = "./face_dataset/"

# Buffer to store face images
collected_faces = []

# Counter to control sampling rate
frame_counter = 0

# Ask for user's name to label their dataset
user_name = input("Enter the name of the person: ")

# Continuously capture frames from webcam
while True:
    success, video_frame = camera_feed.read()  # Get a single frame (success = True/False)

    # If frame not captured properly, skip to next iteration
    if not success:
        continue

    # Convert the frame to grayscale for detection (Haar Cascades work on grayscale)
    grayscale_frame = cv2.cvtColor(video_frame, cv2.COLOR_BGR2GRAY)

    # Detect faces — returns a list of rectangles (x, y, width, height)
    faces_found = face_detector.detectMultiScale(
        grayscale_frame,               # grayscale input image
        scaleFactor=1.3,               # how much the image size is reduced at each image scale
        minNeighbors=5                 # how many neighbors each rectangle should have to retain it
    )

    # If no faces were found, skip this frame
    if len(faces_found) == 0:
        continue

    # Sort faces by area (w * h) so we prioritize the largest/best face
    faces_found = sorted(faces_found, key=lambda rect: rect[2] * rect[3], reverse=True)

    # Increment our frame counter
    frame_counter += 1

    # Process only the most prominent (largest) face
    for (x, y, w, h) in faces_found[:1]:
        # Offset to include a small border around the face when cropping
        margin = 5

        # Crop the region of interest from the color frame
        face_roi = video_frame[y - margin: y + h + margin, x - margin: x + w + margin]

        # Resize the cropped face image to 100x100 pixels for uniformity
        resized_face = cv2.resize(face_roi, (100, 100))

        # Save only every 10th frame (to avoid capturing too many similar frames)
        if frame_counter % 10 == 0:
            collected_faces.append(resized_face)
            print(f"Saved faces: {len(collected_faces)}")

        # Display the cropped face in a pop-up window
        cv2.imshow("Face Preview", resized_face)

        # Draw a rectangle around the detected face in the main video feed
        cv2.rectangle(video_frame, (x, y), (x + w, y + h), (0, 255, 0), thickness=2)

    # Show the full webcam feed with detection box
    cv2.imshow("Live Webcam Feed", video_frame)

    # Exit when user presses 'q'
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# Convert the list of face images into a NumPy array
collected_faces = np.array(collected_faces)

# Flatten each face image (100x100x3) into a single row of pixel values
collected_faces = collected_faces.reshape((collected_faces.shape[0], -1))

# Print out shape of the dataset: (number_of_images, pixels_per_image)
print("Final face data shape:", collected_faces.shape)

# Save the NumPy array into a file, named after the person
np.save(save_directory + user_name, collected_faces)
print("✅ Dataset saved to:", save_directory + user_name + ".npy")

# Release the webcam resource and close all OpenCV windows
camera_feed.release()
cv2.destroyAllWindows()
