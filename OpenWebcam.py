import cv2  # Import the OpenCV library, which provides functions for image and video processing.

# Open the default webcam (index 0 refers to the default camera, usually the built-in webcam).
cap = cv2.VideoCapture(0)

# Infinite loop to keep capturing frames from the webcam.
while True:
    # Read a frame from the webcam.
    # 'ret' is a boolean that returns True if the frame is captured successfully.
    # 'frame' is the actual image/frame captured by the webcam.
    ret, frame = cap.read()
    
    # If 'ret' is False, it means the frame wasn't captured correctly, so skip this loop iteration.
    if ret == False:
        continue

    # Display the captured frame in a window titled "video frame".
    cv2.imshow("video frame", frame)

    # Wait for 1 millisecond for a key press and store the key value in 'key_pressed'.
    # The & 0xFF operation ensures compatibility across different platforms (like Windows).
    key_pressed = cv2.waitKey(1) & 0xFF
    
    # If the 'q' key is pressed (its ASCII value is obtained using ord('q')),
    # the loop breaks, and the webcam capture stops.
    if key_pressed == ord('q'):
        break

# Release the webcam resource after the loop ends (this is important to free up the webcam).
cap.release()

# Close all OpenCV windows that were opened during the program's execution.
cv2.destroyAllWindows()
