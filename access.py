import cv2

# Create a VideoCapture object for the default camera
cap = cv2.VideoCapture(1) 

# Check if the camera was opened successfully
if not cap.isOpened():
    print("Error: Could not open camera.")
else:
    print("Camera opened successfully.")
    # You can now proceed to read frames from the camera
    # For example, to read a single frame:
    # ret, frame = cap.read()
    # if ret:
    #     cv2.imshow("Camera Feed", frame)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()
    # cap.release()