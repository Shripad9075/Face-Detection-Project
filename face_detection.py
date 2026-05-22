import cv2

# Load Face Detection Model
face_cap = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open Webcam
video = cv2.VideoCapture(0)

while True:

    # Read Camera Frame
    ret, frame = video.read()

    # Convert to Gray Scale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect Faces
    faces = face_cap.detectMultiScale(gray, 1.1, 4)

    # Draw Rectangle Around Face
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

    # Show Output
    cv2.imshow("Face Detection", frame)

    # Press Q to Exit
    if cv2.waitKey(1) == ord('q'):
        break

# Release Camera
video.release()
cv2.destroyAllWindows()