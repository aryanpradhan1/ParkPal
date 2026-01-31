from ultralytics import YOLO
import cv2

print("Loading YOLO model...")
model = YOLO('yolov8n.pt')  # Downloads automatically first time
print("Model loaded!")

# Test with webcam
print("Opening webcam... Press 'q' to quit")
cap = cv2.VideoCapture('lotvideo.mp4')  # 0 = default webcam

while True:
    ret, frame = cap.read()
    if not ret:
        print("Cannot read from webcam")
        break
    
    # Detect cars (class 2 = car, class 7 = truck)
    results = model(frame, classes=[2, 7], verbose=False)
    
    # Draw detections
    annotated_frame = results[0].plot()
    
    # Show
    cv2.imshow('Car Detection Test', annotated_frame)
    
    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
