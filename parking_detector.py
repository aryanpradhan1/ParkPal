from ultralytics import YOLO
import cv2

# Define parking spots (you'll customize these)
PARKING_SPOTS = [
    {"id": 1, "coords": (50, 100, 100, 150), "status": "empty"},
    {"id": 2, "coords": (170, 100, 100, 150), "status": "empty"},
    {"id": 3, "coords": (290, 100, 100, 150), "status": "empty"},
]

def check_overlap(car_box, spot_coords):
    """Check if car overlaps with parking spot"""
    x1, y1, w1, h1 = car_box
    x2, y2, w2, h2 = spot_coords
    
    # Intersection area
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0
    
    intersection = (x_right - x_left) * (y_bottom - y_top)
    spot_area = w2 * h2
    
    return intersection / spot_area

# Load model
model = YOLO('yolov8n.pt')

# Open video/camera
cap = cv2.VideoCapture(0)  # or 'test_video.mp4'

print("Running... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect cars
    results = model(frame, classes=[2, 7], verbose=False)
    
    # Reset all spots to empty
    for spot in PARKING_SPOTS:
        spot["status"] = "empty"
    
    # Check each car
    for detection in results[0].boxes:
        x1, y1, x2, y2 = detection.xyxy[0].cpu().numpy()
        car_box = (int(x1), int(y1), int(x2-x1), int(y2-y1))
        
        # Check which spot this car is in
        for spot in PARKING_SPOTS:
            overlap = check_overlap(car_box, spot["coords"])
            if overlap > 0.5:  # 50% overlap = occupied
                spot["status"] = "occupied"
    
    # Draw parking spots
    for spot in PARKING_SPOTS:
        x, y, w, h = spot["coords"]
        color = (0, 0, 255) if spot["status"] == "occupied" else (0, 255, 0)
        
        # Rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        # Label
        label = f"#{spot['id']}: {spot['status'].upper()}"
        cv2.putText(frame, label, (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Stats
    occupied = sum(1 for s in PARKING_SPOTS if s["status"] == "occupied")
    total = len(PARKING_SPOTS)
    
    cv2.putText(frame, f"Available: {total-occupied}/{total}", 
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    
    # Display
    cv2.imshow('Parking Lot Monitor', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
