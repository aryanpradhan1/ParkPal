import cv2

spots = []
current_rect = None
drawing = False

def mouse_callback(event, x, y, flags, param):
    global current_rect, drawing, spots
    
    if event == cv2.EVENT_LBUTTONDOWN:
        current_rect = {"start": (x, y), "end": (x, y)}
        drawing = True
    
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current_rect["end"] = (x, y)
    
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, y1 = current_rect["start"]
        x2, y2 = current_rect["end"]
        
        # Calculate coords
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        w, h = x_max - x_min, y_max - y_min
        
        spots.append({
            "id": len(spots) + 1,
            "coords": (x_min, y_min, w, h),
            "status": "empty"
        })
        
        print(f"✓ Spot {len(spots)} added")
        current_rect = None

# Load first frame
cap = cv2.VideoCapture(0)  # or 'test_video.mp4'
ret, frame = cap.read()
cap.release()

if not ret:
    print("Cannot read video!")
    exit()

cv2.namedWindow('Click and drag to draw parking spots')
cv2.setMouseCallback('Click and drag to draw parking spots', mouse_callback)

print("\n=== PARKING SPOT SELECTOR ===")
print("1. Click and drag to draw rectangles")
print("2. Press 's' to save and print spots")
print("3. Press 'r' to reset")
print("4. Press 'q' to quit\n")

while True:
    display = frame.copy()
    
    # Draw saved spots
    for spot in spots:
        x, y, w, h = spot["coords"]
        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(display, f"#{spot['id']}", (x+5, y+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw current rectangle being drawn
    if current_rect and drawing:
        x1, y1 = current_rect["start"]
        x2, y2 = current_rect["end"]
        cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)
    
    cv2.imshow('Click and drag to draw parking spots', display)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        print("\n=== COPY THIS TO YOUR CODE ===")
        print("PARKING_SPOTS = [")
        for spot in spots:
            print(f"    {spot},")
        print("]")
        print("==============================\n")
    elif key == ord('r'):
        spots = []
        print("Reset!")

cv2.destroyAllWindows()
