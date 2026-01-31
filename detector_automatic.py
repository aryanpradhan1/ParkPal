from ultralytics import YOLO
import cv2
import numpy as np

class ParkingLotDetector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        print("Loading YOLO model...")
        print("Model loaded!")
    
    def detect_parking_lines(self, frame):
        """Detect parking lot lines using edge detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Edge detection
        edges = cv2.Canny(enhanced, 30, 100)
        
        # Morphological operations to connect broken lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        return edges
    
    def extract_parking_spots(self, edges, frame):
        """Extract parking spots from detected lines using contours"""
        # Find contours (potential parking spots)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        spots = []
        height, width = frame.shape[:2]
        min_area = (width * height) / 2000  # Minimum spot size
        max_area = (width * height) / 50   # Maximum spot size
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by size
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)
                # Filter by aspect ratio (parking spots are roughly rectangular)
                aspect_ratio = float(w) / h if h > 0 else 0
                
                if 0.5 < aspect_ratio < 3:
                    spots.append({
                        'x': x,
                        'y': y,
                        'w': w,
                        'h': h,
                        'status': 'empty'
                    })
        
        return spots
    
    def is_spot_occupied(self, spot, car_positions, threshold=0.3):
        """Check if a parking spot is occupied by a car"""
        spot_area = spot['w'] * spot['h']
        
        for car_x1, car_y1, car_x2, car_y2 in car_positions:
            # Calculate intersection
            inter_x1 = max(spot['x'], car_x1)
            inter_y1 = max(spot['y'], car_y1)
            inter_x2 = min(spot['x'] + spot['w'], car_x2)
            inter_y2 = min(spot['y'] + spot['h'], car_y2)
            
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                overlap_ratio = intersection / spot_area
                
                # If significant overlap, spot is occupied
                if overlap_ratio > threshold:
                    return True
        
        return False
    
    def detect_cars(self, frame):
        """Detect cars in the frame"""
        results = self.model(frame, classes=[2, 7], verbose=False)
        car_positions = []
        
        for detection in results[0].boxes:
            x1, y1, x2, y2 = detection.xyxy[0].cpu().numpy()
            car_positions.append((x1, y1, x2, y2))
        
        return car_positions, results
    
    def process_frame(self, frame):
        """Process a single frame and detect parking status"""
        # Detect cars
        car_positions, results = self.detect_cars(frame)
        
        # Detect parking lines
        edges = self.detect_parking_lines(frame)
        
        # Extract parking spots
        spots = self.extract_parking_spots(edges, frame)
        
        # Check occupancy for each spot
        occupied_count = 0
        for spot in spots:
            spot['status'] = 'occupied' if self.is_spot_occupied(spot, car_positions) else 'empty'
            if spot['status'] == 'occupied':
                occupied_count += 1
        
        return frame, spots, car_positions, results, occupied_count
    
    def draw_results(self, frame, spots, results, occupied_count, total_count):
        """Draw detected spots and cars on the frame"""
        # Draw car detections
        annotated_frame = results[0].plot()
        
        # Draw parking spots
        for spot in spots:
            x, y, w, h = spot['x'], spot['y'], spot['w'], spot['h']
            color = (0, 0, 255) if spot['status'] == 'occupied' else (0, 255, 0)
            
            # Draw rectangle
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw label
            label = spot['status'].upper()[0]  # O for occupied, E for empty
            cv2.putText(annotated_frame, label, (x + 5, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw statistics
        if total_count > 0:
            empty_count = total_count - occupied_count
            occupancy_rate = (occupied_count / total_count) * 100
            
            cv2.putText(annotated_frame, f'Empty: {empty_count}/{total_count}', 
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(annotated_frame, f'Occupancy: {occupancy_rate:.1f}%', 
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        return annotated_frame

def main():
    detector = ParkingLotDetector()
    
    # Open video
    cap = cv2.VideoCapture('lotvideo.mp4')  # Change to 0 for webcam
    
    if not cap.isOpened():
        print("Error: Cannot open video file. Try 0 for webcam or check lotvideo.mp4 exists")
        return
    
    print("Processing... Press 'q' to quit, 's' to save frame")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or cannot read frame")
            break
        
        # Resize for faster processing (optional)
        frame = cv2.resize(frame, (1280, 720))
        
        # Process frame
        frame, spots, car_positions, results, occupied_count = detector.process_frame(frame)
        
        # Draw results
        output_frame = detector.draw_results(frame, spots, results, occupied_count, len(spots))
        
        # Show
        cv2.imshow('Automatic Parking Detection', output_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('parking_detection_frame.jpg', output_frame)
            print("Frame saved as parking_detection_frame.jpg")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Done!")

if __name__ == '__main__':
    main()
