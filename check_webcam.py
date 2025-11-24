import cv2
import time

def check_webcam():
    print("Attempting to open webcam (index 0)...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Please check if it is connected and not used by another application.")
        return

    print("Webcam opened successfully.")
    print("Reading 10 frames...")
    
    for i in range(10):
        ret, frame = cap.read()
        if not ret:
            print(f"ERROR: Failed to read frame {i+1}")
            break
        print(f"Frame {i+1} read successfully. Shape: {frame.shape}")
        cv2.imshow("Webcam Check", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(0.1)
        
    cv2.destroyAllWindows()
    cap.release()
    print("Webcam check complete.")

if __name__ == "__main__":
    check_webcam()
