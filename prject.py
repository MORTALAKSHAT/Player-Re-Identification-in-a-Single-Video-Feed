import cv2
import numpy as np
# You will need to install ultralytics: pip install ultralytics
from ultralytics import YOLO
# You might need scipy for distance calculations or other utilities
# from scipy.optimize import linear_sum_assignment # For more advanced matching

# --- Configuration ---
# IMPORTANT: Replace with the actual path to your downloaded YOLOv8 model
MODEL_PATH = "best.pt"
# IMPORTANT: Replace with the actual path to your video file
VIDEO_PATH = "tacticam.mp4"

# Thresholds
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for a detection to be considered
IOU_THRESHOLD = 0.5         # Intersection Over Union threshold for tracking
REID_THRESHOLD = 0.7        # Similarity threshold for re-identifying lost players (conceptual)
MAX_LOST_FRAMES = 30        # How many frames a player can be "lost" before being dropped

# --- Player Tracking and Re-identification Logic ---

class PlayerTrack:
    """
    Represents a single player's track over time.
    """
    next_id = 0 # Class-level variable to assign unique IDs

    def __init__(self, bbox, frame_id, features=None):
        self.track_id = PlayerTrack.next_id
        PlayerTrack.next_id += 1
        self.bboxes = [bbox]        # List of bounding boxes for this track
        self.features = [features]  # List of features for this track (e.g., appearance embeddings)
        self.last_seen_frame = frame_id
        self.active = True
        self.color = (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))

    def update(self, bbox, frame_id, features=None):
        """Updates the track with a new detection."""
        self.bboxes.append(bbox)
        if features is not None:
            self.features.append(features)
            # Keep a limited history of features to avoid memory issues
            if len(self.features) > 10:
                self.features.pop(0)
        self.last_seen_frame = frame_id
        self.active = True

    def get_current_bbox(self):
        """Returns the most recent bounding box."""
        return self.bboxes[-1]

    def get_average_features(self):
        """
        Calculates the average features for re-identification.
        In a real scenario, you might use the latest feature or a more sophisticated
        aggregation.
        """
        if not self.features or self.features[0] is None:
            return None
        return np.mean(self.features, axis=0)

def calculate_iou(box1, box2):
    """
    Calculates the Intersection Over Union (IoU) of two bounding boxes.
    Boxes are in format [x1, y1, x2, y2].
    """
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    inter_width = max(0, x2_inter - x1_inter)
    inter_height = max(0, y2_inter - y1_inter)
    intersection_area = inter_width * inter_height

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - intersection_area

    if union_area == 0:
        return 0
    return intersection_area / union_area

def extract_appearance_features(image, bbox):
    """
    Conceptual function to extract appearance features from a player's bounding box.
    In a real application, this would involve:
    1. Cropping the player region from the image using the bbox.
    2. Resizing the crop to a fixed size.
    3. Passing the crop through a pre-trained re-identification model (e.g., a CNN trained for person re-id)
    to get a feature vector (embedding).

    For this example, we'll return a placeholder (e.g., a simple color histogram or None).
    You would replace this with actual feature extraction.
    """
    x1, y1, x2, y2 = map(int, bbox)
    player_crop = image[y1:y2, x1:x2]
    if player_crop.shape[0] == 0 or player_crop.shape[1] == 0:
        return None # Handle empty crops

    # Placeholder: A very simple "feature" - average color
    # In reality, this would be a deep learning embedding.
    return np.mean(player_crop, axis=(0, 1)) # Returns a 3-element array (B, G, R)

def cosine_similarity(features1, features2):
    """Calculates cosine similarity between two feature vectors."""
    if features1 is None or features2 is None:
        return 0.0
    features1 = features1.flatten()
    features2 = features2.flatten()
    dot_product = np.dot(features1, features2)
    norm_a = np.linalg.norm(features1)
    norm_b = np.linalg.norm(features2)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def main():
    """
    Main function to run the player detection, tracking, and re-identification.
    """
    try:
        # Load the YOLO model
        # Ensure you have the correct model for player and ball detection
        model = YOLO(MODEL_PATH)
        print(f"YOLO model loaded from: {MODEL_PATH}")

        # Open the video file
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            print(f"Error: Could not open video file {VIDEO_PATH}")
            return

        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video loaded: {VIDEO_PATH} ({frame_width}x{frame_height} @ {fps} FPS, {total_frames} frames)")

        # Initialize lists for active and lost tracks
        active_tracks = []
        lost_tracks = []
        frame_id = 0

        # Create a window to display the output
        cv2.namedWindow("Player Re-Identification", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Player Re-Identification", 1280, 720) # Adjust window size

        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video stream or error.")
                break

            frame_id += 1
            # print(f"Processing frame {frame_id}/{total_frames}")

            # 1. Perform Object Detection
            # The 'results' object will contain bounding boxes, confidence scores, and class IDs
            # Assuming class 0 is 'player' based on the model's training.
            # You might need to inspect model.names to confirm class IDs.
            results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False) # verbose=False to suppress output per frame

            current_detections = [] # Store [bbox, confidence, features] for current frame
            for r in results:
                for box in r.boxes:
                    bbox_xyxy = box.xyxy[0].cpu().numpy() # [x1, y1, x2, y2]
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())

                    # Assuming class_id 0 is 'player'
                    if class_id == 0: # Only consider player detections
                        # Extract features for the current detection
                        features = extract_appearance_features(frame, bbox_xyxy)
                        current_detections.append({
                            'bbox': bbox_xyxy,
                            'confidence': confidence,
                            'features': features,
                            'matched': False # To keep track of matched detections
                        })

            # 2. Track Management and Association
            # Attempt to associate current detections with active tracks
            matched_active_track_indices = []
            matched_detection_indices = []

            for i, track in enumerate(active_tracks):
                best_iou = 0
                best_detection_idx = -1
                for j, det in enumerate(current_detections):
                    if not det['matched']: # Only consider unmatched detections
                        iou = calculate_iou(track.get_current_bbox(), det['bbox'])
                        if iou > best_iou and iou >= IOU_THRESHOLD:
                            best_iou = iou
                            best_detection_idx = j

                if best_detection_idx != -1:
                    # Update existing track
                    active_tracks[i].update(
                        current_detections[best_detection_idx]['bbox'],
                        frame_id,
                        current_detections[best_detection_idx]['features']
                    )
                    current_detections[best_detection_idx]['matched'] = True
                    matched_active_track_indices.append(i)
                    matched_detection_indices.append(best_detection_idx)

            # Move unmatched active tracks to lost_tracks
            new_active_tracks = []
            for i, track in enumerate(active_tracks):
                if i not in matched_active_track_indices:
                    track.active = False
                    lost_tracks.append(track)
                else:
                    new_active_tracks.append(track)
            active_tracks = new_active_tracks

            # 3. Re-identification for Lost Tracks and New Players
            unmatched_detections = [det for det in current_detections if not det['matched']]

            # Try to re-identify lost players with unmatched detections
            new_lost_tracks = []
            for i, lost_track in enumerate(lost_tracks):
                best_similarity = -1
                best_detection_idx = -1
                avg_lost_features = lost_track.get_average_features()

                if avg_lost_features is not None:
                    for j, det in enumerate(unmatched_detections):
                        if not det['matched']:
                            current_features = det['features']
                            similarity = cosine_similarity(avg_lost_features, current_features)
                            if similarity > best_similarity and similarity >= REID_THRESHOLD:
                                best_similarity = similarity
                                best_detection_idx = j

                if best_detection_idx != -1:
                    # Re-identified! Bring back to active tracks
                    lost_track.update(
                        unmatched_detections[best_detection_idx]['bbox'],
                        frame_id,
                        unmatched_detections[best_detection_idx]['features']
                    )
                    active_tracks.append(lost_track)
                    unmatched_detections[best_detection_idx]['matched'] = True
                else:
                    # Keep in lost_tracks if not re-identified, but check if too old
                    if frame_id - lost_track.last_seen_frame <= MAX_LOST_FRAMES:
                        new_lost_tracks.append(lost_track)
            lost_tracks = new_lost_tracks

            # Create new tracks for remaining unmatched detections
            for det in unmatched_detections:
                if not det['matched']:
                    new_track = PlayerTrack(det['bbox'], frame_id, det['features'])
                    active_tracks.append(new_track)

            # 4. Visualization
            display_frame = frame.copy()
            for track in active_tracks:
                bbox = track.get_current_bbox()
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), track.color, 2)
                cv2.putText(display_frame, f"ID: {track.track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, track.color, 2)

            # Display frame_id
            cv2.putText(display_frame, f"Frame: {frame_id}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("Player Re-Identification", display_frame)

            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        print("Video processing finished.")

if __name__ == "__main__":
    # Ensure you replace MODEL_PATH and VIDEO_PATH with your actual file paths.
    # Example usage:
    # MODEL_PATH = "C:/Users/YourUser/Downloads/yolov8_player_ball_detection.pt"
    # VIDEO_PATH = "C:/Users/YourUser/Videos/15sec_at_720p.mp4"
    main()