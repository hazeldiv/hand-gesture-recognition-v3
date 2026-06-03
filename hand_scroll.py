"""
Hand Gesture Scroll Detection
Detects vertical hand movements to control scrolling without touching the screen.
Hand up → Scroll down | Hand down → Scroll up
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import time

# Configuration
SCROLL_THRESHOLD = 0.02  # 4% of frame height movement to trigger scroll
MIN_MOVEMENT_PX = 20  # Minimum absolute movement in pixels
COOLDOWN_MS = 1000  # 1 second cooldown between scrolls
SCROLL_AMOUNT = 3  # Number of scroll lines per gesture
BUFFER_SIZE = 3  # Number of frames for smoothing
GRACE_PERIOD = 5  # Frames to wait before resetting on hand loss
WARMUP_FRAMES = 15  # Frames to wait after first detection (about 0.5s at 30fps) before allowing scroll

# Hand landmark indices
WRIST = 0

# Disable pyautogui failsafe (move mouse to corner to abort)
pyautogui.FAILSAFE = True


def draw_landmarks(frame, hand_landmarks):
    """Draw hand landmarks on the frame."""
    h, w = frame.shape[:2]
    # Draw connections
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17)  # Palm
    ]
    for connection in connections:
        start_idx, end_idx = connection
        start = hand_landmarks[start_idx]
        end = hand_landmarks[end_idx]
        start_x, start_y = int(start.x * w), int(start.y * h)
        end_x, end_y = int(end.x * w), int(end.y * h)
        cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)

    # Draw landmark points
    for landmark in hand_landmarks:
        x, y = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def main():
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Get frame dimensions for threshold calculation
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    threshold_px = int(frame_height * SCROLL_THRESHOLD)

    # Initialize MediaPipe Hands model
    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)

    # State variables
    prev_y = None
    position_buffer = []  # Rolling buffer for smoothing
    missing_frames = 0  # Counter for graceful degradation
    last_scroll_time = 0
    scroll_count = 0
    warmup_counter = WARMUP_FRAMES  # Countdown before allowing first scroll after detection

    # FPS tracking
    fps = 0
    frame_times = []  # Store recent frame times for averaging
    FPS_SAMPLES = 30  # Number of frames to average for FPS

    print("Hand Gesture Scroll Detection started")
    print(f"Threshold: {threshold_px}px, Cooldown: {COOLDOWN_MS}ms")
    print("Press 'q' to quit\n")

    while True:
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break

        # Flip frame horizontally for natural interaction
        frame = cv2.flip(frame, 1)

        # Convert to RGB (MediaPipe requires RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Process frame for hand detection
        result = detector.detect(mp_image)

        # Get current time for cooldown check and FPS
        current_time = time.time() * 1000  # milliseconds

        # Calculate FPS
        frame_times.append(current_time)
        if len(frame_times) > FPS_SAMPLES:
            frame_times.pop(0)
        if len(frame_times) >= 2:
            fps = 1000 / (frame_times[-1] - frame_times[0]) * (len(frame_times) - 1)

        # Default state
        gesture_state = "NO HAND"

        # Check if hand detected
        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]  # First hand

            # Draw hand landmarks
            draw_landmarks(frame, hand_landmarks)

            # Get wrist position (landmark 0) for vertical movement
            wrist = hand_landmarks[WRIST]
            current_y = wrist.y * frame_height

            # Add to position buffer with weighted position (recent = higher weight)
            position_buffer.append(current_y)
            if len(position_buffer) > BUFFER_SIZE:
                position_buffer.pop(0)

            # Calculate smoothed position (weighted average)
            if len(position_buffer) >= 2:
                weights = [i + 1 for i in range(len(position_buffer))]
                total_weight = sum(weights)
                smoothed_y = sum(p * w for p, w in zip(position_buffer, weights)) / total_weight
            else:
                smoothed_y = current_y

            # Reset missing frames counter
            missing_frames = 0

            # Reset warmup counter when hand is first detected
            if prev_y is None:
                warmup_counter = WARMUP_FRAMES

            # Calculate movement if we have previous position
            if prev_y is not None:
                delta_y = prev_y - smoothed_y  # Positive = hand moving up

                # Determine gesture (threshold + minimum movement)
                if delta_y > threshold_px and abs(delta_y) >= MIN_MOVEMENT_PX:
                    gesture_state = "UP (Scroll down)"
                    direction = "up"
                    can_scroll = True
                elif delta_y < -threshold_px and abs(delta_y) >= MIN_MOVEMENT_PX:
                    gesture_state = "DOWN (Scroll up)"
                    direction = "down"
                    can_scroll = True
                else:
                    gesture_state = "NEUTRAL"
                    direction = None
                    can_scroll = False

                # Check if warmup period has passed
                if can_scroll and (current_time - last_scroll_time) >= COOLDOWN_MS:
                    if warmup_counter <= 0:
                        # Inverted scrolling: hand up = scroll down, hand down = scroll up
                        if direction == "up":
                            pyautogui.scroll(-SCROLL_AMOUNT)  # Hand up = scroll down
                        else:
                            pyautogui.scroll(SCROLL_AMOUNT)   # Hand down = scroll up

                        last_scroll_time = current_time
                        scroll_count += 1
                        print(f"Scroll #{scroll_count}: {direction} (delta: {delta_y:.1f}px)")

            # Update previous position with smoothed value
            prev_y = smoothed_y

            # Decrement warmup counter if active
            if warmup_counter > 0:
                warmup_counter -= 1
        else:
            # No hand detected - use grace period before resetting
            missing_frames += 1
            if missing_frames >= GRACE_PERIOD:
                prev_y = None
                position_buffer.clear()
            gesture_state = "NO HAND"

        # Calculate cooldown remaining
        cooldown_remaining = max(0, COOLDOWN_MS - (current_time - last_scroll_time))
        cooldown_text = f"Cooldown: {cooldown_remaining:.0f}ms" if cooldown_remaining > 0 else ""

        # Draw UI overlay
        # Gesture state
        color = (0, 255, 0) if "UP" in gesture_state or "DOWN" in gesture_state else (255, 255, 255)
        cv2.putText(frame, f"Gesture: {gesture_state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Cooldown indicator
        if cooldown_remaining > 0:
            cv2.putText(frame, cooldown_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Ready", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Scroll count
        cv2.putText(frame, f"Scrolls: {scroll_count}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Warmup status
        if warmup_counter > 0:
            warmup_text = f"Warmup: {warmup_counter}"
            cv2.putText(frame, warmup_text, (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        else:
            cv2.putText(frame, "Ready to scroll", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # FPS display
        cv2.putText(frame, f"FPS: {int(fps)}", (frame.shape[1] - 100, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Instructions
        cv2.putText(frame, "Q to quit", (frame.shape[1] - 100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Display frame
        cv2.imshow("Hand Scroll Detection", frame)

        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nExiting...")
            break

    # Cleanup
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Total scrolls performed: {scroll_count}")

if __name__ == "__main__":
    main()