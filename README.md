import cv2
import mediapipe as mp
import pyautogui
import math
import time
import urllib.request
from pathlib import Path

# ==========================================================
#                 AI HAND TRACKER PRO
#                   MODERN EDITION
# ==========================================================

# ---------------- CONFIGURATION ---------------------------

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

MAX_HANDS = 2

MOUSE_ENABLED = False
SMOOTHING = 0.25
PINCH_THRESHOLD = 0.045
MOUSE_MARGIN = 0.08

WINDOW_NAME = "AI HAND TRACKER PRO"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/"
    "gesture_recognizer.task"
)

MODEL_PATH = Path(__file__).resolve().parent / "gesture_recognizer.task"

# ---------------- MEDIAPIPE INITIALIZATION ----------------

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
RunningMode = mp.tasks.vision.RunningMode


# ---------------- DOWNLOAD MODEL --------------------------

def download_model():

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1000000:
        print("Gesture model already installed.")
        return

    print("Downloading AI gesture recognition model...")
    print("Please wait. This happens only once.")

    try:
        urllib.request.urlretrieve(
            MODEL_URL,
            str(MODEL_PATH)
        )

        print("Model downloaded successfully!")

    except Exception as error:

        print("MODEL DOWNLOAD FAILED:", error)
        raise RuntimeError(
            "Could not download the MediaPipe model. "
            "Check your internet connection and try again."
        )


# ---------------- CREATE RECOGNIZER -----------------------

def create_recognizer():

    options = GestureRecognizerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65
    )

    return GestureRecognizer.create_from_options(options)


# ---------------- HAND LANDMARK CONNECTIONS ---------------

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ---------------- MATHEMATICS ------------------------------

def distance(point1, point2):

    return math.sqrt(
        (point1.x - point2.x) ** 2
        + (point1.y - point2.y) ** 2
    )


# ---------------- FINGER COUNTING -------------------------

def count_fingers(landmarks, hand_label):

    finger_states = []

    # Thumb
    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]

    if hand_label == "Right":
        thumb_extended = thumb_tip.x < thumb_joint.x
    else:
        thumb_extended = thumb_tip.x > thumb_joint.x

    finger_states.append(int(thumb_extended))

    # Other four fingers
    finger_tips = [8, 12, 16, 20]
    finger_joints = [6, 10, 14, 18]

    for tip, joint in zip(finger_tips, finger_joints):

        extended = (
            landmarks[tip].y < landmarks[joint].y
        )

        finger_states.append(int(extended))

    return finger_states, sum(finger_states)


# ---------------- GESTURE RECOGNITION ---------------------

def recognize_gesture(landmarks, finger_states, ai_gesture):

    thumb = landmarks[4]
    index = landmarks[8]

    # Custom pinch detection
    if distance(thumb, index) < PINCH_THRESHOLD:
        return "PINCH"

    # Use MediaPipe's trained gesture classifier
    if ai_gesture and ai_gesture != "None":

        gesture_names = {
            "Open_Palm": "OPEN PALM",
            "Closed_Fist": "FIST",
            "Thumb_Up": "THUMBS UP",
            "Thumb_Down": "THUMBS DOWN",
            "Victory": "PEACE",
            "Pointing_Up": "POINTING",
            "ILoveYou": "I LOVE YOU"
        }

        return gesture_names.get(
            ai_gesture,
            ai_gesture.upper().replace("_", " ")
        )

    # Fallback finger-based recognition
    total = sum(finger_states)

    if total == 5:
        return "OPEN PALM"

    if total == 0:
        return "FIST"

    if finger_states == [0, 1, 1, 0, 0]:
        return "PEACE"

    if finger_states == [0, 1, 0, 0, 0]:
        return "POINTING"

    return f"{total} FINGERS"


# ---------------- DRAW LANDMARKS ---------------------------

def draw_hand(frame, landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connecting lines
    for start, end in CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 140, 0),
            3
        )

    # Draw 21 points
    for number, point in enumerate(points):

        cv2.circle(
            frame,
            point,
            5,
            (0, 255, 255),
            -1
        )

        cv2.circle(
            frame,
            point,
            8,
            (255, 255, 255),
            1
        )

    # Highlight index fingertip
    cv2.circle(
        frame,
        points[8],
        12,
        (0, 255, 0),
        -1
    )


# ---------------- DISPLAY PANEL ----------------------------

def draw_panel(frame, x, y, width, height):

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x, y),
        (x + width, y + height),
        (20, 25, 40),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.80,
        frame,
        0.20,
        0,
        frame
    )


def put_text(frame, message, position,
             size=0.6, color=(255, 255, 255)):

    cv2.putText(
        frame,
        str(message),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        2,
        cv2.LINE_AA
    )


def draw_interface(frame, hands_count, finger_count, fps):

    height, width, _ = frame.shape

    # Header
    draw_panel(frame, 0, 0, width, 75)

    put_text(
        frame,
        "AI HAND TRACKER PRO",
        (25, 47),
        0.9,
        (0, 255, 255)
    )

    # Information panel
    draw_panel(frame, 15, 95, 290, 175)

    put_text(
        frame,
        "SYSTEM INFORMATION",
        (30, 125),
        0.55,
        (0, 255, 255)
    )

    put_text(
        frame,
        f"Hands detected: {hands_count}",
        (30, 165)
    )

    put_text(
        frame,
        f"Total fingers: {finger_count}",
        (30, 200)
    )

    mouse_status = "ON" if MOUSE_ENABLED else "OFF"

    mouse_color = (
        (0, 255, 0)
        if MOUSE_ENABLED
        else (0, 0, 255)
    )

    put_text(
        frame,
        f"Virtual mouse: {mouse_status}",
        (30, 240),
        0.55,
        mouse_color
    )

    # Footer
    draw_panel(frame, 0, height - 48, width, 48)

    put_text(
        frame,
        "M: Mouse | Q: Quit | H: Help",
        (20, height - 17),
        0.55
    )

    put_text(
        frame,
        f"FPS: {fps:.1f}",
        (width - 140, height - 17),
        0.55,
        (0, 255, 255)
    )


# ---------------- VIRTUAL MOUSE ----------------------------

SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

previous_mouse_x = SCREEN_WIDTH / 2
previous_mouse_y = SCREEN_HEIGHT / 2

pinch_latched = False


def control_mouse(index_tip, pinch_active):

    global previous_mouse_x
    global previous_mouse_y
    global pinch_latched

    # Map hand position to computer screen
    margin = MOUSE_MARGIN

    target_x = (
        (index_tip.x - margin)
        / (1 - 2 * margin)
    ) * SCREEN_WIDTH

    target_y = (
        (index_tip.y - margin)
        / (1 - 2 * margin)
    ) * SCREEN_HEIGHT

    target_x = max(
        1,
        min(SCREEN_WIDTH - 1, target_x)
    )

    target_y = max(
        1,
        min(SCREEN_HEIGHT - 1, target_y)
    )

    # Smooth movement
    current_x = (
        previous_mouse_x
        + (target_x - previous_mouse_x) * SMOOTHING
    )

    current_y = (
        previous_mouse_y
        + (target_y - previous_mouse_y) * SMOOTHING
    )

    previous_mouse_x = current_x
    previous_mouse_y = current_y

    pyautogui.moveTo(
        int(current_x),
        int(current_y)
    )

    # One click per pinch
    if pinch_active and not pinch_latched:

        pyautogui.click()
        pinch_latched = True

    elif not pinch_active:

        pinch_latched = False


# ---------------- MAIN APPLICATION -------------------------

def main():

    global MOUSE_ENABLED
    global pinch_latched

    download_model()

    recognizer = create_recognizer()

    camera = cv2.VideoCapture(CAMERA_INDEX)

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    if not camera.isOpened():

        print("ERROR: Webcam could not be opened.")

        recognizer.close()
        return

    print("\n================================")
    print("       AI HAND TRACKER PRO")
    print("================================")
    print("M = Toggle virtual mouse")
    print("H = Help")
    print("Q = Quit")
    print("ESC = Quit")
    print("================================\n")

    start_time = time.perf_counter()
    previous_time = start_time
    last_timestamp = -1

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read camera.")
                break

            # Mirror camera
            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Monotonically increasing timestamp
            timestamp = int(
                (time.perf_counter() - start_time) * 1000
            )

            timestamp = max(
                timestamp,
                last_timestamp + 1
            )

            last_timestamp = timestamp

            # Modern MediaPipe video recognition
            results = recognizer.recognize_for_video(
                mp_image,
                timestamp
            )

            hands_count = len(results.hand_landmarks)
            total_fingers = 0

            detected_hands = []

            # Process each detected hand
            for i, landmarks in enumerate(results.hand_landmarks):

                hand_label = "Unknown"

                if i < len(results.handedness):

                    hand_label = (
                        results.handedness[i][0].category_name
                    )

                # Get AI gesture classification
                ai_gesture = "None"

                if i < len(results.gestures):

                    if results.gestures[i]:

                        ai_gesture = (
                            results.gestures[i][0].category_name
                        )

                # Count fingers
                finger_states, finger_count = count_fingers(
                    landmarks,
                    hand_label
                )

                total_fingers += finger_count

                # Recognise gesture
                gesture = recognize_gesture(
                    landmarks,
                    finger_states,
                    ai_gesture
                )

                # Draw all 21 points
                draw_hand(frame, landmarks)

                # Wrist location
                wrist = landmarks[0]

                x = int(wrist.x * width)
                y = int(wrist.y * height)

                put_text(
                    frame,
                    f"{hand_label}: {gesture}",
                    (max(10, x - 50), max(90, y - 35)),
                    0.65,
                    (0, 255, 255)
                )

                put_text(
                    frame,
                    f"Fingers: {finger_count}",
                    (max(10, x - 50), max(90, y - 5)),
                    0.55
                )

                detected_hands.append(
                    (hand_label, landmarks, gesture)
                )

            # ---------------- MOUSE CONTROL ----------------

            if MOUSE_ENABLED and detected_hands:

                # Prefer right hand
                mouse_hand = next(
                    (
                        hand for hand in detected_hands
                        if hand[0] == "Right"
                    ),
                    detected_hands[0]
                )

                hand_label, landmarks, gesture = mouse_hand

                index_tip = landmarks[8]

                pinch_active = (
                    distance(
                        landmarks[4],
                        landmarks[8]
                    ) < PINCH_THRESHOLD
                )

                control_mouse(
                    index_tip,
                    pinch_active
                )

                put_text(
                    frame,
                    f"MOUSE CONTROL: {hand_label}",
                    (330, 120),
                    0.65,
                    (0, 255, 0)
                )

                put_text(
                    frame,
                    "PINCH TO CLICK",
                    (330, 155),
                    0.55,
                    (0, 255, 255)
                )

            else:

                pinch_latched = False

            # ---------------- FPS --------------------------

            current_time = time.perf_counter()

            elapsed = current_time - previous_time

            fps = 1 / elapsed if elapsed > 0 else 0

            previous_time = current_time

            # Draw dashboard
            draw_interface(
                frame,
                hands_count,
                total_fingers,
                fps
            )

            # Show camera
            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord("m"):

                MOUSE_ENABLED = not MOUSE_ENABLED
                pinch_latched = False

                print(
                    "Virtual mouse:",
                    "ON" if MOUSE_ENABLED else "OFF"
                )

            elif key == ord("h"):

                print("\nKEYBOARD CONTROLS")
                print("M = Toggle virtual mouse")
                print("H = Help")
                print("Q = Quit")
                print("ESC = Quit\n")

    except pyautogui.FailSafeException:

        print("Emergency mouse stop activated.")

    except KeyboardInterrupt:

        print("Program stopped.")

    except Exception as error:

        print("APPLICATION ERROR:", error)

    finally:

        camera.release()
        recognizer.close()
        cv2.destroyAllWindows()

        print("AI HAND TRACKER CLOSED.")


# ---------------- START PROGRAM ---------------------------

if __name__ == "__main__":
    main()


