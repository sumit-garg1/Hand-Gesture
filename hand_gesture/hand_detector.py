import cv2
import mediapipe as mp
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import webbrowser
import os
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.6, min_tracking_confidence=0.6)
open_flags = {"yt": False, "google": False, "notepad": False}


def decode_base64_image(data_url):
    """Convert base64 data URL (from JS) to OpenCV BGR image."""
    header, encoded = data_url.split(',', 1)
    binary = base64.b64decode(encoded)
    img = Image.open(BytesIO(binary)).convert('RGB')
    return np.array(img)[:, :, ::-1].copy()  # RGB -> BGR

def encode_image_to_dataurl(cv2_img):
    """Convert OpenCV BGR image to base64 data URL."""
    _, buf = cv2.imencode('.jpg', cv2_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode('utf-8')
def detect_gesture_and_annotate(frame_bgr):
    """Detect hand gesture and return annotated frame + gesture name."""
    frame = cv2.flip(frame_bgr, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    gesture = "No Gesture"

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm_list = []
            h, w, _ = frame.shape
            for id, lm in enumerate(hand.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            if len(lm_list) == 21:
                thumb = 1 if lm_list[4][0] > lm_list[2][0] else 0
                index = 1 if lm_list[8][1] < lm_list[6][1] else 0
                middle = 1 if lm_list[12][1] < lm_list[10][1] else 0
                ring = 1 if lm_list[16][1] < lm_list[14][1] else 0
                pinky = 1 if lm_list[20][1] < lm_list[18][1] else 0

                fingers = [thumb, index, middle, ring, pinky]

                if fingers == [0, 1, 0, 0, 0]:
                    gesture = "YouTube"
                    if not open_flags["yt"]:
                        webbrowser.open("https://www.youtube.com")
                        open_flags["yt"] = True

                elif fingers == [0, 1, 1, 0, 0]:
                    gesture = "Google"
                    if not open_flags["google"]:
                        webbrowser.open("https://www.google.com")
                        open_flags["google"] = True

                elif fingers == [0, 1, 1, 1, 0]:
                    gesture = "Notepad"
                    if not open_flags["notepad"]:
                        os.system("notepad.exe")
                        open_flags["notepad"] = True

                elif fingers == [1, 1, 1, 1, 1]:
                    gesture = "No Action"

                elif fingers == [0, 0, 0, 0, 0]:
                    gesture = "Reset"
                    # reset flags so next gestures can work
                    for key in open_flags:
                        open_flags[key] = False

            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, gesture, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return frame, gesture
