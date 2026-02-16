import cv2
import mediapipe as mp
import numpy as np
import math

from src.labels import load_labels
from src.predict import SignModel

MODEL_PATH = "models/keras_model.h5"
LABELS_PATH = "models/labels.txt"

OFFSET = 20
IMG_SIZE = 300

# ---- MediaPipe setup ----
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

def get_hand_bbox_and_draw(frame_bgr, draw_landmarks=True, draw_box=True):
    """Returns (frame_bgr, results, bbox or None) where bbox=(x,y,w,h)."""
    h, w, _ = frame_bgr.shape
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    bbox = None
    if results.multi_hand_landmarks:
        hand_lms = results.multi_hand_landmarks[0]

        xs = [lm.x for lm in hand_lms.landmark]
        ys = [lm.y for lm in hand_lms.landmark]
        x1 = int(min(xs) * w)
        y1 = int(min(ys) * h)
        x2 = int(max(xs) * w)
        y2 = int(max(ys) * h)

        bbox = (x1, y1, x2 - x1, y2 - y1)

        if draw_landmarks:
            mp_draw.draw_landmarks(frame_bgr, hand_lms, mp_hands.HAND_CONNECTIONS)

        if draw_box:
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return frame_bgr, results, bbox

def make_white_square_from_crop(frame_bgr, bbox):
    x, y, w, h = bbox
    H, W, _ = frame_bgr.shape

    x1 = max(0, x - OFFSET)
    y1 = max(0, y - OFFSET)
    x2 = min(W, x + w + OFFSET)
    y2 = min(H, y + h + OFFSET)

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    white = np.ones((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8) * 255

    ch, cw = crop.shape[:2]
    aspect = ch / cw

    if aspect > 1:
        k = IMG_SIZE / ch
        w_cal = math.ceil(k * cw)
        resized = cv2.resize(crop, (w_cal, IMG_SIZE))
        w_gap = math.ceil((IMG_SIZE - w_cal) / 2)
        white[:, w_gap:w_gap + w_cal] = resized
    else:
        k = IMG_SIZE / cw
        h_cal = math.ceil(k * ch)
        resized = cv2.resize(crop, (IMG_SIZE, h_cal))
        h_gap = math.ceil((IMG_SIZE - h_cal) / 2)
        white[h_gap:h_gap + h_cal, :] = resized

    return white

def main():
    labels = load_labels(LABELS_PATH)
    model = SignModel(MODEL_PATH)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible. Close other apps using camera.")

    frame_count = 0
    last_text = "Detecting..."

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)

        # detect + draw hand landmarks & bbox on main frame
        frame, results, bbox = get_hand_bbox_and_draw(frame, draw_landmarks=True, draw_box=True)

        if bbox is not None:
            white = make_white_square_from_crop(frame, bbox)

            # predict every 2 frames to keep it smooth
            frame_count += 1
            if white is not None and frame_count % 2 == 0:
                idx, conf, _ = model.predict(white)
                last_text = f"{labels[idx]} ({conf*100:.1f}%)"
                # cv2.imshow("ImageWhite", white)
        else:
            last_text = "No hand detected"

        cv2.putText(frame, last_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
          # ---- ONLY UI YOU WANT ----
        cv2.putText(frame, "Press Q to Quit", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Sign Language Detection", frame)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

