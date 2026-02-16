import cv2
import numpy as np

IMG_SIZE = 224

def preprocess_bgr_frame(frame_bgr):
    # OpenCV gives BGR -> convert to RGB
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    x = img.astype(np.float32)

    # Teachable Machine / MobileNet style normalization
    x = (x / 127.5) - 1.0   # [-1, 1]

    x = np.expand_dims(x, axis=0)  # (1, 224, 224, 3)
    return x