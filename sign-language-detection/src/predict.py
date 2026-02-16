import numpy as np
import tensorflow as tf
from src.preprocessing import preprocess_bgr_frame

class SignModel:
    def __init__(self, model_path: str):
        self.model = tf.keras.models.load_model(model_path, compile=False)

    def predict(self, frame_bgr):
        x = preprocess_bgr_frame(frame_bgr)
        probs = self.model.predict(x, verbose=0)[0]   # shape (7,)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        return idx, conf, probs