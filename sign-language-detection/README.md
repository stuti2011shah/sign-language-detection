# ✋ Sign Language Detection (Real-Time)

A real-time **Sign Language Detection** system that recognizes static hand gestures from a webcam using **MediaPipe** for hand tracking and a **Keras deep-learning model** for classification.

The application detects a hand, crops a square region around it, preprocesses the image, and predicts the corresponding sign with confidence in real time.

---

## 🚀 Features

- 📷 Live webcam-based sign detection  
- ✋ Accurate hand landmark detection using MediaPipe  
- 🧠 Pretrained Keras model for gesture classification  
- 🏷 Human-readable label mapping  
- ⚡ Lightweight, fast, and easy to extend  

---

## 🧠 How It Works

1. Captures live frames from the webcam  
2. Detects hand landmarks using MediaPipe  
3. Crops and resizes the hand region  
4. Preprocesses the image for the model  
5. Predicts the sign using a Keras model  
6. Displays label and confidence in real time  

---

## 🗂 Project Structure

    sign-language-detection/
    │
    ├── models/
    │   ├── keras_model.h5        # Pretrained sign language model
    │   └── labels.txt            # Class labels
    │
    ├── src/
    │   ├── main_webcam.py        # Main real-time detection script
    │   ├── predict.py            # Model loading & prediction logic
    │   ├── preprocessing.py     # Image preprocessing
    │   ├── labels.py             # Label loader utility
    │   └── cam_find.py           # Webcam detection helper
    │
    ├── requirements.txt
    ├── README.md
    └── venv/                     # Virtual environment

---

## ⚙️ Requirements

- Python 3.11.9
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy

---

## 🛠 Installation & Setup

### 1️⃣ Create and activate virtual environment (Windows)

PowerShell:
    python -m venv venv
    .\venv\Scripts\Activate.ps1

Command Prompt:
    venv\Scripts\activate

### 2️⃣ Install dependencies

    pip install -r requirements.txt

---

## ▶️ Run the Application

    python -m src.main_webcam

Press **q** to exit the webcam window.

---

## 🧾 Model & Labels

- keras_model.h5  
  Outputs a softmax probability vector

- labels.txt  
  One label per line  
  Order must match model output  

Example labels.txt:
    0 Hello
    1 Thank You
    2 Yes
    3 No

---

## 🛠 Troubleshooting

### Webcam not opening?

    python src/cam_find.py

This checks available camera indices and capture backends.

### Model loading issues?

- Ensure keras_model.h5 exists inside the models folder
- Verify TensorFlow compatibility
- Reinstall dependencies if required

---

## 🔧 Customization

- Replace the pretrained model with your own
- Update labels.txt accordingly
- Modify preprocessing logic if input size or normalization changes

---

## 📌 Future Enhancements

- Dynamic gesture recognition
- Sentence generation
- Text-to-speech integration
- Web or mobile deployment

---

## 🙌 Credits

Built using **MediaPipe Hand Tracking** and **Keras Deep Learning**.  
A solid foundation for real-time sign language recognition projects.