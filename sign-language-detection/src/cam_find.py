import cv2
import time
import sys

def try_open(i, backend, backend_name):
    print(f"\n--- Trying index={i} backend={backend_name} ---", flush=True)

    cap = cv2.VideoCapture(i, backend)
    time.sleep(0.5)

    ok = cap.isOpened()
    print("isOpened:", ok, flush=True)

    if ok:
        ret, frame = cap.read()
        print("read:", ret, flush=True)
        if frame is not None:
            print("shape:", frame.shape, flush=True)
        else:
            print("shape: None", flush=True)

    cap.release()

print("=== cam_find started ===", flush=True)
print("OpenCV version:", cv2.__version__, flush=True)
print("Python:", sys.version, flush=True)

# Test more indexes
for i in range(0, 10):
    try_open(i, cv2.CAP_DSHOW, "CAP_DSHOW")

for i in range(0, 10):
    try_open(i, cv2.CAP_MSMF, "CAP_MSMF")

print("\n=== cam_find finished ===", flush=True)