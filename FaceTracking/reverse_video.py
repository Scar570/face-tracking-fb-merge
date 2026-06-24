import cv2

inp = "/home/pguha6/FaceTracking/Crowd.mp4"
out = "/home/pguha6/FaceTracking/Crowd_reversed.mp4"

cap = cv2.VideoCapture(inp)
if not cap.isOpened():
    raise RuntimeError(f"Could not open {inp}")

fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)

cap.release()

writer = cv2.VideoWriter(
    out,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps if fps > 0 else 25.0,
    (W, H),
)
if not writer.isOpened():
    raise RuntimeError("Could not open output writer")

for frame in reversed(frames):
    writer.write(frame)

writer.release()

print("saved:", out)
print("num_frames:", len(frames))
