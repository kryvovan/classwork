import cv2
import os
from ultralytics import YOLO

PROJECT_DIR = os.path.dirname(__file__)

CONF_THRESH = 0.5

PHONE_CLASSES = [67]

model = YOLO('yolov8n.pt')

cap = cv2.VideoCapture(0)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONF_THRESH, classes=PHONE_CLASSES, verbose = False)

    phone_detected = False

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            phone_detected = True

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)

            label = 'phone'
            cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if phone_detected:
        status = "phone detected"
        status_color = (0, 0, 255)
    else:
        status = "phone not detected"
        status_color = (0, 255, 0)

    text_size = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
    text_x = (frame_width - text_size[0]) // 2
    text_y = 50

    cv2.putText(frame, status, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    cv2.imshow('zalikr', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()