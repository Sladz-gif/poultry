import cv2
from ultralytics import YOLO
from collections import defaultdict

model = YOLO("weights/best.pt")

ALL_CLASSES = [
    "--Sick Chicken", "500 gm", "Bad cover", "Bleeding", "Chicken",
    "Dead chicken", "Dirty collector", "Healthy Broiler", "Pendulous Crop",
    "Poop chicken", "Stressed chicken", "Unhealthy eye", "lethargic chicken",
    "sick leg", "slipped tendons", "egg"
]

HEALTHY_CLASSES = {"Chicken", "Healthy Broiler", "500 gm"}
SICK_CLASSES    = {"--Sick Chicken", "Bleeding", "Pendulous Crop", "Poop chicken",
                   "Stressed chicken", "Unhealthy eye", "lethargic chicken",
                   "sick leg", "slipped tendons"}
DEAD_CLASSES    = {"Dead chicken"}
EGG_CLASSES     = {"egg"}

COLORS = {
    "healthy": (0, 200, 0),
    "sick":    (0, 165, 255),
    "dead":    (0, 0, 220),
    "egg":     (255, 200, 0),
    "other":   (180, 180, 180)
}

def get_category(class_name):
    if class_name in HEALTHY_CLASSES: return "healthy"
    if class_name in SICK_CLASSES:    return "sick"
    if class_name in DEAD_CLASSES:    return "dead"
    if class_name in EGG_CLASSES:     return "egg"
    return "other"

def run_counter(source=0, conf=0.4, save_output=False):
    cap = cv2.VideoCapture(source)
    writer = None
    if save_output:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        writer = cv2.VideoWriter("output.mp4",
                    cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, conf=conf, iou=0.5,
                              tracker="bytetrack.yaml",
                              persist=True, verbose=False)[0]

        counts = defaultdict(int)
        sick_details = defaultdict(int)

        for box in results.boxes:
            cls_name = ALL_CLASSES[int(box.cls.item())]
            category = get_category(cls_name)
            counts[category] += 1
            if category == "sick":
                sick_details[cls_name] += 1
            color = COLORS[category]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            track_id = int(box.id.item()) if box.id is not None else -1
            label = f"{cls_name} #{track_id}" if track_id >= 0 else cls_name
            cv2.putText(frame, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Dashboard
        total = counts["healthy"] + counts["sick"] + counts["dead"]
        stats = [
            (f"Total Birds: {total}",          (255,255,255)),
            (f"Healthy:     {counts['healthy']}", COLORS["healthy"]),
            (f"Sick:        {counts['sick']}",    COLORS["sick"]),
            (f"Dead:        {counts['dead']}",    COLORS["dead"]),
            (f"Eggs:        {counts['egg']}",     COLORS["egg"]),
        ]
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, 210), (20,20,20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        y = 40
        for text, color in stats:
            cv2.putText(frame, text, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y += 30

        if writer:
            writer.write(frame)
        cv2.imshow("Poultry Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_counter(source=0, conf=0.4, save_output=False)
