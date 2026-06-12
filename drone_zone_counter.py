import cv2
import supervision as sv
from ultralytics import YOLO
from tqdm import tqdm

# ================== إعدادات ==================
model = YOLO("yolov8n.pt")

box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

# تحميل الفيديو
video_path = "data/drone_traffic.mp4"
cap = cv2.VideoCapture(video_path)
video_info = sv.VideoInfo.from_video_path(video_path)

# إعداد حفظ الفيديو الناتج
output_path = "output/drone_zones_counting.avi"
sink = sv.VideoSink(output_path, video_info)

# أسماء الأقسام
zones_names = ["A", "B", "C", "D"]

print("جاري معالجة الفيديو بـ 4 أقسام...")

with sink:
    for frame in tqdm(sv.get_video_frames_generator(video_path), total=video_info.total_frames):
        h, w = frame.shape[:2]
        
        # تقسيم الإطار إلى 4 أقسام
        mid_h, mid_w = h//2, w//2
        quadrants = [
            frame[0:mid_h, 0:mid_w],           # A (أعلى يسار)
            frame[0:mid_h, mid_w:w],           # B (أعلى يمين)
            frame[mid_h:h, 0:mid_w],           # C (أسفل يسار)
            frame[mid_h:h, mid_w:w]            # D (أسفل يمين)
        ]

        annotated_frame = frame.copy()
        counts = {"A": 0, "B": 0, "C": 0, "D": 0}

        for i, quad_frame in enumerate(quadrants):
            # حساب الإزاحة لكل قسم
            x_offset = 0 if i % 2 == 0 else mid_w
            y_offset = 0 if i < 2 else mid_h

            results = model(quad_frame, verbose=False, conf=0.4, imgsz=640)[0]
            detections = sv.Detections.from_ultralytics(results)

            cars = detections[detections.class_id == 2]
            persons = detections[detections.class_id == 0]

            counts[zones_names[i]] = {
                "cars": len(cars),
                "persons": len(persons)
            }

            # رسم على الإطار الكلي
            annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections)

        # رسم خطوط التقسيم + العدادات
        cv2.line(annotated_frame, (mid_w, 0), (mid_w, h), (255, 255, 255), 2)
        cv2.line(annotated_frame, (0, mid_h), (w, mid_h), (255, 255, 255), 2)

        for i, name in enumerate(zones_names):
            x = 50 if i % 2 == 0 else mid_w + 50
            y = 50 if i < 2 else mid_h + 50
            text = f"Zone {name}: Cars={counts[name]['cars']} Persons={counts[name]['persons']}"
            cv2.putText(annotated_frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        sink.write_frame(annotated_frame)

print(f"✅ تم الانتهاء!")
print(f"الفيديو الناتج محفوظ في: output/drone_zones_counting.mp4")

