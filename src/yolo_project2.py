from ultralytics import YOLO
import cv2

# 사용할 YOLO 모델 불러오기
model = YOLO('yolo11n.pt')  # 가벼운 버전, 필요시 다른 모델로 변경 가능

# -----------------------------
# 사용자 입력: 원하는 클래스 이름
# -----------------------------
target_class = input("감지할 객체 클래스명을 입력하세요 (예: person, car, dog): ").strip()

# -----------------------------
# 비디오 파일 경로
# -----------------------------
video_path = 'walking.avi'  # 원하는 비디오 파일 경로로 변경

# 비디오 파일 열기
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: 비디오 파일을 열 수 없습니다.")
    exit()

# 프레임별 처리
results = model(video_path, stream=True)

for result in results:
    frame = result.orig_img.copy()

    # result.boxes.cls → 감지된 객체의 클래스 인덱스
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        if class_name.lower() == target_class.lower():
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            label = f"{class_name} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("선택 객체 감지", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
