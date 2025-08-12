from ultralytics import YOLO
import cv2

model = YOLO('yolo11n.pt')

target_class = input("감지할 객체 클래스명을 입력하세요 (예: person, car, dog): ").strip()
video_path = 'walking.avi'

# cap 객체는 여기선 영상 열림 확인용으로만 사용
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: 비디오 파일을 열 수 없습니다.")
    exit()
cap.release()

results = model(video_path, stream=True, verbose=False)  # verbose=False로 터미널 출력 최소화

for result in results:
    frame = result.orig_img.copy()

    # 결과가 제대로 들어오는지 체크
    if frame is None or frame.size == 0:
        print("Warning: 빈 프레임 감지됨")
        continue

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

    # waitKey는 30ms로 설정 — 영상 재생 속도에 맞게 조절 가능
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
