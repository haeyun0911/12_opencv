from ultralytics import YOLO
import cv2

# 사용할 YOLO 모델을 불러옵니다.
model = YOLO('yolov8n.pt') 

# 웹캠을 엽니다. 0은 보통 기본 웹캠을 의미합니다.
cap = cv2.VideoCapture(0)

# 캡처 객체가 정상적으로 열렸는지 확인합니다.
if not cap.isOpened():
    print("Error: 웹캠을 열 수 없습니다.")
    exit()

# 실시간 스트리밍 처리를 위해 `stream=True` 옵션을 사용합니다.
# `model` 함수가 제너레이터(generator)를 반환합니다.
results = model(source=cap, stream=True)

# 제너레이터에서 프레임별 결과를 하나씩 가져와 처리합니다.
for result in results:
    # `result.plot()`을 사용하면 Bounding Box와 라벨이 그려진 프레임을 얻을 수 있습니다.
    annotated_frame = result.plot()
    
    # 처리된 프레임을 화면에 표시합니다.
    cv2.imshow("YOLOv8 실시간 감지", annotated_frame)
    
    # 'q' 키를 누르면 루프가 종료됩니다.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 작업이 끝나면 모든 창을 닫고 비디오 캡처 객체를 해제합니다.
cap.release()
cv2.destroyAllWindows()