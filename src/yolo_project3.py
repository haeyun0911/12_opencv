from ultralytics import YOLO
import cv2

# 사용할 YOLO 모델을 불러옵니다.
model = YOLO('yolo11n.pt') 

# --------------------------------------------------------
# ★★★ 수정된 코드 ★★★
# `cv2.VideoCapture` 객체를 생성하는 부분을 제거하고,
# 비디오 파일의 경로를 `model()` 함수의 source에 직접 전달합니다.
# --------------------------------------------------------
video_path = 'walking.avi'

# `stream=True` 옵션을 통해 비디오를 프레임 단위로 처리합니다.
# `source`에 비디오 경로(문자열)를 직접 전달합니다.
results = model(source=video_path, stream=True, verbose = False)

# --------------------------------------------------------
# 아래 루프는 이전과 동일하게 동작합니다.
# --------------------------------------------------------
for result in results:
    # `result.plot()`을 사용해 감지 결과를 프레임에 그립니다.
    annotated_frame = result.plot()
    
    # 처리된 프레임을 화면에 표시합니다.
    cv2.imshow("저장된 영상 실시간 감지", annotated_frame)
    
    # 'q' 키를 누르면 루프가 종료됩니다.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()