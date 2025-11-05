# -fe
from ultralytics import YOLO
import os
from IPython.display import Video, display

# 모델 로드
model = YOLO("yolo11n.pt")

# 출력 폴더 생성
os.makedirs("output", exist_ok=True)

# 추적 실행 후 결과 저장
results = model.track(source="video.mp4", save=True, save_dir="output", conf=0.3)

# 결과 영상 찾기
output_path = None
for root, dirs, files in os.walk("output"):
    for file in files:
        if file.endswith(".mp4"):
            output_path = os.path.join(root, file)

# 영상 재생
if output_path:
    print("✅ 결과 영상:")
    display(Video(output_path, embed=True))
else:
    print("❌ 결과 영상이 없습니다.")
