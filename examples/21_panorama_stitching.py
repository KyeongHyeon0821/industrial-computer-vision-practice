import cv2
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

paths = [
    DATA_DIR / "0.jpg",
    DATA_DIR / "1.jpg"
]

images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths]

for path, image in zip(paths, images):
    print(path)
    print("exists:", path.exists())
    print("loaded:", image is not None)
    if image is not None:
        print("shape:", image.shape)

if any(image is None for image in images):
    raise FileNotFoundError("입력 이미지 중 읽지 못한 파일이 있습니다.")

stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
stitcher.setPanoConfidenceThresh(0.3)

ret, pano = stitcher.stitch(images)

print("OpenCV version:", cv2.__version__)
print("Stitching status:", ret)

if ret == cv2.Stitcher_OK:
    pano = cv2.resize(pano, None, fx=0.2, fy=0.2)
    cv2.imshow("panorama", pano)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Error during stitching:", ret)