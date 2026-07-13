# Pinhole camera model calibration

import cv2
import numpy as np
import os

# 체스보드 내부 코너 수 (가로, 세로)
pattern_size = (10, 7)

# 샘플 저장 리스트
samples = []

# 이미지 폴더
image_dir = 'data/pinhole_calib'

# img 로 시작하는 파일만 읽기
file_list = os.listdir(image_dir)
img_file_list = [file for file in file_list if file.startswith('img')]

# 체스보드 코너 검출
for filename in img_file_list:
    img_path = os.path.join(image_dir, filename)

    frame = cv2.imread(img_path)

    # 체스보드 코너 찾기
    ret, corners = cv2.findChessboardCorners(frame, pattern_size)

    img_show = np.copy(frame)

    if ret:
        cv2.drawChessboardCorners(
            img_show,
            pattern_size,
            corners,
            ret
        )

    cv2.putText(
        img_show,
        f'Samples captured: {len(samples)}',
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.imshow('chessboard', img_show)

    # 코너 찾으면 잠시 멈춤
    wait_time = 0 if ret else 30
    key = cv2.waitKey(wait_time)

    # s 키 누르면 샘플 저장
    if key == ord('s') and ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        samples.append((gray, corners))
        print(f'[INFO] Sample saved: {filename}')

    # ESC 종료
    elif key == 27:
        break

cv2.destroyAllWindows()

# 코너 정밀화 기준
criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    30,
    1e-3
)

# 코너 refinement
for i in range(len(samples)):
    img, corners = samples[i]

    corners = cv2.cornerSubPix(
        img,
        corners,
        (10, 10),
        (-1, -1),
        criteria
    )

    samples[i] = (img, corners)

# 체스보드 실제 좌표 생성
pattern_points = np.zeros(
    (np.prod(pattern_size), 3),
    np.float32
)

pattern_points[:, :2] = (
    np.indices(pattern_size)
    .T
    .reshape(-1, 2)
)

# 이미지와 코너 분리
images, corners = zip(*samples)

# 모든 샘플에 대해 동일한 pattern point 사용
object_points = [pattern_points] * len(corners)

# 카메라 캘리브레이션
rms, camera_matrix, dist_coefs, rvecs, tvecs = (
    cv2.calibrateCamera(
        object_points,
        corners,
        images[0].shape[::-1],
        None,
        None
    )
)

# 결과 저장
np.save('camera_mat.npy', camera_matrix)
np.save('dist_coefs.npy', dist_coefs)

# 결과 출력
print('=== Camera Matrix ===')
print(np.load('camera_mat.npy'))

print('\n=== Distortion Coefficients ===')
print(np.load('dist_coefs.npy'))