# Distorting and undistorting points

import cv2
import numpy as np

# calibration 결과 불러오기
camera_matrix = np.load('data/pinhole_calib/camera_mat.npy')
dist_coefs = np.load('data/pinhole_calib/dist_coefs.npy')

# 이미지 불러오기
img = cv2.imread('data/pinhole_calib/img_00.png')

pattern_size = (10, 7)

# 체스보드 코너 찾기
ret, corners = cv2.findChessboardCorners(img, pattern_size)

if not ret:
    print('체스보드 코너를 찾지 못했습니다.')
    exit()

# sub-pixel 단위로 코너 정밀화
criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    1e-3
)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

corners = cv2.cornerSubPix(
    gray,
    corners,
    (10, 10),
    (-1, -1),
    criteria
)

# 왜곡 보정된 정규화 좌표
h_corners = cv2.undistortPoints(
    corners,
    camera_matrix,
    dist_coefs
)

# homogeneous coordinate로 변환
h_corners = np.c_[
    h_corners.squeeze(),
    np.ones(len(h_corners))
]

# 왜곡 없는 좌표를 다시 이미지 평면에 투영
img_pts, _ = cv2.projectPoints(
    h_corners,
    (0, 0, 0),
    (0, 0, 0),
    camera_matrix,
    None
)

# 원본 코너 표시: 초록색
for c in corners:
    pt = tuple(c[0].astype(int))
    cv2.circle(img, pt, 10, (0, 255, 0), 2)

# 왜곡 보정 후 재투영한 코너 표시: 빨간색
for c in img_pts.squeeze().astype(np.float32):
    pt = tuple(c.astype(int))
    cv2.circle(img, pt, 5, (0, 0, 255), 2)

cv2.imshow('undistorted corners', img)
cv2.waitKey()
cv2.destroyAllWindows()

# 다시 왜곡을 적용해서 원래 위치로 재투영
img_pts, _ = cv2.projectPoints(
    h_corners,
    (0, 0, 0),
    (0, 0, 0),
    camera_matrix,
    dist_coefs
)

# 재투영 코너 표시: 하늘색
for c in img_pts.squeeze().astype(np.float32):
    pt = tuple(c.astype(int))
    cv2.circle(img, pt, 2, (255, 255, 0), 2)

cv2.imshow('reprojected corners', img)
cv2.waitKey()
cv2.destroyAllWindows()