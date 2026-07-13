# Tracking keypoints between frames Lucas-Kanade algorithm

import cv2
import numpy as np

# 비디오 파일 읽기 (경로는 본인의 환경에 맞게 수정하세요)
video = cv2.VideoCapture('data/traffic.mp4')
prev_pts = None
prev_gray_frame = None
tracks = None

while True:
    retval, frame = video.read()
    if not retval:
        break
    
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    if prev_pts is not None:
        # 루카스-카나데 광학 흐름 계산
        pts, status, errors = cv2.calcOpticalFlowPyrLK(
            prev_gray_frame, gray_frame, prev_pts, None, winSize=(15, 15), maxLevel=5,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # 추적에 성공한 점들만 선택
        good_pts = pts[status == 1]
        
        if tracks is None:
            tracks = good_pts
        else:
            # 궤적 쌓기
            tracks = np.vstack((tracks, good_pts))
            
        # 추적된 지점들에 초록색 원 그리기
        for p in tracks:
            cv2.circle(frame, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
            
    else:
        # 추적할 특징점 초기화 (Good Features To Track)
        pts = cv2.goodFeaturesToTrack(gray_frame, 500, 0.05, 10)
        pts = pts.reshape(-1, 1, 2)
        
    # 이전 프레임 정보 업데이트
    prev_pts = pts
    prev_gray_frame = gray_frame
    
    cv2.imshow('frame', frame)
    
    # 키 입력 처리
    key = cv2.waitKey() & 0xff
    if key == 27: # ESC 키를 누르면 종료
        break
    if key == ord('c'): # 'c' 키를 누르면 추적 데이터 초기화
        tracks = None
        prev_pts = None

cv2.destroyAllWindows()