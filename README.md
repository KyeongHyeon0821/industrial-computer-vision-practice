# Industrial Computer Vision Practice

This repository contains practice codes completed during the **Industrial Computer Vision** course.

The examples cover fundamental computer vision techniques using OpenCV, including image enhancement, segmentation, feature extraction, image transformation, object detection, and camera calibration.

## Contents

| No | File | Topic |
|:--:|------|-------|
| 01 | `01_image_loading.py` | Image loading |
| 02 | `02_grayscale_display.py` | Grayscale image conversion |
| 03 | `03_image_noise.py` | Image noise generation |
| 04 | `04_unsharp_mask.py` | Image sharpening using unsharp masking |
| 05 | `05_frequency_filtering.py` | Frequency domain filtering |
| 06 | `06_morphological_filter.py` | Morphological operations |
| 07 | `07_contour_detection.py` | Contour detection |
| 08 | `08_connected_components.py` | Connected component labeling |
| 09 | `09_image_moments.py` | Image moments |
| 10 | `10_kmeans_segmentation.py` | K-means image segmentation |
| 11 | `11_watershed_segmentation.py` | Watershed segmentation |
| 12 | `12_grabcut_segmentation.py` | GrabCut segmentation |
| 13 | `13_corner_detection.py` | Harris corner detection |
| 14 | `14_feature_matching.py` | Feature matching |
| 15 | `15_scale_invariant_keypoints.py` | Scale-invariant feature detection |
| 16 | `16_descriptor_matching.py` | Descriptor matching |
| 17 | `17_ransac_matching.py` | RANSAC feature matching |
| 18 | `18_bow_image_descriptor.py` | Bag of Visual Words |
| 19 | `19_affine_perspective_transform.py` | Affine and perspective transformation |
| 20 | `20_lucas_kanade_tracking.py` | Lucas-Kanade optical flow |
| 21 | `21_panorama_stitching.py` | Panorama image stitching |
| 22 | `22_camera_calibration.py` | Camera calibration |
| 23 | `23_camera_undistortion.py` | Image undistortion |
| 24 | `24_hog_pedestrian_detection.py` | HOG pedestrian detection |
| 25 | `25_face_detection.py` | Haar cascade face detection |
| 26 | `26_aruco_detection.py` | ArUco marker detection |

## Sample Results

| Unsharp Mask | K-means Segmentation |
|:---:|:---:|
| <img src="./images/result_unsharp_mask.png" width="420"> | <img src="./images/result_kmeans_segmentation.png" width="420"> |

| GrabCut Segmentation | Scale-Invariant Keypoints |
|:---:|:---:|
| <img src="./images/result_grabcut_segmentation.png" width="420"> | <img src="./images/result_scale_invariant_keypoints.png" width="420"> |

| Panorama Stitching | HOG Pedestrian Detection |
|:---:|:---:|
| <img src="./images/result_panorama_stitching.png" width="420"> | <img src="./images/result_hog_pedestrian_detection.png" width="420"> |

## Environment

- Python 3.9
- OpenCV
- NumPy
- SciPy
- Matplotlib

## Notes

- Examples are based on classroom exercises for the Industrial Computer Vision course.
- Most examples were implemented using OpenCV.
- Sample images and videos required to run the examples are included in the `data` directory.
