import cv2
import numpy as np

MIN_AREA_RATIO = 0.0007
MAX_AREA_RATIO = 0.08
GOOD_CORR_THRESHOLD = 0.08

REF_PATHS = [
    "/project/resource/model_editor_models/Coke/thumbnails/1.png",
    "/project/resource/model_editor_models/Coke/thumbnails/2.png",
    "/project/resource/model_editor_models/Coke/thumbnails/3.png",
    "/project/resource/model_editor_models/Coke/thumbnails/4.png",
    "/project/resource/model_editor_models/Coke/thumbnails/5.png",
]

LOWER = np.array([0, 80, 50])
UPPER = np.array([179, 255, 255])

def make_hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    hist = cv2.calcHist([hsv], [0, 1], mask, [36, 32], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()

# 起動時に見本5枚のヒストグラムを先に作っておく
REF_HISTS = [make_hist(cv2.imread(p)) for p in REF_PATHS]

def d_defective(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_area = (-1, -1), 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        ratio = area / (img.shape[0] * img.shape[1])
        if not (MIN_AREA_RATIO <= ratio <= MAX_AREA_RATIO) or area <= best_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        obj_hist = make_hist(img[y:y+h, x:x+w])
        best_corr = max(cv2.compareHist(obj_hist, ref, cv2.HISTCMP_CORREL) for ref in REF_HISTS)

        if best_corr < GOOD_CORR_THRESHOLD:
            best = (x + w // 2, y + h // 2)
            best_area = area

    return best

d_defective_spot1 = d_defective_spot2 = d_defective_spot3 = d_defective

