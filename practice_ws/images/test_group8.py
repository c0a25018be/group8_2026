import cv2
import numpy as np


def inRangeWrap(hsv, lower, upper):
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    else:
        # 色相が180をまたぐ場合
        lower1 = np.array([0, lower[1], lower[2]])
        upper1 = np.array([upper[0], upper[1], upper[2]])
        lower2 = lower
        upper2 = np.array([179, upper[1], upper[2]])
        return cv2.bitwise_or(
            cv2.inRange(hsv, lower1, upper1),
            cv2.inRange(hsv, lower2, upper2)
        )


def calc_centroid(mask):
    M = cv2.moments(mask)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        s = np.count_nonzero(mask) / (mask.shape[0] * mask.shape[1])
        return cx, cy, s
    return None


def _detect_non_good_defective(
    img,
    min_obj_area_ratio=0.002,
    good_red_ratio_in_obj=0.5,
):
    """
    1つの画面に良品（コーラ缶=赤）と不良品（ペプシ缶など）が同時に映っても、
    物体（輪郭）ごとに赤の割合を判定して不良品だけを検出する。
    """
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    total_pixels = img.shape[0] * img.shape[1]

    # 1. 良品の色（赤：色相170〜179 と 0〜10 をまたぐ）のマスク
    red_lower = np.array([170, 100, 50])
    red_upper = np.array([10, 255, 255])
    red_mask = inRangeWrap(hsv_img, red_lower, red_upper)

    # 2. 有彩色全体（白・黒・グレーの棚や壁を除外）
    colored_lower = np.array([0, 80, 50])
    colored_upper = np.array([179, 255, 255])
    colored_mask = cv2.inRange(hsv_img, colored_lower, colored_upper)

    # 3. 同じ缶のロゴの白帯や隙間を埋めて1つの塊にする
    kernel = np.ones((3, 3), np.uint8)
    merged_mask = cv2.morphologyEx(colored_mask, cv2.MORPH_CLOSE, kernel)

    # 4. 塊（輪郭）ごとにチェック
    contours, _ = cv2.findContours(merged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_defective = None
    max_defective_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        area_ratio = area / total_pixels
        if area_ratio < min_obj_area_ratio:
            continue  # 小さすぎるノイズは無視

        # この塊だけのマスクを作る
        obj_mask = np.zeros(merged_mask.shape, dtype=np.uint8)
        cv2.drawContours(obj_mask, [cnt], -1, 255, thickness=-1)

        # この塊の中にある「有彩色」と「赤」のピクセル数
        obj_colored_pixels = np.count_nonzero(cv2.bitwise_and(colored_mask, obj_mask))
        if obj_colored_pixels == 0:
            continue
        obj_red_pixels = np.count_nonzero(cv2.bitwise_and(red_mask, obj_mask))

        # 塊の中での赤の割合
        red_ratio_in_obj = obj_red_pixels / obj_colored_pixels
        print(f"obj_area={area_ratio:.4f}, red_in_obj={red_ratio_in_obj:.2f}")

        # 良品判定：赤が半分以上ならコーラ缶として無視
        if red_ratio_in_obj >= good_red_ratio_in_obj:
            continue

        # 不良品候補（複数あれば一番大きく映っている＝近いものを優先）
        if area > max_defective_area:
            res = calc_centroid(obj_mask)
            if res is not None:
                x, y, _ = res
                best_defective = (x, y)
                max_defective_area = area

    return best_defective


def d_defective_spot1(img):
    # スポット1の不良品（良品＝赤以外）検知
    return _detect_non_good_defective(img)


def d_defective_spot2(img):
    # スポット2の不良品（良品＝赤以外）検知
    return _detect_non_good_defective(img)


def d_defective_spot3(img):
    # スポット3の不良品（良品＝赤以外）検知
    return _detect_non_good_defective(img)