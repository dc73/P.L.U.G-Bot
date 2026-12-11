"""Check visible demo tablets in a near-vertical v3 overhead camera snapshot."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import layout as L

# Hue on OpenCV's 0–179 scale for the red, blue, purple and green demo tokens.
HUE = dict(A=1, B=102, C=141, D=56)


def observe(frame):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(frame)
    markers = {int(i[0]): pts[0].mean(axis=0) for i, pts in zip(ids, corners)} if ids is not None else {}
    if not L.TRAY_TAGS.keys() <= markers.keys():
        raise ValueError("Both tray tags must be visible. Park the arm clear of the overhead camera.")
    direction = (markers[11] - markers[10]) / (L.TRAY_TAGS[11][0] - L.TRAY_TAGS[10][0])
    scale = np.linalg.norm(direction)
    radius = L.TABLET_RADIUS * scale
    half = round(min(L.WELL_INNER) * scale / 2)
    if radius < 2:
        raise ValueError("Tablet image too small to verify")
    result = {}
    for day, well in zip(L.DAY_TAGS, L.WELLS):
        x, y = np.rint(markers[10] + (well[0] - L.TRAY_TAGS[10][0]) * direction).astype(int)
        roi = frame[y-half:y+half, x-half:x+half]
        if roi.shape[:2] != (2*half, 2*half):
            raise ValueError(f"Incomplete view of {day}")
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 105, 70), (179, 255, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        tokens = []
        for index, (_, _, width, height, area) in enumerate(stats[1:], 1):
            ratio = area / (np.pi * radius**2)
            if ratio < .20:
                continue
            if not .45 <= ratio <= 1.65 or max(width, height) > 3*radius:
                tokens.append("?")
                continue
            hues = hsv[:, :, 0][labels == index].astype(float)
            errors = {key: np.median(abs((hues - hue + 90) % 180 - 90)) for key, hue in HUE.items()}
            letter = min(errors, key=errors.get)
            tokens.append(letter if errors[letter] < 15 else "?")
        result[day] = tokens
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--schedule", default="ABCDABC")
    args = parser.parse_args()
    frame = cv2.imread(args.image)
    if frame is None or len(args.schedule) != 7 or set(args.schedule) - HUE.keys():
        parser.error("Expected a readable image and seven letters A–D")
    try:
        seen = observe(frame)
    except ValueError as error:
        parser.error(str(error))
    passed = all(seen[day] == [letter] for day, letter in zip(L.DAY_TAGS, args.schedule))
    print(json.dumps({"passed": passed, "observed": seen}))
    sys.exit(0 if passed else 1)
