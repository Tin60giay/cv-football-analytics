"""Render an ellipse-style preview from saved CSV and original SoccerNet frames.

No inference. Labels are tracker IDs, not jersey numbers. No speed estimates.
Run: py outputs/project_review_2026-10-12/render_overlay_preview.py --frame 250
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", default="SNMOT-139")
    parser.add_argument("--frame", type=int, default=250, help="zero-based CSV frame")
    parser.add_argument("--no-ids", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    root = out.parents[1]
    pred = pd.read_csv(root / "ket_qua_video/ket_qua_video" / f"{args.seq}_boxes.csv")
    with zipfile.ZipFile(root / "data/SoccerNet/tracking/test.zip") as z:
        data = z.read(f"test/{args.seq}/img1/{args.frame + 1:06d}.jpg")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, "Unable to decode source frame"
    for row in pred[pred.frame == args.frame].itertuples():
        x1, y1, x2, y2 = map(int, (row.x1, row.y1, row.x2, row.y2))
        cx, width = (x1 + x2) // 2, x2 - x1
        if row.cls == "ball":
            top = y1 - 12
            triangle = np.array([[cx - 8, top - 15], [cx + 8, top - 15], [cx, top]])
            cv2.drawContours(img, [triangle], 0, (255, 255, 255), -1)
            cv2.drawContours(img, [triangle], 0, (0, 0, 0), 1)
            continue
        color = {0: (255, 255, 0), 1: (255, 0, 255)}.get(row.team, (170, 170, 170))
        color = {"referee": (0, 255, 255), "goalkeeper": (0, 140, 255)}.get(row.cls, color)
        axes = max(10, int(width * .65)), max(4, int(width * .18))
        cv2.ellipse(img, (cx, y2), axes, 0, -45, 235, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.ellipse(img, (cx, y2), axes, 0, -45, 235, color, 3, cv2.LINE_AA)
        if row.cls == "player" and not args.no_ids:
            label = str(row.track_id)
            tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0]
            cv2.rectangle(img, (cx - tw // 2 - 4, y2 + 7), (cx + tw // 2 + 4, y2 + 25), color, -1)
            cv2.putText(img, label, (cx - tw // 2, y2 + 21), cv2.FONT_HERSHEY_SIMPLEX, .48,
                        (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 45), (22, 22, 22), -1)
    cv2.putText(img, "Overlay preview | A: cyan | B: pink | referee: yellow | goalkeeper: orange | label = tracker ID",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
    dst = out / f"{args.seq}_ellipse_f{args.frame}.jpg"
    assert cv2.imwrite(str(dst), img), "Unable to save preview"
    print(dst)


if __name__ == "__main__":
    main()
