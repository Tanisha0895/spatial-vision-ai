"""
drawing.py - Draws boxes, the 3x3 grid and labels on frames. Needs only OpenCV (no torch),
so the lightweight client can use it without installing the AI models.
"""
import cv2

COLORS = {  # BGR
    "VERY CLOSE": (0, 0, 255),
    "MID RANGE": (0, 255, 255),
    "FAR AWAY": (0, 200, 0),
}


def draw(frame, detections):
    """Draw the 3x3 grid and every detection onto the frame (in place) and return it."""
    h, w = frame.shape[:2]
    for k in (1, 2):  # 3x3 grid lines
        cv2.line(frame, (k * w // 3, 0), (k * w // 3, h), (200, 200, 200), 1)
        cv2.line(frame, (0, k * h // 3), (w, k * h // 3), (200, 200, 200), 1)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = COLORS[d["status"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, tuple(d["center"]), 4, (255, 255, 255), -1)
        dist = f"{d['meters']:.1f} m" if "meters" in d else str(int(d["depth_val"]))
        tag = f"{d['label']} | {d['grid']} | {d['status']} ({dist})"
        cv2.putText(frame, tag, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if d.get("facing"):
            face = f"facing {d['facing']}" + (f", head {d['head']}" if d.get("head") else "") \
                + (f", {d['gender'].lower()}" if d.get("gender") else "")
            cv2.putText(frame, face, (x1, min(y2 + 16, h - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def heatmap(depth):
    """Raw MiDaS depth -> Inferno colour image (bright = close)."""
    norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
