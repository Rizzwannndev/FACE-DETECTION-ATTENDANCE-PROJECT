"""Drawing for the live window. Kept separate so the benchmark can time it."""

import os

import cv2
import numpy as np

from pipeline import BASE_DIR

BG_PATH = os.path.join(BASE_DIR, "image.png")
FEED_Y, FEED_X, FEED_W, FEED_H = 100, 110, 640, 480


def load_background():
    bg = cv2.imread(BG_PATH)
    if bg is None:
        bg = np.zeros((FEED_Y + FEED_H + 90, FEED_X + FEED_W + 99, 3), np.uint8)
    return bg


def _timer_text(res):
    if res.state == "recognized":
        return f"Recognized in: {res.elapsed:.2f}s", (0, 255, 0)
    if res.state == "recognizing":
        return f"Recognizing: {res.elapsed:.2f}s", (0, 200, 255)
    return "Waiting for face", (200, 200, 200)


def render(frame, res, bg, fps=None):
    """Draws onto `frame` in place and pastes it into `bg`. Only the label strip
    is alpha-blended (not the whole frame), and the frame is resized only if its
    size differs from the 640x480 slot."""
    for (x, y, w, h) in res.boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        y0 = max(0, y - 40)
        strip = frame[y0:y, x:x + w]
        if strip.size:
            strip[:] = (strip * 0.4).astype(np.uint8)
        cv2.putText(frame, res.label, (x, max(15, y - 12)), cv2.FONT_HERSHEY_DUPLEX, 0.82, (255, 255, 255), 1)

    text, color = _timer_text(res)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (8, 8), (18 + tw, 30 + th), (0, 0, 0), -1)
    cv2.putText(frame, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if fps is not None:
        cv2.putText(frame, f"{fps:.0f} fps", (frame.shape[1] - 80, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if frame.shape[1] != FEED_W or frame.shape[0] != FEED_H:
        frame = cv2.resize(frame, (FEED_W, FEED_H))
    bg[FEED_Y:FEED_Y + FEED_H, FEED_X:FEED_X + FEED_W] = frame
    return bg


def render_baseline(frame, res, bg):
    """The original drawing code (full-frame copy + addWeighted per face, unconditional resize)."""
    for (x1, y1, w1, h1) in res.boxes:
        cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (0, 255, 0), 2)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1 - 40), (x1 + w1, y1), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, res.label, (x1, y1 - 12), cv2.FONT_HERSHEY_DUPLEX, 0.82, (255, 255, 255), 1)
    text, color = _timer_text(res)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (8, 8), (18 + tw, 30 + th), (0, 0, 0), -1)
    cv2.putText(frame, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    frame_resized = cv2.resize(frame, (640, 480))
    bg[100:100 + 480, 110:110 + 640] = frame_resized
    return bg
