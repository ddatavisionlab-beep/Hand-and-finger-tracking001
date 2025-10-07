from __future__ import annotations

from typing import Iterator
import cv2


class VideoCaptureContext:
    def __init__(self, camera_index: int) -> None:
        self.camera_index = camera_index
        self.cap = None

    def __enter__(self) -> "VideoCaptureContext":
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("Не удалось открыть камеру")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

    def frames(self) -> Iterator["cv2.Mat"]:
        assert self.cap is not None
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            idx += 1
            yield frame


