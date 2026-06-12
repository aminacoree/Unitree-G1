"""Захват кадра с камеры. Возвращает JPEG-байты, готовые к отправке в VLM."""
import cv2
import config


class Camera:
    def __init__(self, index: int = config.CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Камера {index} не открылась")

    def grab_jpeg(self) -> bytes | None:
        """Снять кадр и закодировать в JPEG. None, если кадр не пришёл."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        return buf.tobytes()

    def close(self):
        self.cap.release()
