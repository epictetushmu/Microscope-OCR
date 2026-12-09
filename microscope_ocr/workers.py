"""Camera acquisition and analysis run outside the GUI thread."""

from queue import Empty, Queue
from threading import Event
from time import monotonic

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from .engine import ScanEngine


class AnalysisWorker(QThread):
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, library, parent=None):
        super().__init__(parent)
        self.library = library
        self.jobs = Queue(maxsize=1)
        self.cancellation = Event()

    def submit(self, image, source, settings, roi=None):
        self.cancellation.clear()
        self.jobs.put_nowait((image.copy(), source, dict(settings), roi))

    def cancel(self):
        self.cancellation.set()

    def stop(self):
        self.cancel()
        self.requestInterruption()

    def run(self):
        engine = ScanEngine()
        while not self.isInterruptionRequested():
            try:
                image, source, settings, roi = self.jobs.get(timeout=0.15)
            except Empty:
                continue
            try:
                result = engine.analyze(image, source, settings, roi,
                                        cancelled=self.cancellation.is_set,
                                        progress=self.progress.emit)
                if self.cancellation.is_set():
                    raise InterruptedError()
                self.progress.emit("Saving inspection to your library")
                record = self.library.save(result, settings)
                self.completed.emit(record)
            except InterruptedError:
                self.cancelled.emit()
            except Exception as error:
                self.failed.emit(str(error))
            finally:
                self.jobs.task_done()


class CameraWorker(QThread):
    frame_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, source=0, width=1280, height=720, parent=None, capture_factory=cv2.VideoCapture):
        super().__init__(parent)
        self.source, self.width, self.height = source, width, height
        self.capture_factory = capture_factory

    def run(self):
        capture = None
        try:
            capture = self.capture_factory(self.source)
            if not capture.isOpened():
                raise RuntimeError("Camera could not be opened. Check the device and whether another app is using it.")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.status.emit("Camera connected")
            failed_reads = 0
            last_emitted = 0
            while not self.isInterruptionRequested():
                ok, frame = capture.read()
                if not ok:
                    failed_reads += 1
                    if failed_reads >= 5:
                        raise RuntimeError("Camera stopped sending frames. Reconnect it to continue.")
                    self.msleep(100)
                    continue
                failed_reads = 0
                now = monotonic()
                if now - last_emitted >= 1 / 15:
                    self.frame_ready.emit(frame.copy())
                    last_emitted = now
                self.msleep(5)
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.release()
