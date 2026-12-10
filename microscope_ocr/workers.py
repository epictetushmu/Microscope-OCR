"""Camera acquisition and analysis run outside the GUI thread."""

from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event
from time import monotonic

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from .engine import ScanEngine, ChipNotFoundError
from .datasheets import lookup_datasheet
from .resistors import read_smd_marking, suggest_bands


@dataclass(frozen=True)
class RegionRead:
    ref: str
    revision: int
    kind: str
    region: object
    band_count: int
    detected_crop: object = None


@dataclass(frozen=True)
class RegionQueue:
    image: object
    regions: tuple[RegionRead, ...]
    settings: dict


class DatasheetWorker(QThread):
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, library, scan_id, part, parent=None, *, component=None):
        super().__init__(parent)
        self.library, self.scan_id, self.part = library, scan_id, part
        self.component = component
        self.was_cancelled = False

    def run(self):
        try:
            result = lookup_datasheet(self.part, self.library.root / "datasheets",
                                      cancelled=self.isInterruptionRequested, progress=self.progress.emit)
            if self.isInterruptionRequested():
                self.was_cancelled = True
                return
            if result.path is not None:
                self.library.attach_datasheet(self.scan_id, self.part, result.path, result.url, component=self.component)
            self.completed.emit(result)
        except InterruptedError:
            self.was_cancelled = True
        except Exception as error:
            self.failed.emit(str(error))


class AnalysisWorker(QThread):
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    detection_ready = pyqtSignal(object)
    detection_finished = pyqtSignal()
    detection_missing = pyqtSignal()
    region_ready = pyqtSignal(object, object)
    region_failed = pyqtSignal(object, str)
    readings_finished = pyqtSignal()

    def __init__(self, library, parent=None):
        super().__init__(parent)
        self.library = library
        self.jobs = Queue(maxsize=1)
        self.cancellation = Event()

    def submit(self, image, source, settings, roi=None, *, preview_only=False):
        self.cancellation.clear()
        self.jobs.put_nowait((image.copy(), source, dict(settings), roi, preview_only))

    def read_regions(self, image, regions, settings):
        self.cancellation.clear()
        self.jobs.put_nowait(RegionQueue(image, tuple(regions), dict(settings)))

    def cancel(self):
        self.cancellation.set()

    def stop(self):
        self.cancel()
        self.requestInterruption()

    def _read_regions(self, job):
        from .ocr import recognize_text

        for index, request in enumerate(job.regions, 1):
            if self.cancellation.is_set():
                raise InterruptedError()
            prefix = f"{request.ref} · {index}/{len(job.regions)}"

            def progress(text):
                self.progress.emit(f"{prefix} · {text}")

            try:
                crop = request.detected_crop
                if crop is None:
                    crop = request.region.crop(job.image)
                progress("Reading color bands" if request.kind == "THT" else "Reading marking")
                if request.kind == "THT":
                    result = suggest_bands(crop, request.band_count)
                else:
                    reader = read_smd_marking if request.kind == "SMD" else recognize_text
                    result = reader(crop, settings=job.settings, cancelled=self.cancellation.is_set, progress=progress)
                if self.cancellation.is_set():
                    raise InterruptedError()
                self.region_ready.emit(request, result)
            except InterruptedError:
                raise
            except Exception as error:
                self.region_failed.emit(request, str(error))
        self.readings_finished.emit()

    def run(self):
        engine = ScanEngine()
        while not self.isInterruptionRequested():
            try:
                job = self.jobs.get(timeout=0.15)
            except Empty:
                continue
            try:
                if isinstance(job, RegionQueue):
                    self._read_regions(job)
                    continue
                image, source, settings, roi, preview_only = job
                if preview_only:
                    preview = engine.locate(image, source, settings, roi,
                                            cancelled=self.cancellation.is_set,
                                            progress=self.progress.emit)
                    if self.cancellation.is_set():
                        raise InterruptedError()
                    self.detection_ready.emit(preview)
                    self.detection_finished.emit()
                    continue

                def publish_detection(preview):
                    if not self.cancellation.is_set():
                        self.detection_ready.emit(preview)
                result = engine.analyze(image, source, settings, roi,
                                        cancelled=self.cancellation.is_set,
                                        progress=self.progress.emit,
                                        on_detection=publish_detection, stop_without_box=True)
                if self.cancellation.is_set():
                    raise InterruptedError()
                self.progress.emit("Saving inspection to your library")
                record = self.library.save(result, settings)
                self.completed.emit(record)
            except ChipNotFoundError:
                self.detection_missing.emit()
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
