"""Desktop preview for segmentation, mask refinement, and chip OCR."""

from pathlib import Path
from queue import Empty, Queue
import shutil
from threading import Thread
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from chip_pipeline import (
    ChipDetector, DEFAULT_MODEL, ROOT, YOLOE_MODEL, annotate, load_image,
    read_chip_text, save_results,
)


class ObjectDetectorApp:
    def __init__(self, root):
        self.root = root
        root.title("Microscope OCR — Segmentation + Geometry")
        self.image = None
        self.path = None
        self.chips = []
        self.detector = None
        self.detector_key = None
        self.queue = Queue()

        controls = ttk.Frame(root, padding=10)
        controls.pack(fill=tk.X)
        self.select_button = ttk.Button(controls, text="Select Image", command=self.load_image)
        self.select_button.grid(row=0, column=0, padx=4)
        self.detect_button = ttk.Button(controls, text="Segment + Crop", command=self.detect_objects, state=tk.DISABLED)
        self.detect_button.grid(row=0, column=1, padx=4)
        self.histogram_button = ttk.Button(controls, text="Histogram", command=self.show_histogram, state=tk.DISABLED)
        self.histogram_button.grid(row=0, column=2, padx=4)
        self.save_button = ttk.Button(controls, text="Save Results", command=self.save, state=tk.DISABLED)
        self.save_button.grid(row=0, column=3, padx=4)

        settings = ttk.Frame(root, padding=(10, 0, 10, 10))
        settings.pack(fill=tk.X)
        ttk.Label(settings, text="Model weights").grid(row=0, column=0, sticky="w")
        self.model = tk.StringVar(value=str(DEFAULT_MODEL))
        self.model_entry = ttk.Entry(settings, textvariable=self.model, width=65)
        self.model_entry.grid(row=0, column=1, columnspan=3, sticky="ew")
        ttk.Label(settings, text="Mode").grid(row=1, column=0, sticky="w")
        self.mode = ttk.Combobox(settings, state="readonly", width=30,
                                 values=("FastSAM + geometry", "YOLOE-26 visual example", "YOLOE-26 text", "Custom trained YOLO"))
        self.mode.current(0)
        self.mode.grid(row=1, column=1, sticky="w")
        self.mode.bind("<<ComboboxSelected>>", self.change_mode)
        ttk.Label(settings, text="Confidence").grid(row=1, column=2, padx=5)
        self.confidence = ttk.Entry(settings, width=6)
        self.confidence.insert(0, "0.4")
        self.confidence.grid(row=1, column=3, sticky="w")
        ttk.Label(settings, text="Text prompts (comma separated)").grid(row=2, column=0, sticky="w")
        self.prompts = ttk.Entry(settings, width=65)
        self.prompts.insert(0, "integrated circuit, microchip")
        self.prompts.grid(row=2, column=1, columnspan=3, sticky="ew")
        self.ocr = tk.BooleanVar(value=False)
        self.ocr_button = ttk.Checkbutton(settings, text="Read markings with Tesseract", variable=self.ocr)
        self.ocr_button.grid(row=3, column=1, sticky="w")
        if shutil.which("tesseract") is None:
            self.ocr_button.config(state=tk.DISABLED)
            ttk.Label(settings, text="Install tesseract-ocr to enable OCR").grid(row=4, column=1, sticky="w")
        settings.columnconfigure(1, weight=1)

        self.preview = ttk.Label(root)
        self.preview.pack(padx=10, pady=5)
        self.status = tk.StringVar(value="Select an image. Green: mask; blue: outer rectangle; red: OCR crop.")
        ttk.Label(root, textvariable=self.status, wraplength=800, padding=10).pack(fill=tk.X)
        self.root.after(100, self.poll_results)

    def change_mode(self, _event=None):
        mode = self.mode.current()
        if mode == 0:
            self.model.set(str(DEFAULT_MODEL))
            value = "0.4"
        elif mode in (1, 2):
            self.model.set(str(YOLOE_MODEL))
            value = "0.15"
        else:
            value = "0.4"
        self.confidence.delete(0, tk.END)
        self.confidence.insert(0, value)

    def display_image(self, image):
        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        preview.thumbnail((800, 500))
        self.photo = ImageTk.PhotoImage(preview)
        self.preview.config(image=self.photo)

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.avif")])
        if not path:
            return
        try:
            image = load_image(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot load image", str(error))
            return
        self.path, self.image, self.chips = Path(path), image, []
        self.display_image(image)
        self.detect_button.config(state=tk.NORMAL)
        self.histogram_button.config(state=tk.NORMAL)
        self.save_button.config(state=tk.DISABLED)
        self.status.set(f"Loaded {self.path.name}. FastSAM selects a prominent dark rectangular candidate.")

    def set_busy(self, busy):
        for widget in (self.select_button, self.detect_button, self.histogram_button,
                       self.model_entry, self.confidence, self.prompts):
            widget.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.mode.config(state=tk.DISABLED if busy else "readonly")
        self.save_button.config(state=tk.DISABLED if busy else tk.NORMAL)
        if shutil.which("tesseract"):
            self.ocr_button.config(state=tk.DISABLED if busy else tk.NORMAL)

    def detect_objects(self):
        if self.image is None:
            return
        try:
            confidence = float(self.confidence.get())
            if not 0 < confidence <= 1:
                raise ValueError("Confidence must be greater than 0 and at most 1")
            model = str(Path(self.model.get()).expanduser().resolve())
            mode = self.mode.current()
            prompts = [text.strip() for text in self.prompts.get().split(",") if text.strip()] if mode == 2 else None
            if mode == 2 and not prompts:
                raise ValueError("Enter at least one text prompt")
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error))
            return
        image, use_ocr = self.image.copy(), self.ocr.get()
        self.set_busy(True)
        self.status.set("Segmenting… first use downloads model weights. The window remains responsive.")

        def work():
            started = perf_counter()
            try:
                key = (model, mode, tuple(prompts or []))
                if self.detector_key != key:
                    self.detector = None  # Release the previous model before loading another.
                    self.detector_key = None
                    options = dict(prompts=prompts)
                    if mode == 3:
                        options["reference"] = None
                    self.detector = ChipDetector(model, **options)
                    self.detector_key = key
                chips = self.detector.detect(image, confidence)
                if use_ocr:
                    for chip in chips:
                        read_chip_text(chip)
                self.queue.put((chips, perf_counter() - started, None))
            except Exception as error:
                self.queue.put((None, 0, str(error)))

        Thread(target=work, daemon=True).start()

    def poll_results(self):
        try:
            chips, elapsed, error = self.queue.get_nowait()
        except Empty:
            pass
        else:
            self.set_busy(False)
            if error:
                self.save_button.config(state=tk.DISABLED)
                self.status.set(f"Segmentation failed: {error}")
                messagebox.showerror("Segmentation failed", error)
            else:
                self.chips = chips
                self.display_image(annotate(self.image, chips))
                self.status.set(f"{len(chips)} candidate(s) in {elapsed:.2f}s. Mask confidence is not component identification confidence."
                                if chips else "No candidate found. Try another image, a different model, or a lower confidence threshold.")
                if chips:
                    self.show_crops()
        self.root.after(100, self.poll_results)

    def show_crops(self):
        window = tk.Toplevel(self.root)
        window.title("Straightened chip crops")
        window.photos = []
        for i, chip in enumerate(self.chips[:12]):
            image = Image.fromarray(cv2.cvtColor(chip.crop, cv2.COLOR_BGR2RGB))
            image.thumbnail((360, 240))
            photo = ImageTk.PhotoImage(image)
            window.photos.append(photo)
            panel = ttk.Frame(window, padding=10)
            panel.grid(row=i // 3, column=i % 3)
            ttk.Label(panel, text=f"{i + 1}: {chip.label}").pack()
            ttk.Label(panel, image=photo).pack()
            ttk.Label(panel, text=chip.text or "", wraplength=360).pack()

    def show_histogram(self):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        window = tk.Toplevel(self.root)
        window.title("Grayscale histogram")
        figure = Figure(figsize=(5, 4))
        axes = figure.add_subplot(111)
        axes.plot(cv2.calcHist([gray], [0], None, [256], [0, 256]), color="black")
        axes.set(xlim=(0, 256), xlabel="Pixel intensity", ylabel="Frequency")
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack()
        ttk.Label(window, text=f"Min {gray.min()} · Max {gray.max()} · Mean {gray.mean():.1f} · Std {gray.std():.1f} · Median {np.median(gray):.1f}").pack()

    def save(self):
        directory = filedialog.askdirectory(initialdir=str(ROOT), title="Choose output folder")
        if directory:
            try:
                destination = save_results(Path(directory) / self.path.name, self.image, self.chips,
                                           source=str(self.path), model=str(self.detector.model.ckpt_path))
            except (OSError, ValueError) as error:
                messagebox.showerror("Cannot save results", str(error))
                return
            self.status.set(f"Saved masks, crops, annotated image, and results.json to {destination}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectorApp(root)
    root.mainloop()
