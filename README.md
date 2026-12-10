# Microscope OCR

A local desktop workbench for inspecting electronic components. Capture a
microscope frame or open a photo, box the parts you want to inspect, and keep the
readings, crops, notes, and datasheets together.

![Microscope OCR showing a confirmed SN74LS08N chip, its editable marking, and the straightened crop](docs/screenshots/23-chip-review.png)

## Open the workbench

```bash
./run.sh
```

See [Setup](#setup) for a fresh machine. To add the app to your Linux application menu,
run `.venv/bin/python install-desktop.py`. The launcher uses this checkout's
virtual environment and can start from any directory.

```bash
./run.sh --image images/img2.jpg
./run.sh --data-dir /path/to/inspection-library
```

## Inspect a frame

1. **Open** a photo (`Ctrl+O`) or use **Camera** to connect your microscope.
   Choose the device and resolution in **Settings**. **Capture** (`Space`) freezes
   a frame. The **Live** tab keeps the camera feed available.
2. **Add a box** with `R` or the button in the toolbar. Its dropdown sets the type
   for the next box. The inspector lets you change a selected box's type.

   | Type | What Read does | What to check |
   | --- | --- | --- |
   | **IC** | Runs Tesseract on the marking crop | Review the suggested part number and edit the marking. |
   | **THT** | Suggests resistor color bands | Choose 3–6 bands, correct each color, and reverse the band order if needed. |
   | **SMD** | Runs OCR for short resistor codes | Review or type the code. The app decodes 3- and 4-digit, R-decimal, EIA-96, and zero-ohm markings. |

3. Select a box on the image or in the component list. Drag its body to move it,
   a square corner to resize it, or the round handle to rotate it. Hold **Shift**
   to snap rotation to 15°. The angle field in the inspector accepts a precise
   value. The **Crop** tab shows the straightened selection.
4. **Read** (`F5`) reads the selected crop. **Read pending boxes** in the Read
   dropdown queues every unconfirmed box. Use **Confirm** after reviewing the
   result, or **Mark unread** for an unfinished part. Editing the input clears
   confirmation. Moving, rotating, or resizing a box also clears its old reading.
5. Add a name or board notes with **Notes**. **Save** (`Ctrl+S`) saves everything
   on the image, including unread boxes. Reopen the inspection from the library
   to continue. Changes to a saved inspection create a new revision in the library.

The main controls stay in place as you select different component types.
**Library** collapses the search panel and **Hide list** gives the image more height.
Scroll to zoom and drag empty space to pan. **Fit** restores the whole frame.
Delete removes the selected box when the canvas has focus.

The band and chip-code calculations use the [Vishay color chart](https://www.vishay.com/docs/20143/colorcod.pdf)
and [Yageo SMD marking guide](https://yageogroup.com/content/Resource%20Library/Product%20Guide-Catalog/yageo_PYu-R_Marking_3_19050818_924.pdf).
The resistor inspector displays tolerance when the color code includes it.

### Capture switches

| Control | Behavior |
| --- | --- |
| **Find chip ON** | Capture finds a likely chip body and displays the editable box and crop. |
| **Find chip OFF** | Capture freezes the image for manual boxes. Read on an unboxed image uses the full frame. |
| **After capture MANUAL** | Review the detected box. F5 reads the crop already on screen. |
| **After capture AUTO** | Proceed from the captured box to OCR and save a draft with the suggestion. |

**Find chip in frame** in the Read menu runs detection again when you want a
fresh automatic box. When detection misses, the app leaves the frame available
for a hand-drawn box or a mask adjustment. The detector proposes the strongest
chip candidate. Add other chips or resistors manually on the same frame.

| Chip box before OCR | Multiple parts and a rotated SMD crop |
| --- | --- |
| [![Captured chip box and crop displayed before reading](docs/screenshots/22-chip-box-ready.png)](docs/screenshots/22-chip-box-ready.png) | [![Mixed IC, THT, and SMD selections in one saved draft](docs/screenshots/20-multiple-resistors.png)](docs/screenshots/20-multiple-resistors.png) |

[![THT band controls, straightened crop, and visible Confirm button at laptop size](docs/screenshots/21-rotated-tht-box.png)](docs/screenshots/21-rotated-tht-box.png)

The chip view uses a bundled photograph. The mixed view uses a test composition
with a bundled chip photograph and generated resistor examples. Both examples
show the actual desktop app at 1366 × 768.

### Image adjustments

**Image tools** (`Ctrl+I`) opens the preview for the selected crop. The text
controls include brightness, contrast, noise filtering, polarity, adaptive
threshold, and rotation. **Inspect → Adjust chip mask** opens the full frame with
the dark/gray mask controls. **Apply + analyze now** processes the new settings.

[![Chip mask thresholds and their live pixel overlay](docs/screenshots/24-workbench-mask-tools.png)](docs/screenshots/24-workbench-mask-tools.png)
[![Text image settings with the OCR input preview](docs/screenshots/25-workbench-text-tools.png)](docs/screenshots/25-workbench-text-tools.png)

| Camera and model settings | Live tab |
| --- | --- |
| [![Camera, resolution, segmentation, and compute settings](docs/screenshots/26-workbench-settings.png)](docs/screenshots/26-workbench-settings.png) | [![Live tab with the camera disconnected](docs/screenshots/27-workbench-live.png)](docs/screenshots/27-workbench-live.png) |

### Datasheets and export

Select a confirmed IC and click **Find PDF**. The app checks AllDataSheet first
and follows links for the matching part. If a PDF can be fetched, it opens and is
saved with that component and part number. Direct manufacturer PDFs can also be
used when the site cannot serve the file. The browser fallback opens the matching
AllDataSheet page when available or its search for the selected part. The
**AllDataSheet ↗** button opens the site directly.

**Export** saves the current inspection to a folder. A draft can be exported
with its review states intact.

```text
inspection-<id>/
├── original.png
├── annotated.png
├── components.csv
├── components/
│   ├── U1-crop.png
│   ├── U1-ocr.png
│   └── R1-crop.png
├── datasheets/           # PDFs saved for components in this inspection
└── results.json
```

The component CSV contains one row per box with its type, review status, reading,
angle, and paths to the available artifacts. **File → Export library CSV**
exports the index of saved inspections. Earlier chip and resistor scans open
in the same workbench. **File → Analyze image folder** is available for batch
chip OCR.

Automatic chip selections also keep their original segmentation masks in the
inspection and export. The **Mask** tab shows the one for the selected box.

### Local data and screenshots

The default library is `$XDG_DATA_HOME/microscope-ocr`, or
`~/.local/share/microscope-ocr`. Back up this directory to preserve the SQLite
index, original images, per-component crops, saved PDFs, and preferences.
**File → Open library folder** opens it.

Regenerate the current screenshots with a temporary library:

```bash
.venv/bin/python scripts/capture_readme.py
.venv/bin/python scripts/capture_resistor_board.py
```

The desktop uses PyQt6 widgets and bundled [Lucide icons](assets/lucide/LICENSE).
Both the app and the icon assets run from the checkout.

## Current pipeline

1. Segment the image with FastSAM/YOLO weights, or use the dark/gray mask strategy.
2. With FastSAM, rank masks by size, rectangularity, darkness, and low color
   saturation. Select the strongest candidate, rejecting small regions and masks
   spanning three or more image edges.
3. Optionally refine the neural mask with the adjustable dark/gray mask. Keep the
   main component and fill holes.
4. Fit a rotated rectangle and deskew the image and mask.
5. Find the largest rectangle fully inside the inset mask using a linear-time
   histogram/stack algorithm. This replaces the old brute-force corner search.
6. Run Tesseract with the selected filtering, polarity, rotation, and character
   options. Compare grayscale/contrast/threshold variants, plus adaptive
   thresholding when enabled. Part numbers are not passed through a spell checker.

The overlay shows the mask in green, the outer rectangle in blue, and the final
crop in red. Saved results include the original-resolution mask, straightened
crop, annotated image, and JSON with coordinates and scores.

### Which model?

| Mode | Purpose and limitations |
| --- | --- |
| **FastSAM + geometry (default)** | Class-agnostic, YOLOv8-based segmentation. Picks one prominent dark rectangular **candidate** per image. It does not identify a component semantically. Intended for microscope close-ups with one main chip. |
| **YOLOE-26 visual example** | Uses `images/img2.jpg` and a reference box as an example. Experimental: missed most other sample chips in local testing. |
| **YOLOE-26 text** | Open-vocabulary prompts such as “integrated circuit”. Experimental: both the small and large models missed chips and produced false detections locally. |
| **Custom trained YOLO** | Loads your own segmentation checkpoint, including a chip-trained YOLO26 model. No trained chip checkpoint or labeled training dataset is included. |

[YOLO26](https://docs.ultralytics.com/models/yolo26/) is the current Ultralytics
model family. Standard COCO-pretrained weights do not include an IC class.
[YOLOE](https://docs.ultralytics.com/models/yoloe/) supports new concepts through
prompts, but the latest architecture alone did not provide reliable chip
recognition on these photographs. [FastSAM](https://docs.ultralytics.com/models/fast-sam/)
provides a practical mask-generating baseline while a dedicated model is trained.

Mask confidence describes the segmentation model's output, **not the probability
that the region is a chip**. The separate geometry score is a heuristic, not a
probability. Check the overlays: other dark rectangular objects can be selected;
pins, surrounding material, or perspective distortion can remain in imperfect
crops. Filling mask holes assumes the package face is solid. Deskewing corrects
in-plane rotation; it does not recover the true perspective of an angled package.

## Setup

Python 3.10+ and a desktop environment are needed for the GUI. The command-line
pipeline also works without a desktop or camera.

```bash
# Ubuntu/Debian system prerequisites; Tesseract is optional for segmentation.
sudo apt install python3-venv python3-tk tesseract-ocr
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For YOLOE **text** prompts, also install the tokenizer:

```bash
python -m pip install -r requirements-yoloe-text.txt
```

Model weights are downloaded on first use and are not committed. Examples store
them under `.models/`. Text prompting also downloads a roughly 254 MB MobileCLIP
encoder (`mobileclip2_b.ts`) into the working directory on first use. Later runs
can reuse these files offline. PyTorch automatically selects a supported GPU when
available; `--device cpu` forces CPU inference.

## Command-line pipeline and older demo

For the main desktop application, use `./run.sh`. In the earlier standalone demo,
select an image, click **Segment + Crop**, inspect the straightened crop,
then **Save Results**. The first run may take longer while weights download;
inference runs in a worker thread to keep the window responsive.

```bash
.venv/bin/python chip-detection-demo.py
```

Process one image or a directory:

```bash
.venv/bin/python chip_pipeline.py images/img4.jpg --output outputs
.venv/bin/python chip_pipeline.py images --output outputs --device cpu
.venv/bin/python chip_pipeline.py images/img4.jpg --output outputs/ocr --ocr
```

Each image gets its own output directory, such as `outputs/img4.jpg/`, containing
`annotated.png`, `chip_01.png`, `mask_01.png`, and `results.json`. A run with no
candidate saves an unchanged annotation and an empty `chips` list. A fully cropped
chip face may have no usable mask; there is no silent contour fallback.

Try YOLOE-26 with a visual example:

```bash
.venv/bin/python chip_pipeline.py images \
  --model .models/yoloe-26s-seg.pt --confidence 0.15 --output outputs/yoloe
```

Use a different reference (box coordinates refer to the EXIF-oriented reference):

```bash
.venv/bin/python chip_pipeline.py target.jpg \
  --model .models/yoloe-26s-seg.pt \
  --reference reference.jpg --reference-box 40 90 255 195
```

Try text prompts or a custom trained model:

```bash
.venv/bin/python chip_pipeline.py images/img4.jpg \
  --model .models/yoloe-26s-seg.pt --confidence 0.15 \
  --prompts "integrated circuit" "microchip" --output outputs/text
.venv/bin/python chip_pipeline.py images \
  --model .models/best.pt --trained --output outputs/trained
```

The GUI's visual-example mode uses the bundled reference; use the CLI to change
the example. Its **Custom trained YOLO** mode needs your own model path.

## Files and earlier work

| File | Role |
| --- | --- |
| `app.py`, `microscope_ocr/` | Main Qt desktop application, camera/analysis workers, OCR, and local library. |
| `run.sh`, `install-desktop.py` | Application launch and Linux menu integration. |
| `main.py` | Earlier Tkinter toolkit launcher, preserved alongside the current Qt application. |
| `histogram.py` | Standalone histogram/mask tool; shares the corrected color-mask calculation with the main app. |
| `clear-ocr.py`, `invert-color.py` | Earlier OCR cleanup and color inversion experiments. |
| `mean-filter.py`, `median-filter.py` | Standalone image filtering experiments. |
| `chip-detection-demo.py` | Desktop segmentation, crop, histogram, optional OCR, and export. |
| `chip_pipeline.py` | Shared model/geometry/OCR pipeline and batch CLI. |
| `test_chip_pipeline.py` | Geometry and candidate-ranking regression tests without model downloads. |
| `ocr-text-demo.py` | Earlier standalone Tesseract image experiment. |
| `shape-detection-demo.py` | Earlier camera contour viewer and masked-image export; camera index `0`. |
| `datasheet-scraper.py` | Compatibility CLI for the main app's PDF-first datasheet lookup. |
| `microscope_ocr/processing.py`, `image_tools.py` | Shared masking/filtering functions and the integrated histogram/preview dialog. |
| `microscope_ocr/datasheets.py` | AllDataSheet-first discovery, PDF/viewer link following, download validation, and caching. |
| `microscope_ocr/resistors.py`, `resistor_tools.py` | THT band suggestions, resistor value calculations, short-code SMD OCR, overlay, and review tool. |
| `microscope_ocr/resistor_board.py`, `inspection_canvas.py`, `inspection_workspace.py` | Rotated component selections, the inspector, and mixed inspection records. |
| `images/`, `images/Tests/` | Sample component photographs and earlier preprocessing test images. |
| `docs/screenshots/`, `scripts/capture_readme.py` | README screenshots, saved sample artifacts, and the capture script. |

There is no automatic part-number verification or component database. The older `main.py` live OCR
application with tuning sliders was deleted in commit `5322375` on May 16, 2025;
its source remains available with `git show 5322375^:main.py`. A later Tkinter
toolkit launcher was added as `main.py` and is preserved here. Use `./run.sh` for
the current Qt inspection workspace.

Run the geometry, desktop, persistence, and OCR regression checks:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest -v test_chip_pipeline test_desktop test_processing test_datasheets test_resistors test_resistor_board
```

These checks cover rotated-box editing, draft recovery, stale OCR rejection,
per-component PDF attachment, and mixed inspection export, along with the
geometry and decoding tests.

A local CPU smoke test produced the first chip box in about eight seconds on a
cold start. On that sample, F5 read the displayed crop without a second detector
pass. The two readable bundled chip samples suggested `SN74LS08N` and
`A3958SLB` first after ranking exact agreement across OCR passes. An older
low-contrast chip image returned no suggestion.

On a tightly boxed [photo of a 4.7 kΩ SMD resistor](https://commons.wikimedia.org/wiki/File:4.7_kiloohm_SMD_0603_resistor.jpg),
edge glare cleanup moved `472` to the first suggestion. A
[photo containing four banded resistors](https://commons.wikimedia.org/wiki/File:Resistors_color_code.jpg)
produced the correct 22 kΩ and 470 Ω suggestions and required manual band choices
on the other two. Tolerance and band direction should be checked against the
visible part. These photo checks cover a small set of lighting conditions. Test
your own camera and lighting before relying on automatic readings at the bench.

A live LM358 lookup returned a valid PDF from [Texas Instruments](https://www.ti.com/lit/ds/symlink/lm358.pdf)
after checking AllDataSheet.

## License

Project code is licensed under GNU GPL v3.0; see [LICENSE](LICENSE). Ultralytics
software and downloaded model weights have their own licensing terms.
