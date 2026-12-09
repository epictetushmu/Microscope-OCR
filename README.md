# Microscope OCR

A local desktop workspace for capturing microscope images, reading component
markings, decoding resistor values, and keeping a searchable inspection library. It combines neural
segmentation, OpenCV crop refinement, and Tesseract OCR. Earlier experimental
scripts remain available alongside the main application.

![Microscope OCR desktop showing a component inspection, chip crop, saved scans, and editable readings](docs/screenshots/01-inspection.png)

## Desktop application

```bash
./run.sh
```

To add **Microscope OCR** to your Linux application menu:

```bash
.venv/bin/python install-desktop.py
```

The launcher uses this checkout's `.venv` and does not depend on the terminal's
working directory. Keep the checkout in place, or rerun the installer after moving
it. On a fresh machine, follow Setup below first.

### Daily workflow

1. **Open image** (`Ctrl+O`), drop a photo into the window, or **Connect microscope**.
   Choose the USB camera device and requested resolution in **Settings**.
2. Focus the marking in the live feed. **Capture frame** (`Space`) freezes a still
   for inspection; the live feed remains available in its own tab. The two visible
   switches below the capture button control what happens next:

   | Switch | Enabled | Disabled |
   | --- | --- | --- |
   | **After capture** | **AUTO**: show the detected box and crop, then read the marking. | **MANUAL**: show the box and crop, then pause before OCR; F5 reads the marking. |
   | **Find chip** | **ON**: detect and crop a chip on capture, including in MANUAL mode. | **OFF**: read the full captured frame. A drawn region still takes priority. |

3. **Detect + read** (`F5`) locates a chip and reads its marking. Or **Select region**
   (`R`), drag a box around a marking, then analyze that region directly. Disable
   automatic cropping in Settings for photographs that are already cropped.
4. Review the straightened crop and the OCR input. Correct the editable markings,
   confirm the part number, and add notes. Original OCR is retained separately.
5. **Find PDF** downloads a datasheet for the reviewed part number and opens it in
   your PDF viewer. **Open PDF** reopens the saved copy. If no PDF can be retrieved,
   the app opens the matching AllDataSheet document page, or its part search if
   no matching entry could be read. **Open AllDataSheet directly** opens the site
   immediately without waiting for a PDF download.
   **Export inspection** saves images, attached PDFs, and JSON; **Export library CSV** exports
   your notes and corrected readings for a spreadsheet.

Every completed inspection saves automatically. Edits save after a short pause
and before navigating away. Use the searchable library to return to an earlier
inspection. Repeated scans have distinct IDs and do not replace earlier images.
Scroll to zoom; drag to pan; use **Fit** or **100%** to change the view. Escape
cancels analysis. Single-letter camera/region shortcuts are disabled while typing.

Open multiple images or use **File → Analyze folder** to process a batch. Analysis
and camera capture run outside the GUI thread. If automatic detection finds no
boundary, the app pauses with **NO CHIP FOUND** before OCR and saves no inspection.
Draw a region, adjust the mask, or switch **Find chip OFF** to read the full frame.
The strongest automatic candidate is analyzed per scan.

### Resistor mode: THT color bands and SMD codes

1. Select **Resistor · box to decode** in the sidebar's **Inspection mode** selector.
2. Open a photo or capture a frame. Draw a tight box around the resistor **body**,
   excluding leads and nearby components. Releasing the box opens the decoder.
   **R** starts another selection; **F5** reopens the current selection.
3. Choose **THT · color bands** or **SMD · printed code** in the tool:
   - **THT** suggests colors from the selected body. Choose 3, 4, 5, or 6 bands;
     check each color, reverse the reading order if needed, and correct colors
     using the labeled dropdowns. Vertical bodies rotate automatically; the angle
     control helps straighten diagonal parts. Three bands assume ±20%; four/five
     include tolerance; six also show the temperature coefficient.
   - **SMD** runs OCR specifically for short resistor markings. Review its
     alternatives or type the marking directly. Supported formats include `472`
     (4.7 kΩ), `1001` (1 kΩ), `4R7` (4.7 Ω), `R100` (100 mΩ), EIA-96 `01C`
     (10 kΩ), and zero-ohm jumpers. The calculation is displayed beside the image.
4. **Confirm value · overlay + save** puts the type and value over the selected
   resistor and saves the inspection. The library and export retain the original
   image, annotated image, crop, inputs, numeric ohms, tolerance when available,
   and calculation. **Edit resistor decoding** restores the confirmed inputs;
   saving a correction creates a new inspection and keeps the earlier record.

THT color detection is a lighting-sensitive suggestion, not a trained resistor
classifier. Verify gold/silver, brown, band count, and direction before confirming.
The operator chooses THT or SMD. SMD tolerance is not inferred from a value marking;
unmarked resistors and manufacturer-specific codes need another source. Resistor
mode uses your box and does not run chip segmentation or full-frame batch OCR.
Chip mode and its capture switches remain available in the mode selector.

Calculations follow [Vishay's color-code chart](https://www.vishay.com/docs/20143/colorcod.pdf)
and the [Yageo marking guide, including its EIA-96 table](https://yageogroup.com/content/Resource%20Library/Product%20Guide-Catalog/yageo_PYu-R_Marking_3_19050818_924.pdf).
Sixth-band temperature coefficient conventions can depend on the resistor family.

| THT band review | SMD code review |
| --- | --- |
| [![THT resistor decoder with detected bands, editable colors, and resistance calculation](docs/screenshots/17-resistor-tht.png)](docs/screenshots/17-resistor-tht.png) | [![SMD resistor decoder showing a short numeric OCR reading and its calculated value overlay](docs/screenshots/18-resistor-smd.png)](docs/screenshots/18-resistor-smd.png) |

[![Saved resistor inspection with value overlay and the resistor mode selector](docs/screenshots/19-resistor-overlay.png)](docs/screenshots/19-resistor-overlay.png)

These resistor screenshots use explicitly **illustrative, generated test images**,
not microscope photographs or evidence of real-world recognition accuracy.
Regenerate them without a camera or model download:

```bash
.venv/bin/python scripts/capture_resistors.py
```

### Image tools: the earlier experiments, integrated

Open **Adjust image / mask** (`Ctrl+I`) for the histogram and preprocessing controls that
previously lived in separate Tkinter scripts:

- **Chip mask** contains only detection and selection controls. Each bar has a
  numeric value, labeled ends, and an explanation. The green overlay updates as
  you drag; the black/white view shows included versus ignored pixels.
- **Text image** contains brightness, contrast, noise removal, and text polarity.
  These change the OCR input, not which pixels the chip mask selects. Choosing a
  preview automatically shows the matching controls.
- **Apply changes** keeps your adjustments for F5; **Apply + analyze now** saves
  them and starts processing immediately. A selected region opens directly on
  the text controls, with mask bars disabled because detection is bypassed.

- **Segmentation + dark/gray refinement** is the default. A plausible color mask
  can refine the neural package mask; it is rejected if it removes most of the
  package. If segmentation finds no boundary, the color mask is tried. If neither
  finds a chip, the desktop app pauses so you can select a region or adjust the mask.
- **Segmentation only** keeps the neural mask; **Dark/gray mask only** locates a
  likely package without loading a neural model.
- Adjust the darkness threshold, neutral-gray channel difference, and gray
  intensity ceiling against a live mask preview. The ceiling helps exclude white
  backgrounds and bright leads. The histogram shows intensity statistics and peak.
- Adjust the **Brightness** and **Contrast** bars, choose **median**, **mean**, or **bilateral** filtering, set a 3/5/7-pixel kernel,
  and control light-on-dark inversion. Filtering is optional: blurring can erase
  tiny markings.
- Enable an **adaptive threshold** OCR variant or an **uppercase/digits** character
  restriction. Turn off automatic rotation to read a crop in the shown orientation.

Apply changes, then use F5 or **Apply + analyze now**. The original photograph is retained;
each scan records the settings used. The shared dark/gray calculation also fixes
unsigned channel-subtraction overflow in the earlier histogram tool.

| Histogram and package mask | OCR filtering and polarity |
| --- | --- |
| [![Image tools showing adjustable dark and gray thresholds, histogram, and mask preview](docs/screenshots/14-image-tools-mask.png)](docs/screenshots/14-image-tools-mask.png) | [![Image tools showing a median filter, adaptive thresholding, and OCR preview](docs/screenshots/16-image-tools-ocr.png)](docs/screenshots/16-image-tools-ocr.png) |

### Datasheets: PDF first, browser fallback

**Find PDF** starts directly on **AllDataSheet**, ranks matching part entries, and
follows the document's PDF/view/download links and embedded PDF.js file URL.
It also follows a linked latest manufacturer document and can try exact-part
manufacturer PDF routes if the site cannot serve the file. It downloads PDF bytes
instead of saving HTML pages with a `.pdf` extension, records the source URL, and
keeps a local cache. Redirects, request timeouts, a lookup time budget, and a 25 MB
download limit keep failed requests bounded. A search challenge or inaccessible
document is treated as unavailable; the app does not bypass access controls.

If the lookup cannot retrieve a PDF, it opens the matching AllDataSheet document
page directly. If the site's browser verification prevented reading any entries,
it opens AllDataSheet's search for the entered part. There is no DuckDuckGo step.
There is no API key or account requirement. **Escape** also cancels a running
lookup. A saved PDF remains available offline, is linked to the part number that
was searched, and is included when that inspection is exported. Changing the part
field does not silently reuse the previous part's attachment.

Check the document's manufacturer, family, and package. A downloadable candidate
does not verify a part match, and the app does not silently remove package suffixes
from the entered part number. In the example below, the user explicitly searched
for the **SN74LS08** family; the photographed package is marked **SN74LS08N**.

![Inspection with a downloaded manufacturer datasheet attached and Open PDF enabled](docs/screenshots/15-saved-datasheet.png)

The legacy command-line entry point uses the same downloader:

```bash
.venv/bin/python datasheet-scraper.py LM358
.venv/bin/python datasheet-scraper.py SN74LS08 --output outputs/datasheets
```

### A visual tour

These are captures of the actual application using the bundled sample photos in
a temporary library. The part number and example notes were reviewed for the
screenshots; the raw OCR is preserved. The camera view is shown disconnected.
Click any screenshot to open the full-size image.

| Original image | OCR input |
| --- | --- |
| [![Original photograph in the app, before segmentation overlays](docs/screenshots/02-original-image.png)](docs/screenshots/02-original-image.png) | [![OCR input tab showing the processed crop used to read the marking](docs/screenshots/03-ocr-input.png)](docs/screenshots/03-ocr-input.png) |
| The **Original** tab keeps the source photograph available for comparison. | **OCR input** shows the processed image used for the selected reading. |

| Inspection notes | Searchable scan library |
| --- | --- |
| [![Notes tab containing example inspection notes beside the component photograph](docs/screenshots/04-inspection-notes.png)](docs/screenshots/04-inspection-notes.png) | [![Scan library filtered by the reviewed A3958SLB part number](docs/screenshots/05-library-search.png)](docs/screenshots/05-library-search.png) |
| Keep board references, observations, and measurements with each scan. These notes are illustrative. | Search saved part numbers, markings, source names, and notes. |

| Manual region selection | Camera workspace |
| --- | --- |
| [![A selection box drawn around the markings on an IC package](docs/screenshots/06-manual-region.png)](docs/screenshots/06-manual-region.png) | [![Live camera tab with capture controls, shown with no camera connected](docs/screenshots/07-camera-workspace.png)](docs/screenshots/07-camera-workspace.png) |
| Press **R**, draw a box, then **F5** to read that region directly. | Connect a camera, focus the marking, then capture with **Space**. No live microscope feed is pictured here. |

| Camera and recognition settings | Original OCR reading |
| --- | --- |
| [![Settings dialog with camera device, resolution, crop, segmentation model, confidence, and compute controls](docs/screenshots/08-settings.png)](docs/screenshots/08-settings.png) | [![Raw reading dialog displaying the unedited OCR text from the sample inspection](docs/screenshots/09-raw-ocr-reading.png)](docs/screenshots/09-raw-ocr-reading.png) |
| Configure the camera and recognition preferences for your workbench. | **Raw reading** retains the original result separately from your corrections. |

### From photograph to saved crop

The following images are actual saved artifacts from the same sample inspection.
The green tint is the segmentation mask, the blue outline is the outer rectangle,
and the red outline marks the crop used for OCR.

| Source photograph | Segmentation and geometry |
| --- | --- |
| [![Source circuit-board photograph with a surface-mounted A3958SLB chip](docs/screenshots/10-source-photo.png)](docs/screenshots/10-source-photo.png) | [![Detected chip mask and the outer and inner rectangles overlaid on the photograph](docs/screenshots/11-segmentation-overlay.png)](docs/screenshots/11-segmentation-overlay.png) |

| Component mask | Straightened crop |
| --- | --- |
| [![Binary mask separating the detected package body from the circuit board](docs/screenshots/12-component-mask.png)](docs/screenshots/12-component-mask.png) | [![Straightened close-up of the chip markings, with surrounding circuitry excluded](docs/screenshots/13-straightened-crop.png)](docs/screenshots/13-straightened-crop.png) |

**Export inspection** bundles the images with the latest corrected part number,
markings, notes, original OCR, and recognition metadata:

```text
A3958SLB-<scan-id>/
├── original.png
├── annotated.png
├── crop.png
├── ocr-input.png
├── mask.png          # When automatic segmentation found a component
├── datasheets/       # Downloaded PDFs, when attached to the inspection
└── results.json
```

To regenerate the screenshots from the bundled samples:

```bash
.venv/bin/python scripts/capture_readme.py
```

This uses a temporary library and does not open a camera or change your saved
inspections. Tesseract and the app dependencies must be installed; model weights
download on first use if needed. The PDF example queries the public SN74LS08
datasheet; if its source is unavailable, an existing PDF screenshot is retained.

### Local data and backups

The default workspace is `$XDG_DATA_HOME/microscope-ocr`, or
`~/.local/share/microscope-ocr`. It contains:

- `library.sqlite3`: scan index, corrected part numbers, markings, and notes.
- `datasheets/`: downloaded PDFs and source/checksum cache metadata. Attachment
  links are stored in the library database.
- `scans/<id>/`: untouched original, annotation, oriented crop, OCR input, optional
  mask, and raw scan metadata.
- `settings.json`, `window.ini`: recognition/camera preferences and window layout.
- `app.log`: rotating diagnostic log.

**File → Open library folder** opens this location. Close the app and back up the
whole directory to preserve the index and images together. Exported JSON merges
the latest corrections with the original raw reading. The workspace stays on your
computer. An explicit **Find PDF** request contacts public manufacturer/search
sites for the entered part number; notes and source photos are not sent. First use
of a model may download public weights.

Use a separate workspace or open a photo at startup:

```bash
./run.sh --data-dir /path/to/inspection-library
./run.sh --image images/img2.jpg
```

The automated checks exercise persistence, exports, cancellation, camera cleanup,
UI editing, and OCR on synthetic text. A real USB microscope still needs checking
on the user's device. Engraving, glare, focus, and ambiguous letters/digits affect
OCR; suggestions do not verify a component's identity.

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
| `images/`, `images/Tests/` | Sample component photographs and earlier preprocessing test images. |
| `docs/screenshots/`, `scripts/capture_readme.py` | README screenshots, saved sample artifacts, and the capture script. |

There is no automatic part-number verification or component database. The older `main.py` live OCR
application with tuning sliders was deleted in commit `5322375` on May 16, 2025;
its source remains available with `git show 5322375^:main.py`. A later Tkinter
toolkit launcher was added as `main.py` and is preserved here. Use `./run.sh` for
the current Qt inspection workspace.

Run the geometry, desktop, persistence, and OCR regression checks:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest -v test_chip_pipeline test_desktop test_processing test_datasheets test_resistors
```

These verify geometry, masking, filtering, desktop workflows, persistence, PDF
discovery/download/caching, exports, browser fallback, resistor reference values,
band suggestions, SMD OCR, and the box-to-overlay workflow. Network behavior is
mocked in unit tests; manual live checks retrieved TI PDFs for LM358 and SN74LS08.
They do not measure real-world detection
accuracy. The sample photographs are a small manual smoke test, not a labeled
validation dataset.

## License

Project code is licensed under GNU GPL v3.0; see [LICENSE](LICENSE). Ultralytics
software and downloaded model weights have their own licensing terms.
