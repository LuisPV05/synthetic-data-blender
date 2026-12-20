# Synthetic dice data with Blender

Train an object detector to **read the number on top of a die** using only images that Blender renders by itself. No image was labelled by hand: the generator knows where every die is and which face is up, so it writes the labels at the same time.

![Synthetic training samples](docs/examples.jpg)

*Four rendered training images. The green boxes and numbers come from the generator.*

## Result

Tested on **8 real stock photos (41 dice)** that the model never saw. Every model was trained only on rendered images.

| Version | What changed | Dice read correctly |
|---|---|---|
| v1 | First generator: camera almost top-down, random-coloured dice, box around the whole die | 15 / 41 (37%) |
| v2 | Camera from the side (35-88 degrees), white and ivory dice, wood or plain tables, varied light | 16 / 41 (39%) |
| v3 | Camera as low as 15 degrees, photos where a die is hidden are discarded | 18 / 41 (44%) |
| v4 | **Box only around the top face**, flat pips, camera 25-88 degrees | 21 / 41 (51%) |
| v5 | **Dice closer to the camera** (bigger in the image) | 25 / 41 (61%) |
| v6 | Same data as v5, bigger model (YOLO26s) and 100 epochs | 27 / 41 (66%) |

No real photo is read perfectly yet (0 of 8). See [Limitations](#limitations) before trusting these numbers.

**How the score works.** For each photo, the numbers the model predicts (confidence 0.4 or higher) are compared with the true numbers as a set. Positions are not checked, so the score is a bit generous.

## What I learned

1. **Label what you actually want to measure.** With a box around the whole cube, the model counted pips on any visible face. Putting the box only on the top face gave the first clear gain (44% to 51%).
2. **Match the scale of the real data.** In my renders the top face was about 9% of the image width. In the real photos it looks closer to 10-30% (my estimate from the detections). Moving the camera closer gave the biggest jump (51% to 61%).
3. **A near-perfect validation score proves nothing about real photos.** Every version scored an mAP50-95 between 0.98 and 0.997 on rendered validation images, while real-photo accuracy ranged from 37% to 66%. The gap between rendered and real images is the actual problem.
4. **Check labels with your eyes.** I once computed the boxes before setting the render resolution, which put them in the wrong place. `ver_cajas.py` makes a page that draws the boxes over the images, and that is how the bug showed up before a full dataset was rendered.

## Limitations

- **Tiny test set.** 41 dice in 8 photos. One or two dice move the score by several points, so v5 vs v6 (25 vs 27) is a tie, not an improvement.
- **The score ignores positions** (see above), so it can only overestimate.
- **The real photos are not in this repo.** They are stock photos with watermarks. To reproduce the evaluation, put your own photos in `reales/` and edit the `VERDAD` dictionary in `evaluar_reales.py` (start of the file name to list of dice numbers).
- **Rendered dice are simple.** One cube shape, pips are flat black discs instead of dimples, dice only lie flat on a table (never stacked), 1 to 6 dice per image, camera at 25 degrees or higher. Real photos taken closer to the table surface fall outside that.
- **Rendered dice are probably still a bit small.** In the final dataset the median top face is 12% of the image width (10th to 90th percentile: 8% to 19%), against roughly 10-30% in the real photos by my estimate.
- Single run per version, no augmentation tuning.

## How it works

1. `generar.py` builds a random scene in Blender for each image: table (procedural wood or plain colour), light, camera angle, lens and distance, and 1 to 6 dice with random colours and a random face up. It renders it with Cycles at 640x640 and saves a YOLO label for the top face of each die. Images where a die is cut by the frame or its top face is hidden are discarded and redone.
2. `entrenar.py` splits the images 80/20 and trains a YOLO detector. There are 6 classes, one per face value.
3. `evaluar_reales.py` scores one or more trained models on real photos.
4. `ver_cajas.py` writes `ver.html`, a page that shows 20 images with their boxes, to check the labels.

## Quick start

Tested with Blender 5.3.1, Python 3.14, PyTorch 2.14.1 (CUDA 12.6), Ultralytics 8.4.245 and an RTX 3050 laptop GPU (4 GB). Rendering ran on the CPU.

```bash
# 1. Render 1000 images with labels into output/ (about 4-5 s per image on a laptop CPU)
blender --background --python generar.py -- 1000
# (fewer than 100 images go to output_prueba/ so you can test quickly)

# 2. Look at the labels: open output/ver.html in a browser
blender --background --python ver_cajas.py -- output

# 3. Train (the first run uses the small model, 50 epochs, batch 16)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install ultralytics
python entrenar.py
python entrenar.py yolo26s.pt 100 8     # bigger model: model, epochs, batch

# 4. Score on your own photos
python evaluar_reales.py runs/dados/weights/best.pt
```

Each training run saves to a new folder (`runs/dados`, `runs/dados-2`, ...). Training took about 15 minutes for YOLO26n (50 epochs) and 45 minutes for YOLO26s (100 epochs).

## Files

| File | What it does |
|---|---|
| `generar.py` | Blender script: renders images and writes YOLO labels |
| `ver_cajas.py` | Draws the labels over the images in a web page |
| `entrenar.py` | Splits the data and trains YOLO |
| `evaluar_reales.py` | Scores models on real photos |
| `docs/examples.jpg` | Example of the generated data |

## License

MIT
