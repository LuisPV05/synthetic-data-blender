# Synthetic dice data with Blender

[Web](https://luispv05.github.io/synthetic-data-blender)

Train an object detector to **read the number on top of a die** using only images that Blender renders by itself. No image was labelled by hand: the generator knows where every die and every pip is, and which face is up, so it writes the labels at the same time.

![Synthetic training samples](docs/examples.jpg)

*Four rendered training images. Green boxes and numbers: the top face of each die. Yellow boxes: each pip on a top face. All of it comes from the generator.*

## Result

Tested on **15 real stock photos (70 dice)**. Every model was trained only on rendered images.

The photos come in two groups, because I looked at the first 8 while deciding what to change in the generator, so they are not a clean test any more. The other 7 were added later and were not used to make any decision.

| Version | What changed | First 8 photos (41 dice) | New 7 photos (29 dice) | All 70 dice |
|---|---|---|---|---|
| v1 | First generator: camera almost top-down, random-coloured dice, box around the whole die | 15 (37%) | 14 (48%) | 29 (41%) |
| v2 | Camera from the side (35-88 degrees), white and ivory dice, wood or plain tables, varied light | 16 (39%) | 15 (52%) | 31 (44%) |
| v3 | Camera as low as 15 degrees, photos where a die is hidden are discarded | 18 (44%) | 17 (59%) | 35 (50%) |
| v4 | Box only around the top face, flat pips, camera 25-88 degrees | 21 (51%) | 14 (48%) | 35 (50%) |
| v5 | Dice closer to the camera (bigger in the image) | 25 (61%) | 16 (55%) | 41 (59%) |
| v6 | Same data as v5, bigger model (YOLO26s) and 100 epochs | 27 (66%) | 19 (66%) | 46 (66%) |
| v7 | **Every pip on the top face is also labelled.** Read the face class... | 30 (73%) | 24 (83%) | 54 (77%) |
| v7 | ...or **count the pips inside each face box** | **37 (90%)** | **25 (86%)** | **62 (89%)** |

The best version reads **62 of 70 dice** correctly and gets **every die right in 9 of 15 photos**. See [Limitations](#limitations) before trusting these numbers.

**How the score works.** For each photo, the numbers the model predicts are compared with the true numbers as a set. Positions are not checked, so the score is a bit generous. Faces count at confidence 0.4 or higher and pips at 0.25 or higher. I chose both thresholds before seeing any v7 result and did not tune them on the test photos.

## What I learned

1. **Find where the error is before changing anything.** Counting the boxes on the real photos showed that v6 found 68 of the 70 dice. Finding the dice was solved, and the problem was reading the top face: the model kept answering 6 when the true value was 3, 4 or 5.
2. **Teach the model what a pip is, not what a 6 looks like.** Blender knows where every pip on the top face is, so the generator labels them for free. Counting the pips inside each face box took the score from 66% (v6) to 89%, and even reading the face class directly improved to 77%. This was the biggest jump of the project, bigger than all the camera, light and table changes together.
3. **A near-perfect validation score proves nothing about real photos.** Every version scored an mAP50-95 between 0.98 and 0.997 on rendered validation images, while real-photo accuracy ranged from 37% to 89%. The gap between rendered and real images is the actual problem.
4. **Small changes were inconclusive.** Putting the box only on the top face (v3 to v4) improved the first 8 photos (18 to 21 dice) and made the new 7 worse (17 to 14). With this little test data, one or two dice are noise.
5. **Keep a test set you do not look at.** Until v6 the gains on the first 8 photos were larger than on the new 7, which is what you would expect if my changes were partly tuned to the photos I kept looking at.
6. **Check the labels, and let the data check itself.** I once computed the boxes before setting the render resolution, which put them in the wrong place. `ver_cajas.py` makes a page that draws the boxes over the images, and that is how the bug showed up. For the pip labels I also check automatically that the number of pip boxes in each image equals the sum of the top-face values.

## Limitations

- **Small test set.** 70 dice in 15 photos, and only 29 dice in the clean group. One die is 3.4 points in the clean group, and the statistical error is roughly 4 to 7 points. Differences of a few dice between versions are not reliable.
- **The score ignores positions** (see above), so it can only overestimate. When no pip is found inside a face box, it counts as a 1, which can also give a lucky match.
- **What still fails.** Of the dice that are wrong, 3 are not detected at all and the rest are off by one or more pips. Only 9 of 15 photos are fully right.
- **The real photos are not in this repo.** They are stock photos with watermarks. To reproduce the evaluation, put your own photos in `reales/` and edit the `DESARROLLO` and `NUEVAS` dictionaries in `evaluar_reales.py` (start of the file name to list of dice numbers).
- **Rendered dice are simple.** One cube shape, pips are flat black discs instead of dimples, dice only lie flat on a table (never stacked), 1 to 6 dice per image, camera at 25 degrees or higher.
- **Rendered dice are probably still a bit small.** In the dataset the median top face is about 12% of the image width, against roughly 10-30% in the real photos by my estimate.
- Single run per version, no augmentation tuning.

## How it works

1. `generar.py` builds a random scene in Blender for each image: table (procedural wood or plain colour), light, camera angle, lens and distance, and 1 to 6 dice with random colours and a random face up. It renders it with Cycles at 640x640 and saves YOLO labels: one box per top face (classes 1 to 6) and one box per pip on a top face (class 7, "punto"). Images where a die is cut by the frame or its top face is hidden are discarded and redone.
2. `entrenar.py` splits the images 80/20 and trains a YOLO detector with 7 classes.
3. `evaluar_reales.py` scores one or more trained models on real photos. It prints two lines per model: `[clase]`, the face class the model predicts, and `[puntos]`, the number of pips found inside each face box.
4. `ver_cajas.py` writes `ver.html`, a page that shows 20 images with their boxes, to check the labels.

## Quick start

Tested with Blender 5.3.1, Python 3.14, PyTorch 2.14.1 (CUDA 12.6), Ultralytics 8.4.245 and an RTX 3050 laptop GPU (4 GB). Rendering ran on the CPU.

```bash
# 1. Render 1000 images with labels into output/ (about 4-5 s per image on a laptop CPU)
blender --background --python generar.py -- 1000
# (fewer than 100 images go to output_prueba/ so you can test quickly)

# 2. Look at the labels: open output/ver.html in a browser
blender --background --python ver_cajas.py -- output

# 3. Train
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install ultralytics
python entrenar.py yolo26s.pt 100 8     # model, epochs, batch (default: yolo26n.pt 50 16)

# 4. Score on your own photos
python evaluar_reales.py runs/dados/weights/best.pt
```

Each training run saves to a new folder (`runs/dados`, `runs/dados-2`, ...). Training took about 15 minutes for YOLO26n (50 epochs) and 45 to 56 minutes for YOLO26s (100 epochs).

## Web demo (GitHub Pages)

The trained model also runs in the browser, with no server. `web/` is a small page that loads the model (ONNX, 38 MB) with ONNX Runtime Web and reads the dice in a photo you choose. The photo never leaves your device.

- `exportar_web.py` exports a trained model to `web/modelo/dados.onnx` and records what it should read in 4 example images.
- `web/tests/test.mjs` checks that the JavaScript gives the same readings as Python on those images, with ONNX Runtime for Node and with the WebAssembly engine that browsers use.
- `.github/workflows/web.yml` runs the tests on every push to `main` and, only if they pass, publishes the page with GitHub Pages. To turn it on once: Settings, Pages, Source: GitHub Actions.

On the 15 real photos the web version reads 60 of 70 dice, against 62 with the Python pipeline. The small gap comes from how each side resizes the photo before the model sees it.

To update the page after training a new model: `python exportar_web.py runs/<run>/weights/best.pt`, then commit `web/modelo` and `web/tests`. To run the tests yourself: `cd web && npm ci && npm test`.

## Files

| File | What it does |
|---|---|
| `generar.py` | Blender script: renders images and writes YOLO labels |
| `ver_cajas.py` | Draws the labels over the images in a web page |
| `entrenar.py` | Splits the data and trains YOLO |
| `evaluar_reales.py` | Scores models on real photos |
| `lector.py` | Turns the model's boxes into dice numbers (shared by the scripts) |
| `exportar_web.py` | Exports the model to ONNX and prepares the web tests |
| `web/` | The browser demo and its tests |
| `docs/examples.jpg` | Example of the generated data |

## License

The code in this repository is MIT. The trained models come from Ultralytics YOLO, which is licensed AGPL-3.0, so the model files and the web demo that serves them carry those terms. Check them before reusing.
