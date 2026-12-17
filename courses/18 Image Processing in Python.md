# Course 18 — Image Processing in Python

*Part 4: Deep learning and computer vision · My version of DataCamp's "Image Processing in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Python and NumPy basics (array indexing, shapes). Course 17's CNN chapter helps but isn't required |
| You'll use | scikit-image, NumPy, SciPy, matplotlib |
| You'll finish with | A document scanner that turns phone photos into clean, flat scans, in its own Git repo |

---

## How to use this course

Same structure as before. Course 17 *learned* image features with CNNs. This course covers classic **image processing**: operations you design yourself — filters, thresholds, edge and corner detectors, morphology, denoising, segmentation. They're essential for preparing images for models, for tasks with too little data to train a model, and for understanding what CNN filters learn.

### Setup

```bash
pip install scikit-image numpy scipy matplotlib
```

All images come with scikit-image (`skimage.data`): a cat, coffee, coins, an astronaut, a rocket, a scanned page and more — no downloads needed.

A helper used throughout, to show images side by side:

```python
import numpy as np
import matplotlib.pyplot as plt

def show(*images, titles=None, cmap="gray", size=4):
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, title in zip(axes, images, titles or [""] * len(images)):
        ax.imshow(img, cmap=cmap if img.ndim == 2 else None)
        ax.set_title(title); ax.axis("off")
    plt.show()
```

`np.atleast_1d` makes sure `axes` is always a list, even for a single image. Each chapter's code assumes you've defined `show` in that notebook.

### Learning goals

By the end of this course you can:

- Treat images as **NumPy arrays**: channels, data types, color conversion, flipping, histograms.
- **Threshold** images globally and locally to separate objects from background.
- Apply **filters** (smoothing, edge detection), improve **contrast**, and **rotate, rescale and resize** without artifacts.
- Use **morphology** to clean up binary images.
- **Restore** damaged images, add and remove **noise**, **segment** with superpixels, and find **contours**.
- Detect edges with **Canny**, find **corners**, and **detect faces** — and use them for real tasks like privacy blurring.

---

# Chapter 1 — Introducing Image Processing and scikit-image

### 1.1 Images are arrays

A digital image is a grid of **pixels**. In Python it's a NumPy array:

- **Grayscale:** shape `(height, width)` — one brightness value per pixel.
- **Color (RGB):** shape `(height, width, 3)` — red, green and blue values per pixel.
- Values are usually **integers 0–255** (`uint8`) or **floats 0–1**.

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, color

def show(*images, titles=None, cmap="gray", size=4):
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, title in zip(axes, images, titles or [""] * len(images)):
        ax.imshow(img, cmap=cmap if img.ndim == 2 else None)
        ax.set_title(title); ax.axis("off")
    plt.show()

coffee = data.coffee()
print(type(coffee), coffee.shape, coffee.dtype, coffee.min(), coffee.max())
print("Top-left pixel (R, G, B):", coffee[0, 0])

show(coffee, coffee[:, :, 0], coffee[:, :, 1], coffee[:, :, 2],
     titles=["RGB", "red channel", "green channel", "blue channel"], size=3.5)
```

Each channel is a grayscale image of how much of that color each pixel has. The red channel is bright where the image has strong reds (the cup's warm tones).

### 1.2 Converting to grayscale

Many algorithms work on one channel. `rgb2gray` combines the channels with weights that match human perception (we're most sensitive to green):

```python
gray = color.rgb2gray(coffee)
print(gray.shape, gray.dtype, round(gray.min(), 3), round(gray.max(), 3))
show(coffee, gray, titles=["color", "grayscale"])
```

Note the result is **float 0–1**. scikit-image functions accept either `uint8` 0–255 or float 0–1, but mixing them up is a classic bug. `skimage.util.img_as_float` and `img_as_ubyte` convert safely between them.

### 1.3 Flipping and NumPy operations

Because images are arrays, NumPy operations work directly:

```python
cat = data.chelsea()
show(cat, np.fliplr(cat), np.flipud(cat), cat[50:200, 100:300],
     titles=["original", "flipped left-right", "flipped upside-down", "cropped"], size=3.5)
```

- `np.fliplr` mirrors left-right; `np.flipud` upside-down.
- Slicing (`cat[rows, columns]`) crops.

### 1.4 Histograms

An image **histogram** counts how many pixels have each brightness value. It shows at a glance whether an image is dark, bright, low-contrast or well spread:

```python
camera = data.camera()                                 # grayscale, uint8
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].imshow(camera, cmap="gray"); axes[0].axis("off")
axes[1].hist(camera.ravel(), bins=256, range=(0, 256))
axes[1].set_xlabel("pixel value"); axes[1].set_ylabel("count"); axes[1].set_title("histogram")
plt.show()

red = coffee[:, :, 0].ravel()
plt.hist(red, bins=256, color="red", alpha=0.5, label="red")
plt.hist(coffee[:, :, 2].ravel(), bins=256, color="blue", alpha=0.5, label="blue")
plt.legend(); plt.title("Coffee: red vs blue channel"); plt.show()
```

`ravel()` flattens the 2D image into one long list of pixel values. The camera histogram has two humps — dark coat and bright sky — a sign that a threshold between them could separate the man from the background.

### 1.5 Thresholding

**Thresholding** turns a grayscale image into a **binary** image: pixels above the threshold become True (white), the rest False (black). It's the simplest way to separate objects from the background.

**Otsu's method** picks the threshold automatically, by finding the value that best separates the histogram into two groups:

```python
from skimage.filters import threshold_otsu, threshold_local

coins = data.coins()
t = threshold_otsu(coins)
binary_global = coins > t
print("Otsu threshold:", t)
show(coins, binary_global, titles=["coins", f"global threshold ({t})"])
```

The coins at the bottom of the image are on a darker background than those at the top — the lighting is uneven — so a single global threshold struggles. **Local thresholding** computes a different threshold for each neighborhood:

```python
local_t = threshold_local(coins, block_size=95, offset=-15)
binary_local = coins > local_t
show(coins, binary_global, binary_local, titles=["coins", "global (Otsu)", "local"])
```

- `block_size` is the neighborhood size in pixels (must be odd).
- `offset` is subtracted from each local threshold; a negative offset raises the bar, so less background gets in.

To compare many global methods at once, scikit-image has a shortcut:

```python
from skimage.filters import try_all_threshold
fig, ax = try_all_threshold(data.page(), figsize=(8, 7), verbose=False)
plt.show()
```

`data.page()` is a scanned page with a shadow across it — a typical case where local thresholding wins.

### Chapter 1 exercises

**Exercise 1.1 — Channel statistics.** For `data.astronaut()`, print the mean of each channel and the share of pixels where blue is the largest of the three. Then make an image where only the red channel is kept (set green and blue to 0) and show it next to the original.

**Exercise 1.2 — Histogram as a diagnosis.** Make a dark version of the camera image (`camera // 3`) and a washed-out version (`camera // 3 + 170`). Plot the three histograms side by side. How does each problem show up in the histogram?

**Exercise 1.3 — Threshold a page.** Apply Otsu's method and local thresholding to `data.page()`. Try `block_size` values of 15, 35 and 75 with `offset=10`. Which gives the cleanest text? What goes wrong with too small a block?

> Hint: on this page the text is darker than the background, so text pixels are those **below** the threshold: `page < threshold`.

### Chapter 1 quiz

1. What shape is a 400×600 color image as a NumPy array?
2. Why might `rgb2gray`'s output break code that expects values 0–255?
3. What does a histogram with all values squeezed into the left third tell you?
4. When does local thresholding beat global thresholding?
5. Why must `block_size` be odd?

### Chapter 1 solutions

**Exercise 1.1**

```python
astro = data.astronaut()
print("Channel means (R, G, B):", astro.reshape(-1, 3).mean(axis=0).round(1))
print("Share of pixels where blue dominates:", round((astro.argmax(axis=2) == 2).mean(), 3))

red_only = astro.copy()
red_only[:, :, 1:] = 0
show(astro, red_only, titles=["original", "red channel only"])
```

*Why:* `reshape(-1, 3)` turns the image into a list of pixels with 3 values each. `argmax(axis=2)` gives, for each pixel, which channel is largest. `astro.copy()` matters: without it, setting channels to 0 would change the original array too.

**Exercise 1.2**

```python
dark, washed = camera // 3, camera // 3 + 170
fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, img, title in zip(axes, [camera, dark, washed], ["original", "dark", "washed out"]):
    ax.hist(img.ravel(), bins=256, range=(0, 256)); ax.set_title(title)
plt.show()
```

*Why:* the dark image's values all sit in 0–85, using only a third of the range. The washed-out one sits in 170–255. Both have **low contrast** — their histograms are squeezed — which Chapter 2's contrast enhancement fixes. Integer division (`//`) keeps the type as `uint8`.

**Exercise 1.3**

```python
page = data.page()
results = [page < threshold_otsu(page)]
titles = ["Otsu"]
for bs in [15, 35, 75]:
    results.append(page < threshold_local(page, block_size=bs, offset=10))
    titles.append(f"local, block {bs}")
show(*results, titles=titles, size=3.5)
```

*Why:* Otsu loses the text in the shadowed area, because one threshold can't suit both the bright and shadowed parts. A local threshold with a medium block (about 35) gives clean text everywhere. Too small a block is smaller than the letters themselves, so the inside of thick strokes and plain background areas get judged against their own tiny neighborhood, producing hollow letters and speckles.

**Quiz answers**

1. (400, 600, 3).
2. It returns floats from 0 to 1, not integers from 0 to 255.
3. The image is dark and has low contrast — it uses only a small part of the possible range.
4. When lighting is uneven across the image.
5. So each neighborhood has a center pixel.

---

# Chapter 2 — Filters, Contrast, Transformations and Morphology

### 2.1 Filters

A **filter** replaces each pixel with a function of its **neighborhood** — exactly the sliding-window idea behind CNN convolutions (Course 17), but with weights you choose.

**Edge detection** finds places where brightness changes sharply. The **Sobel** filter measures how fast brightness changes in each direction:

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, color, exposure, transform, morphology, util
from skimage.filters import sobel, gaussian, threshold_otsu

def show(*images, titles=None, cmap="gray", size=4):
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, title in zip(axes, images, titles or [""] * len(images)):
        ax.imshow(img, cmap=cmap if img.ndim == 2 else None)
        ax.set_title(title); ax.axis("off")
    plt.show()

coins = data.coins()
edges = sobel(coins)
show(coins, edges, titles=["coins", "Sobel edges"])
```

The coin outlines and their embossed details light up; flat areas are dark.

**Smoothing** (blurring) averages each pixel with its neighbors. The **Gaussian** filter weights nearby pixels more:

```python
cat = data.chelsea()
show(cat, gaussian(cat, sigma=2, channel_axis=-1), gaussian(cat, sigma=6, channel_axis=-1),
     titles=["original", "Gaussian σ=2", "Gaussian σ=6"], size=3.5)
```

- `sigma` controls the blur strength (the neighborhood's spread).
- `channel_axis=-1` tells the function the last axis holds the color channels, so each channel is blurred separately rather than mixed.

Smoothing before edge detection reduces noise-driven false edges — a step you'll see again with Canny in Chapter 4.

### 2.2 Contrast enhancement

**Contrast** is the spread between the darkest and brightest values. Low-contrast images look flat and hide detail.

```python
moon = data.moon()

stretched = exposure.rescale_intensity(moon, in_range=tuple(np.percentile(moon, (2, 98))))
equalized = exposure.equalize_hist(moon)
clahe = exposure.equalize_adapthist(moon, clip_limit=0.03)

show(moon, stretched, equalized, clahe,
     titles=["original", "contrast stretch", "histogram equalization", "CLAHE"], size=3.5)
```

- **Contrast stretching** maps a chosen input range (here the 2nd–98th percentiles) onto the full range.
- **Histogram equalization** spreads values so every brightness level is used about equally — strong, sometimes harsh, and it can amplify noise.
- **CLAHE** (contrast-limited adaptive histogram equalization) equalizes **locally**, in tiles, with a limit (`clip_limit`) on how much it can boost contrast. It usually gives the most natural result and is standard for medical and satellite images.

### 2.3 Rotating, rescaling and resizing

```python
rocket = data.rocket()
rotated = transform.rotate(rocket, angle=-15, resize=True)
smaller = transform.rescale(rocket, 0.25, anti_aliasing=True, channel_axis=-1)
resized = transform.resize(rocket, (200, 200), anti_aliasing=True)

print(rocket.shape, rotated.shape, smaller.shape, resized.shape)
show(rocket, rotated, smaller, resized, titles=["original", "rotated -15°", "rescaled 25%", "resized to 200x200"], size=3.5)
```

- `rotate` takes degrees (positive = counter-clockwise); `resize=True` enlarges the canvas so corners aren't cut off.
- `rescale` scales by a factor, keeping the proportions.
- `resize` sets an exact output size — it may stretch the image if the proportions differ (here the rocket gets squashed).

**Aliasing**: shrinking an image by simply skipping pixels makes fine patterns turn into false patterns (jagged edges, moiré stripes). `anti_aliasing=True` blurs slightly before shrinking to prevent it:

```python
checker = data.checkerboard()
show(checker, transform.rescale(checker, 0.12, anti_aliasing=False),
     transform.rescale(checker, 0.12, anti_aliasing=True),
     titles=["original", "shrunk, no anti-aliasing", "shrunk, anti-aliasing"], size=3.5)
```

### 2.4 Morphology

**Morphological operations** change shapes in **binary** (or grayscale) images using a small **structuring element** (a footprint such as a disk or square):

- **Erosion** shrinks white regions: a pixel stays white only if its whole neighborhood is white. Removes small specks; separates touching objects.
- **Dilation** grows white regions: a pixel becomes white if any neighbor is white. Fills small holes; joins broken pieces.
- **Opening** = erosion then dilation: removes small white specks while keeping object sizes.
- **Closing** = dilation then erosion: fills small black holes while keeping object sizes.

```python
binary = coins > threshold_otsu(coins)
footprint = morphology.disk(3)
show(binary,
     morphology.erosion(binary, footprint),
     morphology.dilation(binary, footprint),
     morphology.opening(binary, footprint),
     morphology.closing(binary, footprint),
     titles=["binary", "erosion", "dilation", "opening", "closing"], size=3)
```

scikit-image's `erosion`, `dilation`, `opening` and `closing` work on both binary and grayscale images. (Older code uses `binary_erosion` and friends; those are deprecated from version 0.26.)

A common cleanup recipe: threshold, then **close** to fill holes inside objects, then **open** (or remove small objects) to drop specks:

```python
clean = morphology.remove_small_objects(morphology.closing(binary, morphology.disk(4)), max_size=150)
show(binary, clean, titles=["thresholded", "closed + small objects removed"])
```

### Chapter 2 exercises

**Exercise 2.1 — Edges in both directions.** Compute horizontal and vertical edges of the camera image separately with `skimage.filters.sobel_h` and `sobel_v`, and show them next to the combined `sobel`. Which structures appear in each?

**Exercise 2.2 — Fix a bad photo.** Take `data.astronaut()`, make it dark and low-contrast with `exposure.adjust_gamma(img, gamma=3)`, then try to recover it with contrast stretching, histogram equalization and CLAHE. Show all five images. Which recovery looks most natural?

> Hint: CLAHE works on color images directly in scikit-image; it equalizes the brightness, not each color separately.

**Exercise 2.3 — Count coins.** Threshold the coins image locally (Chapter 1), clean it with morphology, then count the separate white regions with `skimage.measure.label`. You should get 24. Show the labeled image with `color.label2rgb`.

```python
from skimage import measure
from skimage.filters import threshold_local

binary = coins > threshold_local(coins, block_size=95, offset=-15)
# TODO: fill holes, remove small specks
labels = measure.label(cleaned)
print("Regions found:", labels.max())
```

### Chapter 2 quiz

1. What does the Sobel filter measure?
2. What does `sigma` control in a Gaussian filter?
3. How does CLAHE differ from plain histogram equalization?
4. What is aliasing, and how do you prevent it when shrinking?
5. What's the difference between opening and closing?

### Chapter 2 solutions

**Exercise 2.1**

```python
from skimage.filters import sobel_h, sobel_v
camera = data.camera()
show(camera, np.abs(sobel_h(camera)), np.abs(sobel_v(camera)), sobel(camera),
     titles=["camera", "horizontal edges", "vertical edges", "combined"], size=3.5)
```

*Why:* `sobel_h` responds to brightness changes from top to bottom (horizontal edges, like the horizon and the camera's top), `sobel_v` to changes left to right (vertical edges, like the tripod legs and buildings). The combined Sobel is the size of both together. Absolute values are taken because the filters are negative for dark-to-light changes in one direction. CNNs learn filters like these in their first layer.

**Exercise 2.2**

```python
astro = data.astronaut()
bad = exposure.adjust_gamma(astro, gamma=3)
p2, p98 = np.percentile(bad, (2, 98))
show(astro, bad,
     exposure.rescale_intensity(bad, in_range=(p2, p98)),
     exposure.equalize_hist(bad),
     exposure.equalize_adapthist(bad, clip_limit=0.02),
     titles=["original", "darkened", "stretch", "equalize", "CLAHE"], size=3)
```

*Why:* stretching brightens but leaves the darkest areas crushed; global equalization brings detail back but shifts colors and can look harsh; CLAHE usually looks most natural, because it adapts to each region. Some information is gone for good: very dark areas were rounded to the same few values when the image was darkened, and no enhancement can separate them again.

**Exercise 2.3**

```python
from skimage import measure
from skimage.filters import threshold_local

binary = coins > threshold_local(coins, block_size=95, offset=-15)
filled = morphology.remove_small_holes(morphology.closing(binary, morphology.disk(3)), max_size=500)
cleaned = morphology.remove_small_objects(morphology.opening(filled, morphology.disk(3)), max_size=300)
labels = measure.label(cleaned)
print("Regions found:", labels.max())
show(coins, color.label2rgb(labels, image=coins, bg_label=0), titles=["coins", "labeled regions"])
```

*Why:* `remove_small_holes` fills dark gaps inside coins; opening and `remove_small_objects` drop background specks. `measure.label` gives each connected white region its own number. The count depends on the settings — touching coins merge into one region, and specks add extra ones — so tune and check by eye. Counting objects this way is fast and needs no training data, which makes it a strong first approach in fields like lab imaging.

**Quiz answers**

1. How quickly brightness changes from pixel to pixel (the gradient) — high at edges.
2. The strength of the blur: how far the averaging reaches.
3. CLAHE equalizes small regions separately and limits how much it boosts contrast; plain equalization uses one transformation for the whole image.
4. False patterns created by shrinking without enough smoothing; use `anti_aliasing=True` (blur before shrinking).
5. Opening (erode then dilate) removes small white specks; closing (dilate then erode) fills small black holes.

---

# Chapter 3 — Image Restoration, Noise, Segmentation and Contours

### 3.1 Image restoration: inpainting

**Inpainting** fills in missing or damaged parts of an image using the surrounding pixels. You give it the image and a **mask** marking the pixels to fill:

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, color, util, restoration, segmentation, measure, draw, morphology
from skimage.filters import threshold_otsu, gaussian

def show(*images, titles=None, cmap="gray", size=4):
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, title in zip(axes, images, titles or [""] * len(images)):
        ax.imshow(img, cmap=cmap if img.ndim == 2 else None)
        ax.set_title(title); ax.axis("off")
    plt.show()

cat = util.img_as_float(data.chelsea())
damaged = cat.copy()
mask = np.zeros(cat.shape[:2], dtype=bool)
mask[100:110, 50:300] = True                       # a scratch across the image
mask[160:200, 330:370] = True                      # a missing block
damaged[mask] = 0

restored = restoration.inpaint_biharmonic(damaged, mask, channel_axis=-1)
show(damaged, mask, restored, titles=["damaged", "mask", "inpainted"])
```

- `mask` is True where pixels are missing; `cat.shape[:2]` gives (height, width) without the channels.
- Biharmonic inpainting smoothly continues the surrounding colors into the gap. It works well for thin scratches and small blocks; large missing areas with complex texture need learned (deep-learning) inpainting.

### 3.2 Removing a logo

The same tool removes unwanted objects: mask the object, then inpaint it.

```python
rocket = util.img_as_float(data.rocket())
logo_mask = np.zeros(rocket.shape[:2], dtype=bool)
logo_mask[40:120, 520:600] = True                  # pretend a logo sits in the top-right corner
with_logo = rocket.copy()
with_logo[logo_mask] = [1.0, 0.85, 0.0]            # paint a yellow "logo"
removed = restoration.inpaint_biharmonic(with_logo, logo_mask, channel_axis=-1)
show(with_logo, removed, titles=["with logo", "logo removed"])
```

Removing watermarks from images you don't own the rights to is a legal issue, not a technical one; the technique is for cleaning up your own images (sensor dust, timestamps, objects in your photos).

### 3.3 Noise

**Noise** is random variation in pixel values: sensor noise in low light, compression artifacts, transmission errors. scikit-image can add realistic noise — useful for testing denoising and for **augmentation** (Course 17):

```python
astro = util.img_as_float(data.astronaut())[100:350, 150:400]
noisy_gauss = util.random_noise(astro, mode="gaussian", var=0.01, rng=0)
noisy_sp = util.random_noise(astro, mode="s&p", amount=0.05, rng=0)
show(astro, noisy_gauss, noisy_sp, titles=["original", "Gaussian noise", "salt & pepper noise"])
```

- **Gaussian** noise adds small random amounts to every pixel (grainy).
- **Salt-and-pepper** noise sets random pixels to pure white or black (like dust or dead pixels).

### 3.4 Denoising

```python
from skimage.filters import median
from skimage.morphology import disk

tv = restoration.denoise_tv_chambolle(noisy_gauss, weight=0.1, channel_axis=-1)
bilateral = restoration.denoise_bilateral(noisy_gauss, sigma_color=0.08, sigma_spatial=3, channel_axis=-1)
blurred = gaussian(noisy_gauss, sigma=1.5, channel_axis=-1)
show(noisy_gauss, blurred, tv, bilateral, titles=["noisy", "Gaussian blur", "total variation", "bilateral"], size=3.5)
```

- A plain **Gaussian blur** removes noise but also blurs edges.
- **Total variation (TV)** denoising produces smooth regions while keeping sharp edges; larger `weight` = smoother (and more "cartoon-like").
- **Bilateral** filtering averages only neighbors that are close **and** similar in color, so it doesn't smear across edges.

For salt-and-pepper noise, a **median** filter works best — a median ignores extreme values:

```python
gray_sp = color.rgb2gray(noisy_sp)
show(gray_sp, median(util.img_as_ubyte(gray_sp), disk(2)), titles=["salt & pepper", "median filter"])
```

Measure quality with **PSNR** (peak signal-to-noise ratio, in decibels — higher is better):

```python
from skimage.metrics import peak_signal_noise_ratio as psnr
for name, img in [("noisy", noisy_gauss), ("Gaussian blur", blurred), ("TV", tv), ("bilateral", bilateral)]:
    print(f"{name:>13}: PSNR {psnr(astro, img, data_range=1):.2f} dB")
```

### 3.5 Superpixel segmentation

**Segmentation** splits an image into meaningful regions. **Superpixels** are a first step: small regions of similar, neighboring pixels. **SLIC** (simple linear iterative clustering) does this like k-means on color plus position (Course 2):

```python
coffee = data.coffee()
segments = segmentation.slic(coffee, n_segments=200, compactness=10, start_label=1)
print("Superpixels:", segments.max())
show(coffee, segmentation.mark_boundaries(coffee, segments), color.label2rgb(segments, coffee, kind="avg"),
     titles=["original", "superpixel boundaries", "each superpixel = its average color"], size=4.5)
```

- `n_segments` is the target number of regions; `compactness` trades color similarity (low) against regular, compact shapes (high).
- `label2rgb(..., kind="avg")` paints each region with its average color — a simplified "cartoon" of the image.

Working with about 150 superpixels (SLIC made 144 here — `n_segments` is only a target) instead of 240,000 pixels makes later steps (classifying regions, merging them into objects) much faster.

### 3.6 Contours: counting dots on dice

A **contour** is a line joining points of equal brightness — in a binary image, the outline of each shape. `measure.find_contours` finds them. Let's draw a dice image and count the dots:

```python
dice_img = np.full((200, 420), 0.15)
faces = [(30, 20, 3), (30, 160, 5), (30, 300, 6)]           # (top, left, value)
pip_positions = {3: [(0, 0), (1, 1), (2, 2)], 5: [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)],
                 6: [(0, 0), (1, 0), (2, 0), (0, 2), (1, 2), (2, 2)]}
for top, left, value in faces:
    rr, cc = draw.rectangle((top, left), extent=(110, 110))
    dice_img[rr, cc] = 0.95                                     # white die face
    for r, c in pip_positions[value]:
        rr, cc = draw.disk((top + 25 + r * 30, left + 25 + c * 30), 9)
        dice_img[rr, cc] = 0.1                                  # black pip
dice_img = np.clip(dice_img + np.random.default_rng(0).normal(0, 0.03, dice_img.shape), 0, 1)

binary = dice_img > threshold_otsu(dice_img)
contours = measure.find_contours(binary.astype(float), level=0.5)
print("Contours found:", len(contours))

fig, ax = plt.subplots(figsize=(8, 4))
ax.imshow(dice_img, cmap="gray")
for c in contours:
    ax.plot(c[:, 1], c[:, 0], linewidth=1.5)
ax.axis("off"); plt.show()
```

`find_contours` returns each contour as an array of (row, column) points — hence plotting column as x and row as y.

The contours include the three die outlines and every dot. Tell them apart by **size**:

```python
sizes = np.array([len(c) for c in contours])
print("Contour lengths:", sorted(sizes))
dots = sizes < 100
print("Dots counted:", dots.sum(), "  (true total: 3 + 5 + 6 = 14)")
```

On real photos you'd threshold, clean with morphology (Chapter 2), then filter contours by size and shape (round dots vs. square faces).

### Chapter 3 exercises

**Exercise 3.1 — How big a hole can inpainting fill?** Cut square holes of size 10, 30, 60 and 100 pixels into the middle of the coffee image and inpaint each. Show the results and compute PSNR inside the hole only. Where does inpainting break down?

**Exercise 3.2 — Tune denoising.** For the Gaussian-noisy astronaut crop, try TV weights 0.02, 0.05, 0.1, 0.2 and 0.4, and plot PSNR against weight. Show the best and the worst result. What does too high a weight do?

```python
weights = [0.02, 0.05, 0.1, 0.2, 0.4]
scores = []
for w in weights:
    den = ___   # TODO: denoise_tv_chambolle with this weight
    scores.append(psnr(astro, den, data_range=1))
```

**Exercise 3.3 — Dots per die.** Extend 3.6 to report the value of **each** die: for each dot contour, find which die face it falls inside (compare its center with each face's bounding box). Print the three values.

### Chapter 3 quiz

1. What does the mask passed to inpainting mark?
2. Which denoising method suits salt-and-pepper noise, and why?
3. What does total variation denoising preserve that a Gaussian blur doesn't?
4. What do SLIC's `n_segments` and `compactness` control?
5. Why are dot contours and die contours easy to tell apart here?

### Chapter 3 solutions

**Exercise 3.1**

```python
coffee_f = util.img_as_float(data.coffee())
results, titles = [], []
for size in [10, 30, 60, 100]:
    m = np.zeros(coffee_f.shape[:2], dtype=bool)
    r0, c0 = 200 - size // 2, 300 - size // 2
    m[r0:r0 + size, c0:c0 + size] = True
    holed = coffee_f.copy(); holed[m] = 0
    fixed = restoration.inpaint_biharmonic(holed, m, channel_axis=-1)
    results.append(fixed)
    titles.append(f"{size}px hole: {psnr(coffee_f[m], fixed[m], data_range=1):.1f} dB")
show(*results, titles=titles, size=3.5)
```

*Why:* small holes come back almost invisibly; large ones become smooth smudges, because biharmonic inpainting only continues smooth color trends from the edges — it can't invent texture or objects. The PSNR inside the hole falls as the hole grows. Big gaps need learned inpainting models that "know" what textures and objects look like.

**Exercise 3.2**

```python
weights = [0.02, 0.05, 0.1, 0.2, 0.4]
scores, outputs = [], []
for w in weights:
    den = restoration.denoise_tv_chambolle(noisy_gauss, weight=w, channel_axis=-1)
    outputs.append(den)
    scores.append(psnr(astro, den, data_range=1))
plt.plot(weights, scores, "o-"); plt.xlabel("TV weight"); plt.ylabel("PSNR (dB)"); plt.show()
best, worst = int(np.argmax(scores)), int(np.argmin(scores))
show(outputs[best], outputs[worst], titles=[f"best: weight {weights[best]}", f"worst: weight {weights[worst]}"])
```

*Why:* too little smoothing leaves noise; too much flattens real texture into flat patches. PSNR peaks in between. It's the bias-variance trade-off again, in image form — and PSNR doesn't always match what looks best to a person, so judge by eye too.

**Exercise 3.3**

```python
dot_centres = [c.mean(axis=0) for c in contours if len(c) < 100]
for top, left, value in faces:
    inside = [(r, cc) for r, cc in dot_centres if top <= r <= top + 110 and left <= cc <= left + 110]
    print(f"Die at column {left}: {len(inside)} dots (true value {value})")
```

*Why:* each contour's mean point is its center. Checking which face's box contains it assigns dots to dice. On real photos you'd find the face boxes from the large contours themselves (`c[:, 0].min()`, `c[:, 1].max()` and so on) instead of using known positions.

**Quiz answers**

1. The pixels to fill in (True where the image is missing or damaged).
2. A median filter: the median ignores extreme values, so isolated white or black pixels are replaced by typical neighbors.
3. Sharp edges.
4. The target number of regions, and how much shape regularity is favored over color similarity.
5. Dots are much smaller, so their contours are much shorter.

---

# Chapter 4 — Advanced Operations: Detecting Faces and Features

### 4.1 Canny edge detection

The **Canny** edge detector is the standard edge finder. It smooths the image (Gaussian), computes gradients (like Sobel), thins edges to single-pixel lines, and keeps only edges that are strong — or weaker edges connected to strong ones. The result is a clean binary edge map.

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, color, feature, util, transform, draw
from skimage.filters import gaussian

def show(*images, titles=None, cmap="gray", size=4):
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, title in zip(axes, images, titles or [""] * len(images)):
        ax.imshow(img, cmap=cmap if img.ndim == 2 else None)
        ax.set_title(title); ax.axis("off")
    plt.show()

coins = data.coins()
show(coins, feature.canny(coins, sigma=1), feature.canny(coins, sigma=3),
     titles=["coins", "Canny σ=1", "Canny σ=3"])
```

`sigma` is the smoothing strength: small values keep fine detail (and noise); larger values keep only the main outlines.

### 4.2 Corner detection

**Corners** — points where edges meet — are distinctive, stable landmarks. They're used to match the same scene across two photos (panorama stitching, tracking motion, aligning a document). The **Harris** detector scores how corner-like each point is; `corner_peaks` picks out the strongest, well-separated points:

```python
building = color.rgb2gray(data.astronaut())[0:200, 300:512]          # the flag and ceiling panels
checker = data.checkerboard()
for img, title in [(checker, "checkerboard"), (building, "astronaut background")]:
    response = feature.corner_harris(img)
    corners = feature.corner_peaks(response, min_distance=5, threshold_rel=0.05)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img, cmap="gray")
    ax.plot(corners[:, 1], corners[:, 0], "r+", markersize=8)
    ax.set_title(f"{title}: {len(corners)} corners"); ax.axis("off")
    plt.show()
```

- `min_distance` stops several detections bunching on one corner.
- `threshold_rel` keeps only corners at least that fraction of the strongest response.

### 4.3 Face detection

scikit-image includes a classic **cascade** face detector (the Viola–Jones approach with local binary pattern features). It scans windows of many sizes across the image and asks a fast series of simple questions about each — rejecting most windows early, so the scan is quick.

```python
from skimage.feature import Cascade

detector = Cascade(data.lbp_frontal_face_cascade_filename())
astro = data.astronaut()
faces = detector.detect_multi_scale(img=astro, scale_factor=1.2, step_ratio=1,
                                    min_size=(60, 60), max_size=(250, 250))
print(faces)

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(astro)
for f in faces:
    ax.add_patch(plt.Rectangle((f["c"], f["r"]), f["width"], f["height"], fill=False, color="red", linewidth=2))
ax.axis("off"); plt.show()
```

- Each detection is a dictionary with row `r`, column `c`, `width` and `height`.
- `scale_factor` sets how much the window grows between passes (smaller = more thorough, slower); `min_size` and `max_size` bound the face sizes searched.

Classic detectors work best on frontal, well-lit faces. Modern detectors are CNNs (Course 17) and handle angles, lighting and partial faces far better — but this one needs no download and runs instantly.

### 4.4 Real-world application: privacy blurring

Blurring faces before publishing images (street photos, dashcam footage, training data) is a common privacy requirement. Detect, then blur only the detected regions:

```python
def blur_faces(image, faces, sigma=12):
    out = util.img_as_float(image).copy()
    for f in faces:
        r, c, h, w = f["r"], f["c"], f["height"], f["width"]
        region = out[r:r + h, c:c + w]
        out[r:r + h, c:c + w] = gaussian(region, sigma=sigma, channel_axis=-1)
    return out

show(astro, blur_faces(astro, faces), titles=["original", "face blurred"])
```

In production, add a safety margin around each box, check missed detections (a missed face is a privacy failure), and prefer a stronger detector.

### 4.5 Real-world application: restoring an old photo

Combine everything: a "damaged old photo" with a tilt, noise, scratches and faded contrast — then fix it step by step.

```python
from skimage import exposure, restoration, measure

rng = np.random.default_rng(0)
original = color.rgb2gray(data.astronaut())
old = transform.rotate(original, 6, mode="edge")                          # tilted scan
old = exposure.rescale_intensity(old, out_range=(0.3, 0.7))               # faded
old = util.random_noise(old, mode="gaussian", var=0.002, rng=0)          # grainy
scratch = np.zeros_like(old, dtype=bool)
for _ in range(6):
    r0, c0 = rng.integers(0, 512, 2)
    rr, cc = draw.line(int(r0), int(c0), int(min(r0 + 200, 511)), int(min(c0 + 40, 511)))
    scratch[rr, cc] = True
old[scratch] = 1.0                                                         # white scratches

step1 = transform.rotate(old, -6, mode="edge")                             # 1. straighten
mask = transform.rotate(scratch.astype(float), -6) > 0.1                   # rotate the scratch mask too
step2 = restoration.inpaint_biharmonic(step1, mask)                        # 2. fill scratches
step3 = restoration.denoise_tv_chambolle(step2, weight=0.05)              # 3. remove grain
step4 = exposure.equalize_adapthist(step3, clip_limit=0.02)                # 4. restore contrast

show(old, step1, step2, step3, step4, titles=["damaged", "straightened", "scratches filled", "denoised", "contrast"], size=3)
from skimage.metrics import peak_signal_noise_ratio as psnr
print("PSNR damaged:", round(psnr(original, old, data_range=1), 2), " restored:", round(psnr(original, step4, data_range=1), 2))
```

Order matters: straighten first (so the scratch mask lines up), fill scratches before denoising (so the white lines don't get smeared into the surroundings), and fix contrast last (so noise isn't amplified first).

In real restoration you don't know the rotation angle or where the scratches are. Estimating them is part of the job: the angle from long straight edges (exercise 4.3), scratches from thin bright lines that stand out from their surroundings.

### Chapter 4 exercises

**Exercise 4.1 — Canny thresholds.** Run Canny on the camera image with `sigma=2` and different `low_threshold` / `high_threshold` pairs (in the 0–255 scale of this `uint8` image, try (10, 30), (30, 80), (60, 150)). Count the edge pixels for each. How do the two thresholds work together?

**Exercise 4.2 — Faces in a group photo.** Make a "group photo" by placing four copies of the astronaut's face region side by side at different scales (e.g. 100%, 75%, 125%, 60%) on a gray canvas. Run the face detector and count the detections. Adjust `scale_factor` and `min_size` until all four are found. What did you have to change?

**Exercise 4.3 — Estimate a tilt angle.** Rotate `data.page()` by 4 degrees. Detect edges with Canny, then use the Hough transform for straight lines (`skimage.transform.hough_line` and `hough_line_peaks`) to find the dominant line angle, and rotate the page back by that amount. How close does it get?

```python
from skimage.transform import hough_line, hough_line_peaks

tilted = transform.rotate(data.page(), 4, mode="edge")
edges = feature.canny(tilted, sigma=2)
angles = np.deg2rad(np.linspace(-90, 90, 1801))
hspace, theta, dist = hough_line(edges, theta=angles)
_, peak_angles, _ = hough_line_peaks(hspace, theta, dist, num_peaks=20)
# TODO: text lines are near-horizontal, so their normals are near ±90°; convert to a tilt estimate
```

### Chapter 4 quiz

1. Name the main steps of the Canny edge detector.
2. Why are corners useful for matching two photos of the same scene?
3. How does a cascade detector stay fast while scanning thousands of windows?
4. Why is a missed face worse than a false detection in privacy blurring?
5. In the photo restoration, why denoise **after** filling the scratches?

### Chapter 4 solutions

**Exercise 4.1**

```python
camera = data.camera()
outs, titles = [], []
for low, high in [(10, 30), (30, 80), (60, 150)]:
    e = feature.canny(camera, sigma=2, low_threshold=low, high_threshold=high)
    outs.append(e); titles.append(f"({low}, {high}): {e.sum()} px")
show(*outs, titles=titles, size=3.5)
```

*Why:* pixels stronger than `high_threshold` start edges; pixels between the two thresholds are kept only if they connect to a strong edge (**hysteresis**). Low thresholds keep faint texture (grass, sky noise); high thresholds keep only the main outlines. The pair lets you keep long, continuous edges without keeping every weak wiggle.

**Exercise 4.2**

```python
face_region = astro[20:220, 130:330]
canvas = np.full((400, 1200, 3), 128, dtype=np.uint8)
col = 20
for scale in [1.0, 0.75, 1.25, 0.6]:
    f = util.img_as_ubyte(transform.rescale(face_region, scale, channel_axis=-1, anti_aliasing=True))
    h, w = f.shape[:2]
    canvas[20:20 + h, col:col + w] = f
    col += w + 20
for sf, mn in [(1.2, (60, 60)), (1.1, (40, 40))]:
    found = detector.detect_multi_scale(img=canvas, scale_factor=sf, step_ratio=1, min_size=mn, max_size=(300, 300))
    print(f"scale_factor {sf}, min_size {mn}: {len(found)} faces")
show(canvas, titles=["group photo"], size=8)
```

*Why:* with these sizes the default settings may already find all four. Making the search finer (`scale_factor` 1.1, `min_size` 40) found a fifth "face" in testing — a false detection. Smaller faces need a smaller `min_size`, and a smaller `scale_factor` tries more window sizes, catching faces whose size falls between the coarser steps — at the cost of speed and extra false alarms. If the 125% copy extends past the canvas edge, crop or shrink it; detectors can't find faces that are cut off. Tuning a detector always means balancing misses, false alarms and speed.

**Exercise 4.3**

```python
from skimage.transform import hough_line, hough_line_peaks

tilted = transform.rotate(data.page(), 4, mode="edge")
edges = feature.canny(tilted, sigma=2)
angles = np.deg2rad(np.linspace(-90, 90, 1801))
hspace, theta, dist = hough_line(edges, theta=angles)
_, peak_angles, _ = hough_line_peaks(hspace, theta, dist, num_peaks=20)

deg = np.rad2deg(peak_angles)
near_horizontal = deg[np.abs(np.abs(deg) - 90) < 20]                 # normals of near-horizontal lines
tilt = np.median(np.sign(near_horizontal) * (90 - np.abs(near_horizontal)))
print("Estimated tilt:", round(tilt, 2), "degrees")
fixed = transform.rotate(tilted, -tilt, mode="edge")
show(tilted, fixed, titles=["tilted 4°", f"corrected by {-tilt:.2f}°"])
```

*Why:* the Hough transform finds straight lines by their **normal angle**; a perfectly horizontal line has a normal of ±90°, so the tilt is how far the peaks sit from 90°. Taking the median over many lines makes the estimate robust to a few spurious ones. Depending on the sign convention you may need to flip the correction — check visually that the corrected page is straighter, not twice as tilted. This is the core of automatic document deskewing, which the project builds on.

**Quiz answers**

1. Smooth with a Gaussian, compute gradients, thin edges to single-pixel lines (non-maximum suppression), keep strong edges and connected weaker ones (hysteresis).
2. They're distinctive, precisely located points that can be found again in another photo, so pairs can be matched to align the images.
3. It asks a series of simple questions and rejects most windows after the first few, spending real effort only on promising windows.
4. A missed face is exposed — the privacy goal fails — while a false detection only blurs something harmlessly.
5. Denoising would smear the bright scratch lines into neighboring pixels, making them harder to fill cleanly.

---

# Course project — Document Scanner

### The brief

Build a small tool that turns **phone photos of documents** into clean, flat, black-and-white scans — like the scanning feature in many phone apps.

### Data

Your own photos: take 10–15 pictures of receipts, letters and book pages on a contrasting surface (a dark table), at different angles and in different light. Include a few difficult ones: shadows, a crumpled receipt, a page on a busy background.

### Steps

1. **Repo and README** (`document-scanner`), problem statement first.
2. **Load and resize.** Read each photo (`skimage.io.imread`), convert to grayscale, and work on a version about 800 pixels tall for speed; keep the scale factor to map results back to the full image.
3. **Find the page.** Blur, then Canny edges, then dilate the edges (morphology) so the page outline is continuous. Find contours and keep the largest one.
4. **Find the four corners.** Approximate the page contour with a polygon (`skimage.measure.approximate_polygon`) and keep it if it has 4 corners. Order them: top-left, top-right, bottom-right, bottom-left.
5. **Flatten the perspective.** Use `skimage.transform.ProjectiveTransform` to map the four corners onto a rectangle, and `transform.warp` to produce a flat, top-down page.
6. **Clean up.** Optional denoising, then local thresholding (Chapter 1) to get crisp black text on white, robust to shadows.
7. **Deskew.** Use the Hough approach from Exercise 4.3 to fix any small remaining tilt.
8. **Failure handling.** If no four-corner contour is found, fall back to just thresholding the whole image, and report it.
9. **Script.** `scan.py input_folder output_folder` processes every photo and saves the scans as PNG files.
10. **README.** Before/after examples, what works, and which photos fail and why.

### What "done" looks like

| Area | Done when… |
|---|---|
| Page detection | Corners found automatically on most of your photos |
| Perspective | Pages come out flat and rectangular |
| Clean-up | Text is crisp; shadows don't leave black blotches |
| Robustness | Failures are detected and handled, not silently wrong |
| Script | `scan.py` processes a folder end to end |
| README | Before/after gallery and an honest list of failure cases |

### Stretch goals

- Add OCR with `pytesseract` (needs the Tesseract program installed) and measure how much your clean-up improves recognized text.
- Detect and blur faces or signatures on scanned ID documents before saving.
- Compare your corner detection with a small CNN trained to predict the four corners (Course 17) — what would it need to beat the classic method?

---

# Cheat sheet

```python
from skimage import data, color, exposure, transform, morphology, restoration, segmentation, measure, feature, util, draw
from skimage.filters import threshold_otsu, threshold_local, sobel, gaussian, median

img.shape; img.dtype; util.img_as_float(img); util.img_as_ubyte(img)
color.rgb2gray(img); np.fliplr(img); img[r0:r1, c0:c1]
binary = img > threshold_otsu(img); binary = img > threshold_local(img, block_size=35, offset=10)

sobel(img); gaussian(img, sigma=2, channel_axis=-1)
exposure.rescale_intensity(img, in_range=(lo, hi)); exposure.equalize_hist(img); exposure.equalize_adapthist(img)
transform.rotate(img, deg, resize=True); transform.rescale(img, 0.5, anti_aliasing=True, channel_axis=-1); transform.resize(img, (h, w))
morphology.opening(b, morphology.disk(3)); morphology.remove_small_objects(b, max_size=100)

restoration.inpaint_biharmonic(img, mask, channel_axis=-1)
util.random_noise(img, mode="gaussian"); restoration.denoise_tv_chambolle(img, weight=0.1, channel_axis=-1)
segmentation.slic(img, n_segments=200); measure.find_contours(binary, 0.5); measure.label(binary)

feature.canny(gray, sigma=2); feature.corner_peaks(feature.corner_harris(gray), min_distance=5)
Cascade(data.lbp_frontal_face_cascade_filename()).detect_multi_scale(img=img, scale_factor=1.2, step_ratio=1, min_size=(60, 60), max_size=(250, 250))
```

| Situation | Reach for |
|---|---|
| Separate objects from background | Otsu threshold; local threshold for uneven light |
| Image too dark / flat | Contrast stretch or CLAHE |
| Shrinking images | `anti_aliasing=True` |
| Specks and holes in a mask | Opening, closing, remove small objects/holes |
| Grainy photo | TV or bilateral denoising |
| Dust and dead pixels | Median filter |
| Scratches, unwanted objects | Inpainting with a mask |
| Count objects | Threshold → morphology → `measure.label` or contours |
| Outlines | Canny |
| Align or track images | Corners |

# Glossary

- **Pixel / channel:** one point in an image / one color component (R, G or B).
- **Histogram:** counts of pixels at each brightness.
- **Thresholding (global / local / Otsu):** splitting pixels into two groups by brightness / one value for the whole image / per neighborhood / automatic choice of the value.
- **Filter:** replacing each pixel with a function of its neighborhood.
- **Sobel / Canny:** gradient-based edge filter / a complete edge detector with thinning and hysteresis.
- **Gaussian blur:** smoothing that weights nearby pixels more.
- **Contrast stretching / histogram equalization / CLAHE:** remapping intensities to use the full range / to spread them evenly / locally, with a limit.
- **Aliasing / anti-aliasing:** false patterns from shrinking / blurring first to prevent them.
- **Morphology (erosion, dilation, opening, closing):** shape operations on binary images using a structuring element.
- **Inpainting:** filling missing or damaged pixels from their surroundings.
- **Noise (Gaussian, salt and pepper):** random variation in pixel values.
- **Total variation / bilateral denoising:** edge-preserving noise removal.
- **PSNR:** peak signal-to-noise ratio, an image-quality measure in decibels.
- **Superpixel / SLIC:** a small region of similar pixels / a k-means-like method to find them.
- **Contour:** a line of equal brightness; the outline of a shape.
- **Corner (Harris):** a point where edges meet.
- **Cascade face detector:** a fast detector that rejects most windows with a series of simple tests.
- **Hough transform:** a method that finds straight lines (or circles) by voting.

**Next:** Part 5 starts with Course 19 — Introduction to PySpark.
