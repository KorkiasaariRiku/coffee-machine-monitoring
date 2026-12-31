
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter, ImageEnhance

# ===== USER SETTINGS =====

SOURCE_DIR = Path.home() / "Desktop" / "coffee_pics"
OUTPUT_DIR = Path.home() / "Desktop" / "coffee_enhanced"

# None = automatically select latest photograph
FILENAME = None

SCALE = 4

CONTRAST = 1.5
SHARPNESS = 1.5

MEDIAN_SIZE = 3

UNSHARP_RADIUS = 2
UNSHARP_PERCENT = 150
UNSHARP_THRESHOLD = 3

THRESHOLD = 100

# ===== SELECT IMAGE =====

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if FILENAME is None:

    images = list(SOURCE_DIR.glob("*.png"))

    if not images:
        raise RuntimeError("No PNG photographs found")

    source_path = max(
        images,
        key=lambda p: p.stat().st_mtime
    )

else:

    source_path = SOURCE_DIR / FILENAME

if not source_path.is_file():
    raise RuntimeError("Image not found: " + str(source_path))

# ===== LOAD ORIGINAL =====

with Image.open(source_path) as source:
    original = source.convert("RGB")

width, height = original.size

new_size = (
    width * SCALE,
    height * SCALE
)

print("\n===== IMAGE PROCESSING TEST =====")
print("Source:", source_path.name)
print("Original resolution:", width, "x", height)
print("Enhanced resolution:", new_size)

# ===== SAVE FUNCTION =====

def save_image(image, suffix):

    filename = source_path.stem + "_" + suffix + ".png"

    output_path = OUTPUT_DIR / filename

    image.save(output_path)

    print("Saved:", filename)


# ===== 1. ORIGINAL PIXELS =====

nearest = original.resize(
    new_size,
    Image.Resampling.NEAREST
)

save_image(nearest, "01_original")

# ===== 2. NEIGHBOURING PIXEL INTERPOLATION =====

interpolated = original.resize(
    new_size,
    Image.Resampling.LANCZOS
)

save_image(interpolated, "02_interpolated")

# ===== 3. ENHANCED COLOUR =====

color = ImageOps.autocontrast(original)

color = ImageEnhance.Contrast(color).enhance(CONTRAST)

color = color.resize(
    new_size,
    Image.Resampling.LANCZOS
)

color = color.filter(
    ImageFilter.UnsharpMask(
        radius=UNSHARP_RADIUS,
        percent=UNSHARP_PERCENT,
        threshold=UNSHARP_THRESHOLD
    )
)

color = ImageEnhance.Sharpness(color).enhance(SHARPNESS)

save_image(color, "03_enhanced_color")

# ===== 4. ENHANCED GRAYSCALE =====

gray = ImageOps.grayscale(original)

gray = ImageOps.autocontrast(gray)

gray = ImageEnhance.Contrast(gray).enhance(CONTRAST)

gray = gray.resize(
    new_size,
    Image.Resampling.LANCZOS
)

gray = gray.filter(
    ImageFilter.UnsharpMask(
        radius=UNSHARP_RADIUS,
        percent=UNSHARP_PERCENT,
        threshold=UNSHARP_THRESHOLD
    )
)

save_image(gray, "04_enhanced_gray")

# ===== 5. NEIGHBOURING PIXEL NOISE REDUCTION =====

denoised = ImageOps.grayscale(original)

denoised = denoised.filter(
    ImageFilter.MedianFilter(size=MEDIAN_SIZE)
)

denoised = ImageOps.autocontrast(denoised)

denoised = denoised.resize(
    new_size,
    Image.Resampling.LANCZOS
)

denoised = denoised.filter(
    ImageFilter.UnsharpMask(
        radius=UNSHARP_RADIUS,
        percent=UNSHARP_PERCENT,
        threshold=UNSHARP_THRESHOLD
    )
)

save_image(denoised, "05_denoised_gray")

# ===== 6. BLACK AND WHITE THRESHOLDING =====

binary = gray.point(
    lambda pixel: 255 if pixel >= THRESHOLD else 0
)

save_image(binary, "06_threshold")

# ===== 7-9. INDIVIDUAL COLOUR CHANNELS =====

red, green, blue = original.split()

for channel, name in (
    (red, "07_red_channel"),
    (green, "08_green_channel"),
    (blue, "09_blue_channel")
):

    channel = ImageOps.autocontrast(channel)

    channel = channel.resize(
        new_size,
        Image.Resampling.LANCZOS
    )

    channel = channel.filter(
        ImageFilter.UnsharpMask(
            radius=2,
            percent=150,
            threshold=2
        )
    )

    save_image(channel, name)


# ===== 10. MAXIMUM CHANNEL INTENSITY =====

from PIL import ImageChops

maximum = ImageChops.lighter(red, green)
maximum = ImageChops.lighter(maximum, blue)

maximum = ImageOps.autocontrast(maximum)

maximum = maximum.resize(
    new_size,
    Image.Resampling.LANCZOS
)

maximum = maximum.filter(
    ImageFilter.UnsharpMask(
        radius=2,
        percent=150,
        threshold=2
    )
)

save_image(maximum, "10_maximum_channel")


# ===== 11. LOCAL CONTRAST ENHANCEMENT =====

local = ImageOps.grayscale(original)

local = ImageOps.autocontrast(
    local,
    cutoff=0.5
)

local = local.resize(
    new_size,
    Image.Resampling.LANCZOS
)

local = local.filter(
    ImageFilter.UnsharpMask(
        radius=1.5,
        percent=200,
        threshold=1
    )
)

save_image(local, "11_contrast_gray")

# ===== TEXT REGION SETTINGS =====

TEXT_ROI = (65, 48, 160, 72)

ROTATION_ANGLE = -3
TEXT_SCALE = 8

text = original.crop(TEXT_ROI)

text_width, text_height = text.size

text_size = (
    text_width * TEXT_SCALE,
    text_height * TEXT_SCALE
)


# ===== 12. TARGETED GRAYSCALE =====

text_gray = ImageOps.grayscale(text)

text_gray = ImageOps.autocontrast(
    text_gray,
    cutoff=1
)

text_gray = text_gray.resize(
    text_size,
    Image.Resampling.LANCZOS
)

text_gray = text_gray.filter(
    ImageFilter.UnsharpMask(
        radius=2,
        percent=180,
        threshold=1
    )
)

save_image(text_gray, "12_text_gray")


# ===== 13. TARGETED MAXIMUM CHANNEL =====

r, g, b = text.split()

text_max = ImageChops.lighter(r, g)
text_max = ImageChops.lighter(text_max, b)

text_max = ImageOps.autocontrast(
    text_max,
    cutoff=1
)

text_max = text_max.resize(
    text_size,
    Image.Resampling.LANCZOS
)

text_max = text_max.filter(
    ImageFilter.UnsharpMask(
        radius=2,
        percent=180,
        threshold=1
    )
)

save_image(text_max, "13_text_maximum")


# ===== 14. TILT CORRECTION =====

straight = text_max.rotate(
    ROTATION_ANGLE,
    resample=Image.Resampling.BICUBIC,
    expand=True,
    fillcolor=0
)

save_image(straight, "14_text_straight")


# ===== 15. INVERTED TEXT =====

inverted = ImageOps.invert(straight)

save_image(inverted, "15_text_inverted")

# ===== COMPLETE =====

print("\nOutput directory:", OUTPUT_DIR)
print("IMAGE PROCESSING COMPLETE")
