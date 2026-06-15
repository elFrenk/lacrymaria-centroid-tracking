import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.measure import label, regionprops


# =========================
# USER SETTINGS
# =========================

INPUT_FOLDER = Path(r"C:\Users\franc\Desktop\lacry_track_100_frames\frames")
OUTPUT_FOLDER = Path(r"C:\Users\franc\Desktop\lacry_track_100_frames\output")

IMAGE_EXTENSIONS = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]

# Se l'oggetto è più scuro dello sfondo, usa True.
# Se l'oggetto è più chiaro dello sfondo, usa False.
OBJECT_DARK_ON_BRIGHT = True

# Area minima/massima in pixel per scartare rumore.
MIN_AREA = 5000
MAX_AREA = 200000

# Parametri morfologici.
MORPH_KERNEL_SIZE = 5

# Se vuoi croppare manualmente una regione di interesse:
# ROI = None
# oppure ROI = (x_min, y_min, width, height)
ROI = None

# Esempio:
# ROI = (100, 80, 500, 400)


# =========================
# SETUP
# =========================

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
OVERLAY_FOLDER = OUTPUT_FOLDER / "overlay_frames"
MASK_FOLDER = OUTPUT_FOLDER / "mask_frames"

OVERLAY_FOLDER.mkdir(exist_ok=True)
MASK_FOLDER.mkdir(exist_ok=True)


def collect_images(folder: Path):
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(sorted(folder.glob(ext)))
    return sorted(files)


def preprocess(gray):
    """
    Preprocessing semplice:
    - blur leggero
    - equalizzazione locale CLAHE
    """
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    gray_eq = clahe.apply(gray_blur)

    return gray_eq


def segment_lacrymaria(gray_eq):
    """
    Segmentazione con Otsu.
    """
    if OBJECT_DARK_ON_BRIGHT:
        # Oggetto scuro: invertiamo, così l'oggetto diventa bianco nella maschera.
        _, mask = cv2.threshold(
            gray_eq,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        # Oggetto chiaro.
        _, mask = cv2.threshold(
            gray_eq,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
            )

    # Rimuove puntini piccoli.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Chiude piccoli buchi.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask

def keep_largest_component(mask):
    """
    Tiene solo il componente connesso più grande.
    Input/output: uint8 0/255.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    if num_labels <= 1:
        return np.zeros_like(mask)

    # label 0 = sfondo, quindi parto da 1
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + np.argmax(areas)

    clean = np.zeros_like(mask)
    clean[labels == largest_label] = 255

    return clean


def fill_holes(mask):
    """
    Riempie i buchi interni della maschera binaria.
    Input/output: uint8 0/255.
    """
    h, w = mask.shape

    flood_filled = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    cv2.floodFill(flood_filled, flood_mask, (0, 0), 255)

    flood_filled_inv = cv2.bitwise_not(flood_filled)

    filled = mask | flood_filled_inv

    return filled


def select_main_component(mask):
    """
    Selezione rigida:
    1. trova componenti plausibili
    2. prende il più grande
    3. riempie buchi
    4. tiene di nuovo solo il componente più grande
    5. ricalcola le proprietà finali
    """

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    candidates = []

    for label_id in range(1, num_labels):  # 0 = sfondo
        area = stats[label_id, cv2.CC_STAT_AREA]

        if MIN_AREA <= area <= MAX_AREA:
            candidates.append((label_id, area))

    if len(candidates) == 0:
        return None, np.zeros_like(mask)

    # Componente candidato più grande
    best_label, best_area = max(candidates, key=lambda x: x[1])

    clean_mask = np.zeros_like(mask)
    clean_mask[labels == best_label] = 255

    # Riempie buchi interni
    clean_mask = fill_holes(clean_mask)

    # Passaggio cruciale: forza un solo componente finale
    clean_mask = keep_largest_component(clean_mask)

    # Ricalcola proprietà finali sulla maschera definitiva
    lab = label(clean_mask > 0)
    props = regionprops(lab)

    if len(props) == 0:
        return None, clean_mask

    # Ora deve essercene uno solo, ma per sicurezza prendo il maggiore
    final_prop = max(props, key=lambda p: p.area)

    return final_prop, clean_mask


def draw_overlay(frame_bgr, prop, clean_mask):
    overlay = frame_bgr.copy()

    contours, _ = cv2.findContours(
        clean_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Disegna solo il contorno esterno principale
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(overlay, [largest_contour], -1, (0, 255, 0), 1)

    if prop is not None:
        cy, cx = prop.centroid

        cx = int(round(cx))
        cy = int(round(cy))

        cv2.circle(overlay, (cx, cy), 4, (0, 0, 255), -1)

        text = f"area={int(prop.area)}"
        cv2.putText(
            overlay,
            text,
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    return overlay


# =========================
# MAIN LOOP
# =========================

image_files = collect_images(INPUT_FOLDER)

if len(image_files) == 0:
    raise RuntimeError(f"No images found in {INPUT_FOLDER}")

rows = []

for i, path in enumerate(image_files):
    frame = cv2.imread(str(path))

    if frame is None:
        print(f"Could not read image: {path}")
        continue

    frame_original = frame.copy()

    x_offset = 0
    y_offset = 0

    if ROI is not None:
        x, y, w, h = ROI
        frame = frame[y:y+h, x:x+w]
        x_offset = x
        y_offset = y

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_eq = preprocess(gray)
    mask = segment_lacrymaria(gray_eq)

    prop, clean_mask = select_main_component(mask)

    if prop is None:
        row = {
            "frame": i,
            "filename": path.name,
            "x_centroid_px": np.nan,
            "y_centroid_px": np.nan,
            "area_px": np.nan,
            "major_axis_length_px": np.nan,
            "minor_axis_length_px": np.nan,
            "orientation_rad": np.nan,
            "quality": 0
        }

        overlay = frame_original.copy()
        cv2.putText(
            overlay,
            "NO OBJECT DETECTED",
            (30, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        full_clean_mask = np.zeros(frame_original.shape[:2], dtype=np.uint8)

    else:
        cy, cx = prop.centroid

        row = {
            "frame": i,
            "filename": path.name,
            "x_centroid_px": cx + x_offset,
            "y_centroid_px": cy + y_offset,
            "area_px": prop.area,
            "major_axis_length_px": prop.major_axis_length,
            "minor_axis_length_px": prop.minor_axis_length,
            "orientation_rad": prop.orientation,
            "quality": 1
        }

        # Ricostruisci maschera full-frame se è stato fatto crop.
        full_clean_mask = np.zeros(frame_original.shape[:2], dtype=np.uint8)

        if ROI is None:
            full_clean_mask = clean_mask
        else:
            x, y, w, h = ROI
            full_clean_mask[y:y+h, x:x+w] = clean_mask

        overlay = draw_overlay(
            frame_original,
            prop,
            full_clean_mask
        )

    rows.append(row)

    out_overlay = OVERLAY_FOLDER / f"overlay_{i:04d}.png"
    out_mask = MASK_FOLDER / f"mask_{i:04d}.png"

    cv2.imwrite(str(out_overlay), overlay)
    cv2.imwrite(str(out_mask), full_clean_mask)

    print(f"Processed {i+1}/{len(image_files)}: {path.name}")


df = pd.DataFrame(rows)
csv_path = OUTPUT_FOLDER / "tracking_results.csv"
df.to_csv(csv_path, index=False)

print("\nDone.")
print(f"CSV saved to: {csv_path}")
print(f"Overlay frames saved to: {OVERLAY_FOLDER}")
print(f"Mask frames saved to: {MASK_FOLDER}")