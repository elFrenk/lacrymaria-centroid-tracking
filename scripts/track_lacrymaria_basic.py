import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.measure import label, regionprops


# =========================
# USER SETTINGS
# =========================

INPUT_FOLDER = Path(r"C:\Users\franc\Desktop\lacrymaria-centroid-tracking\frames")
OUTPUT_FOLDER = Path(r"C:\Users\franc\Desktop\lacrymaria-centroid-tracking\output")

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

# Direzione approssimativa verso cui si trova la testa/punta.
# Coordinate immagine:
# +x = destra
# +y = basso
#
# Per testa verso alto-destra: (1, -1)
# Per testa verso destra:      (1, 0)
# Per testa verso sinistra:    (-1, 0)
# Per testa verso basso-destra:(1, 1)
HEAD_DIRECTION_VECTOR = (1, -1)

# Endpoint robusti lungo l'asse principale.
# Invece di usare il pixel più estremo, usiamo bande terminali percentili.
ENDPOINT_LOW_PERCENTILE = 2.0
ENDPOINT_HIGH_PERCENTILE = 98.0
ENDPOINT_BAND_PERCENT = 3.0

# =========================
# SETUP
# =========================

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
OVERLAY_FOLDER = OUTPUT_FOLDER / "overlay_frames"
MASK_FOLDER = OUTPUT_FOLDER / "mask_frames"

OVERLAY_FOLDER.mkdir(exist_ok=True)
MASK_FOLDER.mkdir(exist_ok=True)


# =========================
# BASIC UTILITIES
# =========================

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
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    if num_labels <= 1:
        return np.zeros_like(mask)

    # label 0 = sfondo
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
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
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
    best_label, _ = max(candidates, key=lambda x: x[1])

    clean_mask = np.zeros_like(mask)
    clean_mask[labels == best_label] = 255

    # Riempie buchi interni
    clean_mask = fill_holes(clean_mask)

    # Forza un solo componente finale
    clean_mask = keep_largest_component(clean_mask)

    # Ricalcola proprietà finali sulla maschera definitiva
    lab = label(clean_mask > 0)
    props = regionprops(lab)

    if len(props) == 0:
        return None, clean_mask

    final_prop = max(props, key=lambda p: p.area)

    return final_prop, clean_mask


# =========================
# HEAD / BODY ENDPOINTS
# =========================

def compute_head_body_points(clean_mask, x_offset=0, y_offset=0):
    """
    Calcola head/body robusti lungo l'asse principale della maschera.

    Metodo:
    1. prende tutti i pixel bianchi della maschera
    2. calcola l'asse principale tramite PCA/SVD
    3. proietta i pixel lungo l'asse principale
    4. identifica due bande terminali tramite percentili
    5. calcola il centroide di ciascuna banda terminale
    6. assegna head/body usando HEAD_DIRECTION_VECTOR

    Questo evita che un singolo pixel spurio, una clorella inglobata o
    una piccola protuberanza del bordo definiscano la testa.
    """

    ys, xs = np.where(clean_mask > 0)

    if len(xs) < 20:
        return None

    coords = np.column_stack([xs, ys]).astype(float)  # [x, y]

    # Centroide geometrico dei pixel della maschera
    center = coords.mean(axis=0)

    # Coordinate centrate
    X = coords - center

    # PCA via SVD
    _, _, Vt = np.linalg.svd(X, full_matrices=False)

    # Direzione principale della nuvola di pixel
    main_axis = Vt[0]
    main_axis = main_axis / np.linalg.norm(main_axis)

    # Proiezioni lungo asse principale
    proj = X @ main_axis

    # Percentili robusti
    p_low = np.percentile(proj, ENDPOINT_LOW_PERCENTILE)
    p_high = np.percentile(proj, ENDPOINT_HIGH_PERCENTILE)

    # Ampiezza della banda terminale in percentuale della lunghezza proiettata
    proj_range = p_high - p_low

    if proj_range <= 0:
        return None

    band_width = (ENDPOINT_BAND_PERCENT / 100.0) * proj_range

    # Bande terminali robuste
    low_band_mask = proj <= (p_low + band_width)
    high_band_mask = proj >= (p_high - band_width)

    if low_band_mask.sum() < 3 or high_band_mask.sum() < 3:
        return None

    low_endpoint = coords[low_band_mask].mean(axis=0)
    high_endpoint = coords[high_band_mask].mean(axis=0)

    # Lunghezza robusta lungo la proiezione, non distanza Euclidea tra pixel estremi
    robust_length_px = p_high - p_low

    # Distanza euclidea tra i centroidi robusti delle due bande
    centroid_endpoint_distance_px = np.linalg.norm(high_endpoint - low_endpoint)

    # Assegna head/body usando una direzione preferenziale
    head_dir = np.array(HEAD_DIRECTION_VECTOR, dtype=float)

    if np.linalg.norm(head_dir) == 0:
        raise ValueError("HEAD_DIRECTION_VECTOR cannot be zero.")

    head_dir = head_dir / np.linalg.norm(head_dir)

    score_low = low_endpoint @ head_dir
    score_high = high_endpoint @ head_dir

    if score_high >= score_low:
        head = high_endpoint
        body = low_endpoint
    else:
        head = low_endpoint
        body = high_endpoint

    # Coordinate full-frame
    head_x = float(head[0] + x_offset)
    head_y = float(head[1] + y_offset)

    body_x = float(body[0] + x_offset)
    body_y = float(body[1] + y_offset)

    center_x = float(center[0] + x_offset)
    center_y = float(center[1] + y_offset)

    # Vettore body -> head
    axis_bh = np.array([head_x - body_x, head_y - body_y], dtype=float)
    axis_bh_norm = np.linalg.norm(axis_bh)

    if axis_bh_norm > 0:
        axis_bh_unit = axis_bh / axis_bh_norm
    else:
        axis_bh_unit = np.array([np.nan, np.nan])

    # Angolo dell'asse body-head in coordinate immagine
    # Nota: y cresce verso il basso.
    body_head_angle_rad = np.arctan2(head_y - body_y, head_x - body_x)

    return {
        "head_x_px": head_x,
        "head_y_px": head_y,
        "body_x_px": body_x,
        "body_y_px": body_y,
        "endpoint_center_x_px": center_x,
        "endpoint_center_y_px": center_y,

        # Lunghezza robusta lungo l'asse principale
        "end_to_end_length_px": float(robust_length_px),

        # Distanza euclidea tra centroidi terminali robusti
        "endpoint_centroid_distance_px": float(centroid_endpoint_distance_px),

        "body_to_head_ex": float(axis_bh_unit[0]),
        "body_to_head_ey": float(axis_bh_unit[1]),
        "body_head_angle_rad": float(body_head_angle_rad),

        # Diagnostica utile
        "endpoint_low_percentile": float(ENDPOINT_LOW_PERCENTILE),
        "endpoint_high_percentile": float(ENDPOINT_HIGH_PERCENTILE),
        "endpoint_band_percent": float(ENDPOINT_BAND_PERCENT),
    }

def empty_head_body_data():
    """
    Dizionario vuoto per frame in cui non vengono trovati endpoints.
    """
    return {
        "head_x_px": np.nan,
        "head_y_px": np.nan,
        "body_x_px": np.nan,
        "body_y_px": np.nan,
        "endpoint_center_x_px": np.nan,
        "endpoint_center_y_px": np.nan,
        "end_to_end_length_px": np.nan,
        "endpoint_centroid_distance_px": np.nan,
        "body_to_head_ex": np.nan,
        "body_to_head_ey": np.nan,
        "body_head_angle_rad": np.nan,
        "endpoint_low_percentile": np.nan,
        "endpoint_high_percentile": np.nan,
        "endpoint_band_percent": np.nan,
    }


# =========================
# OVERLAY
# =========================

def draw_overlay(frame_bgr, prop, clean_mask_full, endpoint_data=None):
    """
    Disegna:
    - contorno verde della maschera
    - centroide rosso
    - body blu
    - head giallo
    - linea body-head ciano
    """
    overlay = frame_bgr.copy()

    contours, _ = cv2.findContours(
        clean_mask_full,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Disegna solo il contorno esterno principale
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(overlay, [largest_contour], -1, (0, 255, 0), 1)

    # Centroide della regione segmentata
    if prop is not None:
        cy, cx = prop.centroid

        # Attenzione: se ROI non è None, prop è in coordinate ROI.
        # Il centroide full-frame viene già salvato nel CSV.
        # Qui per il disegno usiamo endpoint_center se disponibile,
        # altrimenti il prop locale è corretto solo quando ROI=None.
        if endpoint_data is not None and not np.isnan(endpoint_data["endpoint_center_x_px"]):
            cx_draw = int(round(endpoint_data["endpoint_center_x_px"]))
            cy_draw = int(round(endpoint_data["endpoint_center_y_px"]))
        else:
            cx_draw = int(round(cx))
            cy_draw = int(round(cy))

        cv2.circle(overlay, (cx_draw, cy_draw), 4, (0, 0, 255), -1)

        text = f"area={int(prop.area)}"
        cv2.putText(
            overlay,
            text,
            (cx_draw + 8, cy_draw - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    # Head/body endpoints
    if endpoint_data is not None:
        hx = endpoint_data["head_x_px"]
        hy = endpoint_data["head_y_px"]
        bx = endpoint_data["body_x_px"]
        by = endpoint_data["body_y_px"]

        if not any(np.isnan([hx, hy, bx, by])):
            head = (int(round(hx)), int(round(hy)))
            body = (int(round(bx)), int(round(by)))

            # body: blu
            cv2.circle(overlay, body, 5, (255, 0, 0), -1)

            # head: giallo
            cv2.circle(overlay, head, 5, (0, 255, 255), -1)

            # asse body-head: ciano
            cv2.line(overlay, body, head, (255, 255, 0), 1)

            cv2.putText(
                overlay,
                "body",
                (body[0] + 6, body[1] + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 0),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                overlay,
                "head",
                (head[0] + 6, head[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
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
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)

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

        row.update(empty_head_body_data())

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

        endpoint_data = compute_head_body_points(
            clean_mask,
            x_offset=x_offset,
            y_offset=y_offset
        )

        if endpoint_data is None:
            endpoint_data = empty_head_body_data()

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

        row.update(endpoint_data)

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
            full_clean_mask,
            endpoint_data=endpoint_data
        )

    rows.append(row)

    out_overlay = OVERLAY_FOLDER / f"overlay_{i:04d}.png"
    out_mask = MASK_FOLDER / f"mask_{i:04d}.png"

    cv2.imwrite(str(out_overlay), overlay)
    cv2.imwrite(str(out_mask), full_clean_mask)

    print(f"Processed {i+1}/{len(image_files)}: {path.name}")


# =========================
# SAVE CSV
# =========================

df = pd.DataFrame(rows)
csv_path = OUTPUT_FOLDER / "tracking_results.csv"
df.to_csv(csv_path, index=False)

print("\nDone.")
print(f"CSV saved to: {csv_path}")
print(f"Overlay frames saved to: {OVERLAY_FOLDER}")
print(f"Mask frames saved to: {MASK_FOLDER}")