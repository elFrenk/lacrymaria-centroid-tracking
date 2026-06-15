import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import savgol_filter


# ============================================================
# USER SETTINGS
# ============================================================

CSV_PATH = Path(r"C:\Users\franc\Desktop\lacry_track_100_frames\output\tracking_results.csv")
OUTPUT_FOLDER = CSV_PATH.parent / "plots_clean"

FPS = 25
PIXEL_SIZE_CAMERA_UM = 2.74
OBJECTIVE_MAGNIFICATION = 10.0
CAMERA_ADAPTER_MAGNIFICATION = 1.0
UM_PER_PIXEL = (
    PIXEL_SIZE_CAMERA_UM /
    (OBJECTIVE_MAGNIFICATION * CAMERA_ADAPTER_MAGNIFICATION)
)

# Frame sicuramente problematici, confermati guardando overlay/video.
# Esempio: BAD_FRAMES_MANUAL = [6, 37, 58]
# BAD_FRAMES_MANUAL = []
BAD_FRAMES_MANUAL = [6, 12, 16, 20, 34, 35, 36, 37, 38, 39, 44, 46, 47, 59, 66, 67, 77, 82, 83, 89, 90, 91, 95, 96, 97,98,99,100]

# Soglie automatiche per suggerire frame sospetti.
AREA_REL_THRESHOLD = 0.08       # 8% rispetto alla mediana
MAJOR_REL_THRESHOLD = 0.08      # 8% rispetto alla mediana
MINOR_REL_THRESHOLD = 0.08      # 8% rispetto alla mediana
JUMP_Z_THRESHOLD = 3.0          # outlier su salto centroide

# Interpolazione dei bad frames:
# True = usa interpolazione lineare per plot puliti
# False = rimuove i bad frames dai plot
INTERPOLATE_BAD_FRAMES = True

# Smoothing Savitzky-Golay per s(t)
SMOOTH_WINDOW = 11   # dispari, <= numero di frame
SMOOTH_POLY = 2


# ============================================================
# SETUP
# ============================================================

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

df_raw = pd.read_csv(CSV_PATH)

if "quality" in df_raw.columns:
    df_raw = df_raw[df_raw["quality"] == 1].copy()

if len(df_raw) == 0:
    raise RuntimeError("No valid rows found. Check quality column or CSV.")

df_raw = df_raw.sort_values("frame").reset_index(drop=True)


# ============================================================
# UNIT CONVERSION
# ============================================================

df = df_raw.copy()

if FPS is not None:
    df["time"] = df["frame"] / FPS
    x_time = df["time"]
    x_label_time = "time [s]"
else:
    df["time"] = df["frame"]
    x_time = df["frame"]
    x_label_time = "frame"

if UM_PER_PIXEL is not None:
    df["x"] = df["x_centroid_px"] * UM_PER_PIXEL
    df["y"] = df["y_centroid_px"] * UM_PER_PIXEL
    df["major_axis"] = df["major_axis_length_px"] * UM_PER_PIXEL
    df["minor_axis"] = df["minor_axis_length_px"] * UM_PER_PIXEL
    df["area"] = df["area_px"] * UM_PER_PIXEL**2

    space_unit = "µm"
    area_unit = "µm²"
else:
    df["x"] = df["x_centroid_px"]
    df["y"] = df["y_centroid_px"]
    df["major_axis"] = df["major_axis_length_px"]
    df["minor_axis"] = df["minor_axis_length_px"]
    df["area"] = df["area_px"]

    space_unit = "px"
    area_unit = "px²"

df["orientation_deg"] = np.rad2deg(df["orientation_rad"])


# ============================================================
# AUTOMATIC BAD-FRAME SUGGESTION
# ============================================================

df["area_rel"] = df["area"] / df["area"].median() - 1.0
df["major_rel"] = df["major_axis"] / df["major_axis"].median() - 1.0
df["minor_rel"] = df["minor_axis"] / df["minor_axis"].median() - 1.0

df["step_distance"] = np.sqrt(df["x"].diff()**2 + df["y"].diff()**2)

step_median = df["step_distance"].median()
step_std = df["step_distance"].std()

if np.isfinite(step_std) and step_std > 0:
    df["jump_z"] = (df["step_distance"] - step_median) / step_std
else:
    df["jump_z"] = 0.0

bad_area = df[np.abs(df["area_rel"]) > AREA_REL_THRESHOLD]["frame"].tolist()
bad_major = df[np.abs(df["major_rel"]) > MAJOR_REL_THRESHOLD]["frame"].tolist()
bad_minor = df[np.abs(df["minor_rel"]) > MINOR_REL_THRESHOLD]["frame"].tolist()
bad_jump = df[df["jump_z"] > JUMP_Z_THRESHOLD]["frame"].tolist()

bad_auto = sorted(set(bad_area + bad_major + bad_minor + bad_jump))
bad_manual = sorted(set(BAD_FRAMES_MANUAL))
bad_all = sorted(set(bad_auto + bad_manual))

df["is_bad_auto"] = df["frame"].isin(bad_auto).astype(int)
df["is_bad_manual"] = df["frame"].isin(bad_manual).astype(int)
df["is_bad_frame"] = df["frame"].isin(bad_all).astype(int)


print("\nSuggested bad frames from automatic QC:")
print(bad_auto)

print("\nManual bad frames:")
print(bad_manual)

print("\nAll bad frames used for cleaning:")
print(bad_all)

print("\nBad-frame diagnostic table:")
diagnostic_cols = [
    "frame",
    "area",
    "area_rel",
    "major_axis",
    "major_rel",
    "minor_axis",
    "minor_rel",
    "step_distance",
    "jump_z",
    "is_bad_auto",
    "is_bad_manual"
]
print(df[df["is_bad_frame"] == 1][diagnostic_cols])


# ============================================================
# CLEAN DATASET
# ============================================================

df_clean = df.copy()

cols_to_clean = [
    "x",
    "y",
    "area",
    "major_axis",
    "minor_axis",
    "orientation_rad",
    "orientation_deg"
]

if len(bad_all) > 0:
    if INTERPOLATE_BAD_FRAMES:
        df_clean.loc[df_clean["is_bad_frame"] == 1, cols_to_clean] = np.nan
        df_clean[cols_to_clean] = df_clean[cols_to_clean].interpolate(
            method="linear",
            limit_direction="both"
        )
    else:
        df_clean = df_clean[df_clean["is_bad_frame"] == 0].copy()

# Aggiorna asse temporale pulito
if FPS is not None:
    x_time_clean = df_clean["time"]
else:
    x_time_clean = df_clean["frame"]


# ============================================================
# PRINCIPAL TRAJECTORY COORDINATES s,n
# ============================================================

# PCA sulla traiettoria pulita del centroide
X = np.column_stack([
    df_clean["x"].values - df_clean["x"].mean(),
    df_clean["y"].values - df_clean["y"].mean()
])

U, S, Vt = np.linalg.svd(X, full_matrices=False)

e_s = Vt[0]   # direzione principale del moto
e_n = Vt[1]   # direzione laterale

df_clean["s_path"] = X @ e_s
df_clean["n_path"] = X @ e_n

# Porta s_path a partire dal valore iniziale
df_clean["s_path"] = df_clean["s_path"] - df_clean["s_path"].iloc[0]

# Per convenzione: se il moto medio va in direzione negativa, ribalta s
if df_clean["s_path"].iloc[-1] < df_clean["s_path"].iloc[0]:
    df_clean["s_path"] *= -1
    df_clean["n_path"] *= -1


# ============================================================
# SMOOTHING AND VELOCITY ALONG s(t)
# ============================================================

n_points = len(df_clean)

window = SMOOTH_WINDOW

# window deve essere dispari e <= n_points
if window >= n_points:
    window = n_points - 1 if n_points % 2 == 0 else n_points

if window % 2 == 0:
    window -= 1

if window < 3:
    df_clean["s_smooth"] = df_clean["s_path"]
    df_clean["n_smooth"] = df_clean["n_path"]
else:
    df_clean["s_smooth"] = savgol_filter(
        df_clean["s_path"],
        window_length=window,
        polyorder=min(SMOOTH_POLY, window - 1)
    )
    df_clean["n_smooth"] = savgol_filter(
        df_clean["n_path"],
        window_length=window,
        polyorder=min(SMOOTH_POLY, window - 1)
    )

if FPS is not None:
    dt = 1.0 / FPS
    df_clean["v_smooth"] = np.gradient(df_clean["s_smooth"], dt)
    velocity_unit = f"{space_unit}/s"
else:
    df_clean["v_smooth"] = np.gradient(df_clean["s_smooth"])
    velocity_unit = f"{space_unit}/frame"

# Velocità raw lungo s, solo per confronto
if FPS is not None:
    df_clean["v_raw_s"] = df_clean["s_path"].diff() * FPS
else:
    df_clean["v_raw_s"] = df_clean["s_path"].diff()


# ============================================================
# SAVE CSVs
# ============================================================

raw_qc_csv = OUTPUT_FOLDER / "tracking_results_with_qc_raw.csv"
clean_csv = OUTPUT_FOLDER / "tracking_results_clean_interpolated.csv"

df.to_csv(raw_qc_csv, index=False)
df_clean.to_csv(clean_csv, index=False)


# ============================================================
# PLOTS
# ============================================================

# 1. XY trajectory: raw vs clean
plt.figure(figsize=(6, 6))
plt.plot(df["x"], df["y"], marker="o", markersize=2, linewidth=1, alpha=0.35, label="raw")
plt.plot(df_clean["x"], df_clean["y"], marker="o", markersize=2, linewidth=1.5, label="clean")

if len(bad_all) > 0:
    bad_df = df[df["is_bad_frame"] == 1]
    plt.scatter(bad_df["x"], bad_df["y"], s=40, marker="x", label="bad frames")

plt.scatter(df_clean["x"].iloc[0], df_clean["y"].iloc[0], s=60, label="start")
plt.scatter(df_clean["x"].iloc[-1], df_clean["y"].iloc[-1], s=60, label="end")

plt.gca().invert_yaxis()
plt.axis("equal")
plt.xlabel(f"x [{space_unit}]")
plt.ylabel(f"y [{space_unit}]")
plt.title("Centroid trajectory: raw vs clean")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "trajectory_xy_raw_vs_clean.png", dpi=300)
plt.close()


# 2. x,y vs time
plt.figure(figsize=(8, 4))
plt.plot(x_time_clean, df_clean["x"], label="x clean")
plt.plot(x_time_clean, df_clean["y"], label="y clean")
plt.xlabel(x_label_time)
plt.ylabel(f"position [{space_unit}]")
plt.title("Centroid coordinates, clean")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "centroid_coordinates_clean.png", dpi=300)
plt.close()


# 3. Area QC
plt.figure(figsize=(8, 4))
plt.plot(x_time, df["area"], label="raw area")
plt.plot(x_time_clean, df_clean["area"], label="clean area")

if len(bad_all) > 0:
    bad_df = df[df["is_bad_frame"] == 1]
    plt.scatter(
        bad_df["time"] if FPS is not None else bad_df["frame"],
        bad_df["area"],
        marker="x",
        s=50,
        label="bad frames"
    )

plt.xlabel(x_label_time)
plt.ylabel(f"area [{area_unit}]")
plt.title("Segmented area QC")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "area_qc_raw_vs_clean.png", dpi=300)
plt.close()


# 4. Relative area change
plt.figure(figsize=(8, 4))
plt.plot(x_time, 100 * df["area_rel"])
plt.axhline(100 * AREA_REL_THRESHOLD, linestyle="--", linewidth=1)
plt.axhline(-100 * AREA_REL_THRESHOLD, linestyle="--", linewidth=1)
plt.xlabel(x_label_time)
plt.ylabel("area variation [%]")
plt.title("Relative area variation")
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "area_relative_variation.png", dpi=300)
plt.close()


# 5. Equivalent ellipse axes
plt.figure(figsize=(8, 4))
plt.plot(x_time_clean, df_clean["major_axis"], label="major axis")
plt.plot(x_time_clean, df_clean["minor_axis"], label="minor axis")
plt.xlabel(x_label_time)
plt.ylabel(f"length [{space_unit}]")
plt.title("Equivalent ellipse axes, clean")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "ellipse_axes_clean.png", dpi=300)
plt.close()


# 6. Orientation
plt.figure(figsize=(8, 4))
plt.plot(x_time_clean, df_clean["orientation_deg"])
plt.xlabel(x_label_time)
plt.ylabel("orientation [deg]")
plt.title("Equivalent ellipse orientation, clean")
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "orientation_clean.png", dpi=300)
plt.close()


# 7. Principal coordinates trajectory
plt.figure(figsize=(6, 4))
plt.plot(df_clean["s_path"], df_clean["n_path"], marker="o", markersize=2, linewidth=1)
plt.xlabel(f"s [{space_unit}]")
plt.ylabel(f"n [{space_unit}]")
plt.title("Trajectory in principal coordinates")
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "trajectory_principal_coordinates.png", dpi=300)
plt.close()


# 8. s(t)
plt.figure(figsize=(8, 4))
plt.plot(x_time_clean, df_clean["s_path"], alpha=0.45, label="s raw clean")
plt.plot(x_time_clean, df_clean["s_smooth"], label="s smoothed")
plt.xlabel(x_label_time)
plt.ylabel(f"s [{space_unit}]")
plt.title("Motion along main trajectory")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "s_along_trajectory.png", dpi=300)
plt.close()


# 9. n(t)
plt.figure(figsize=(8, 4))
plt.plot(x_time_clean, df_clean["n_path"], alpha=0.45, label="n raw clean")
plt.plot(x_time_clean, df_clean["n_smooth"], label="n smoothed")
plt.xlabel(x_label_time)
plt.ylabel(f"n [{space_unit}]")
plt.title("Lateral deviation from main trajectory")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "n_lateral_deviation.png", dpi=300)
plt.close()


# 10. Velocity along s
plt.figure(figsize=(8, 4))
plt.plot(x_time_clean, df_clean["v_raw_s"], alpha=0.35, label="raw")
plt.plot(x_time_clean, df_clean["v_smooth"], label="smoothed")
plt.xlabel(x_label_time)
plt.ylabel(f"velocity along s [{velocity_unit}]")
plt.title("Velocity along main trajectory")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "velocity_along_s.png", dpi=300)
plt.close()


# 11. Summary panel
fig, axs = plt.subplots(3, 2, figsize=(12, 10))

axs[0, 0].plot(df_clean["x"], df_clean["y"], marker="o", markersize=2, linewidth=1)
axs[0, 0].invert_yaxis()
axs[0, 0].axis("equal")
axs[0, 0].set_title("Clean centroid trajectory")
axs[0, 0].set_xlabel(f"x [{space_unit}]")
axs[0, 0].set_ylabel(f"y [{space_unit}]")

axs[0, 1].plot(x_time_clean, df_clean["s_path"], alpha=0.45, label="raw")
axs[0, 1].plot(x_time_clean, df_clean["s_smooth"], label="smoothed")
axs[0, 1].set_title("Motion along main trajectory")
axs[0, 1].set_xlabel(x_label_time)
axs[0, 1].set_ylabel(f"s [{space_unit}]")
axs[0, 1].legend()

axs[1, 0].plot(x_time_clean, df_clean["n_path"], alpha=0.45, label="raw")
axs[1, 0].plot(x_time_clean, df_clean["n_smooth"], label="smoothed")
axs[1, 0].set_title("Lateral deviation")
axs[1, 0].set_xlabel(x_label_time)
axs[1, 0].set_ylabel(f"n [{space_unit}]")
axs[1, 0].legend()

axs[1, 1].plot(x_time_clean, df_clean["v_raw_s"], alpha=0.35, label="raw")
axs[1, 1].plot(x_time_clean, df_clean["v_smooth"], label="smoothed")
axs[1, 1].set_title("Velocity along s")
axs[1, 1].set_xlabel(x_label_time)
axs[1, 1].set_ylabel(f"v_s [{velocity_unit}]")
axs[1, 1].legend()

axs[2, 0].plot(x_time, df["area"], alpha=0.4, label="raw")
axs[2, 0].plot(x_time_clean, df_clean["area"], label="clean")
axs[2, 0].set_title("Segmented area")
axs[2, 0].set_xlabel(x_label_time)
axs[2, 0].set_ylabel(f"area [{area_unit}]")
axs[2, 0].legend()

axs[2, 1].plot(x_time_clean, df_clean["orientation_deg"])
axs[2, 1].set_title("Orientation")
axs[2, 1].set_xlabel(x_label_time)
axs[2, 1].set_ylabel("orientation [deg]")

plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "summary_panel_clean.png", dpi=300)
plt.close()


print("\nDone.")
print(f"Plots saved in: {OUTPUT_FOLDER}")
print(f"Raw QC CSV saved as: {raw_qc_csv}")
print(f"Clean CSV saved as: {clean_csv}")