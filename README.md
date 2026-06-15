# lacrymaria-centroid-tracking

A reproducible Python pipeline for extracting centroid-based kinematics from microscopy image sequences of *Lacrymaria*.

This project provides a first quantitative layer between raw microscopy observations and reduced mechanical modeling. It includes frame normalization, organism segmentation, centroid tracking, visual quality control, bad-frame handling, and projection of the measured trajectory onto its principal direction of motion.

The current pipeline should be interpreted as a robust baseline for global kinematic extraction. It does not yet perform full body-tip tracking or centerline reconstruction.

## Motivation

Microscopy videos of *Lacrymaria* are difficult to analyze directly because the organism is deformable, the image contrast may vary, and the background can contain small spherical particles that occasionally interfere with segmentation.

As a first controlled step, this project focuses on the global motion of the segmented organism. The main observable is the centroid of the detected body mask. This allows us to transform a raw microscopy sequence into a measurable and inspectable trajectory.

The pipeline was developed to answer a practical question:

Can we extract a reliable reduced kinematic observable from microscopy frames, before moving toward more complex body-tip and centerline tracking?

## Current scope

The current version extracts centroid-based global kinematics.

It measures:

```
x_centroid(t), y_centroid(t)
```

from the segmented organism mask.

The centroid trajectory is then projected onto its principal direction of motion, producing two coordinates:

```
s(t): displacement along the main trajectory direction
n(t): lateral deviation from the main trajectory direction
```

This transformation is useful because the observed motion is often approximately one-dimensional in the image plane. Instead of interpreting x(t) and y(t) separately, the trajectory can be described using a longitudinal coordinate s(t) and a transverse coordinate n(t).

## What the pipeline currently does

The pipeline currently supports:

* normalization of raw microscopy frames into clean 8-bit PNG images;
* segmentation of the organism from the image background;
* morphological cleaning of the binary mask;
* hole filling inside the detected body region;
* selection of the main connected component;
* extraction of centroid, area, equivalent ellipse axes, and orientation;
* generation of binary masks and overlay images for inspection;
* quantitative quality control based on area changes, centroid jumps, and shape descriptors;
* manual marking of bad frames;
* interpolation of isolated corrupted frames;
* exclusion of long unreliable intervals;
* PCA-based projection of the centroid trajectory into longitudinal and transverse coordinates;
* smoothed velocity estimation along the main trajectory direction.

## What the pipeline does not do yet

The current version does not yet extract:

* body point;
* proboscis tip;
* body-tip distance;
* centerline;
* arclength;
* local curvature;
* full deformable-body kinematics.

These quantities are planned extensions. The present repository should therefore be understood as a first reproducible layer for microscopy-based kinematic analysis, not as a final full-shape tracking algorithm.

## Repository structure

Recommended structure:

```
lacrymaria-kinematics/
|
|-- README.md
|-- requirements.txt
|-- .gitignore
|
|-- scripts/
|   |-- normalize_frames.py
|   |-- track_lacrymaria_basic.py
|   |-- plot_tracking_results.py
|
|-- data/
|   |-- README.md
|   |-- raw_frames/
|   |-- normalized_frames/
|
|-- results/
|   |-- README.md
|   |-- overlays/
|   |-- masks/
|   |-- plots/
|   |-- csv/
|
|-- example_outputs/
|   |-- example_overlay.png
|   |-- example_mask.png
|   |-- example_summary_panel.png
|
|-- docs/
    |-- method.md
    |-- quality_control.md
    |-- future_work.md
```

## Workflow

### 1. Normalize frames

Raw microscopy frames may have inconsistent formats, bit depths, metadata, or color channels. The normalization script converts them into clean 8-bit PNG images.

Command:

```
python scripts/normalize_frames.py
```

Typical input:

```
data/raw_frames/
```

Typical output:

```
data/normalized_frames/
```

### 2. Run segmentation and centroid tracking

The tracking script reads the normalized frames, segments the organism, extracts the main connected component, and saves centroid-based measurements.

Command:

```
python scripts/track_lacrymaria_basic.py
```

Typical outputs:

```
results/masks/
results/overlays/
results/csv/tracking_results.csv
```

The overlay images are essential for visual inspection. They show the original microscopy frame together with the detected contour and centroid.

### 3. Plot, clean, and inspect the trajectory

The plotting script reads the tracking CSV, performs quality-control diagnostics, handles bad frames, computes PCA trajectory coordinates, and generates summary plots.

Command:

```
python scripts/plot_tracking_results.py
```

Typical outputs:

```
results/plots/
results/csv/tracking_results_with_qc_raw.csv
results/csv/tracking_results_clean_interpolated.csv
```

## Main outputs

### Raw tracking CSV

The raw tracking CSV contains one row per frame, including:

* frame index;
* centroid position;
* segmented area;
* equivalent ellipse major axis;
* equivalent ellipse minor axis;
* equivalent ellipse orientation;
* quality flag.

### Overlay frames

Overlay frames are used for visual quality control.

They show:

* the original microscopy image;
* the detected organism contour;
* the centroid position;
* frame-level annotations.

### Binary masks

Binary masks show the detected organism region.

In the mask:

```
white = segmented organism
black = background
```

These masks make it possible to check whether the segmentation is stable or contaminated by nearby particles.

### PCA trajectory plots

The centroid trajectory is projected onto its principal direction of motion.

The two resulting coordinates are:

```
s(t): longitudinal motion along the main trajectory
n(t): lateral deviation from the main trajectory
```

This is useful when the organism moves approximately along a single spatial direction.

### Smoothed velocity

Velocity is estimated from the smoothed longitudinal coordinate s(t), rather than directly from noisy frame-to-frame centroid differences.

This reduces the effect of segmentation noise and isolated corrupted frames.

## Quality control

Quality control is a central part of the pipeline.

A common issue is the accidental inclusion of nearby spherical particles into the organism mask. These particles can distort:

* segmented area;
* centroid position;
* equivalent ellipse axes;
* orientation;
* velocity estimates.

For this reason, the pipeline combines automatic diagnostics with manual inspection.

Suspicious frames can be suggested using:

* sudden changes in segmented area;
* sudden jumps in centroid position;
* abrupt changes in equivalent ellipse axes;
* abnormal velocity spikes.

However, automatic detection should not be used blindly. Suspicious frames should be checked using overlay images or overlay videos.

## Bad-frame handling

Bad frames are separated into two categories.

### Isolated bad frames

Single corrupted frames, or very short corrupted intervals, can be interpolated if the surrounding frames are reliable.

This is useful when a small segmentation artifact briefly contaminates the mask.

### Long corrupted intervals

Long sequences of corrupted frames should not be interpolated.

Interpolation across long intervals creates artificial trajectories that may appear smooth but are not experimentally observed.

These intervals should be excluded from quantitative fitting or treated as separate unreliable segments.

Recommended rule:

```
1-2 consecutive bad frames: interpolate
3-4 consecutive bad frames: interpolate with caution
more than 4 consecutive bad frames: exclude or split the analysis
```

The raw tracking CSV should always be preserved. Cleaned or interpolated data should be saved separately.

## Relation to mechanical modeling

This pipeline provides a first experimental observable for reduced mechanical modeling.

The PCA-projected centroid coordinate s(t) is not the body-tip extension length. It is a global centroid-based observable.

However, it is still useful because it shows whether the observed motion is mainly organized along a single spatial direction. This supports the use of reduced one-dimensional kinematic variables as a first approximation.

The current output can be used to estimate:

* characteristic displacement scales;
* characteristic time scales;
* longitudinal centroid velocity;
* lateral deviation from the main trajectory;
* reliability of the segmentation procedure;
* suitability of a reduced one-dimensional description.

The next modeling-relevant step is to move from centroid tracking to body-tip tracking.

## Scientific interpretation

The current pipeline should be interpreted as follows:

The segmented organism centroid provides a global kinematic descriptor of the observed motion. After projection onto the principal trajectory direction, the motion can be represented by a longitudinal coordinate s(t) and a transverse coordinate n(t). If n(t) remains small compared to s(t), the observed centroid dynamics are approximately one-dimensional.

This supports a reduced kinematic description as a first step toward minimal mechanical modeling.

At the same time, the centroid is not a primary biological variable. It can move because of translation, deformation, rotation, or segmentation artifacts. Therefore, centroid tracking should not be confused with direct measurement of proboscis extension or body-tip distance.

## Future work

Planned extensions include:

* apparent end-to-end length estimation;
* body and tip point detection;
* body-tip distance extraction;
* skeleton-based centerline reconstruction;
* arclength estimation;
* local curvature estimation;
* calibration of reduced 0D and 1D mechanical models;
* comparison between centroid-based, endpoint-based, and centerline-based kinematics.

## Status

Current status:

```
Baseline centroid-tracking pipeline completed.
```

The current implementation provides a reproducible first layer for microscopy-based kinematic analysis of *Lacrymaria*. It is designed to be transparent, inspectable, and extendable toward more complete deformable-body tracking.
