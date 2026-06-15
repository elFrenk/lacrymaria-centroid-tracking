# Method

This document describes the image-analysis pipeline used to extract centroid-based kinematics from microscopy frames of *Lacrymaria*.

## Segmentation

Each microscopy frame is converted to grayscale and preprocessed to improve contrast. The organism is segmented as a binary mask.

The mask convention is:

    white = segmented organism
    black = background

## Morphological cleaning

The binary mask is cleaned using morphological operations. Internal holes are filled so that internal texture is not interpreted as background.

## Main component selection

The largest plausible connected component is selected as the organism. This assumes that the organism is the dominant segmented object inside the field of view or region of interest.

## Extracted quantities

For each frame, the pipeline extracts:

- centroid position;
- segmented area;
- equivalent ellipse major axis;
- equivalent ellipse minor axis;
- equivalent ellipse orientation.

The equivalent ellipse quantities are mainly used as shape descriptors and quality-control variables.

## Principal trajectory coordinates

The centroid trajectory is projected onto its principal direction of motion using PCA.

This produces:

    s(t): longitudinal coordinate along the dominant trajectory direction
    n(t): transverse coordinate measuring lateral deviation

This is useful when the observed motion is approximately one-dimensional.

## Velocity estimation

Velocity is estimated from the smoothed longitudinal coordinate s(t), rather than directly from frame-to-frame centroid differences.