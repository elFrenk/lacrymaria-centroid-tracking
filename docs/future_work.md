# Future Work

The current pipeline extracts centroid-based global kinematics. It does not yet describe the full deformable motion of *Lacrymaria*.

## End-to-end length

The next step is to estimate the apparent end-to-end length of the segmented organism.

A possible approach is:

- compute the main body axis;
- project all mask pixels onto that axis;
- identify the two extreme points;
- compute the end-to-end distance.

This would provide a first approximation of elongation.

## Body and tip detection

A more model-relevant step is to distinguish:

    body point
    tip point

This would allow extraction of:

    body-tip distance
    body-tip velocity
    extension and retraction cycles

## Centerline extraction

For more complete deformable-body kinematics, the mask should be converted into a skeleton or centerline.

This would allow measurement of:

- arclength;
- curvature;
- bending dynamics;
- local shape changes.

## Mechanical modeling

The final goal is to connect microscopy-derived kinematics to reduced mechanical models.

The current centroid-based pipeline provides a first validation that the observed motion is largely organized along a principal direction. Future body-tip and centerline measurements will be more directly connected to 0D and 1D mechanical models.