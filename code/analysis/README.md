# TedFace-Flow Morphometry and Statistical Analysis

This directory contains scripts for muscle volume and maximum
cross-sectional area (MCSA) measurement and patient-level statistical
analysis.

The quantitative evaluation covers eight extraocular muscles, comprising
the superior, inferior, medial and lateral rectus muscles of both eyes.

## Analysis scripts and workflow

| Script | Function |
|---|---|
| `morphometry.py` | Defines muscle volume and MCSA measurements from segmentation masks. |
| `extract_generated_morphometry.py` | Extracts muscle measurements from generated-image segmentation masks. |
| `extract_gt_morphometry.py` | Extracts reference muscle measurements from clinical CT-derived masks. |
| `proxy_group_analysis.py` | Performs single-run statistical analysis, including evaluation of individual ablation configurations. |
| `multiseed_formal_reanalysis.py` | Performs patient-level multi-seed aggregation, statistical testing and sensitivity analysis. |

## Morphometric measurements

Muscle volume is calculated from all voxels assigned to the corresponding
muscle label.

The current implementation estimates MCSA perpendicular to the principal
muscle axis, which is determined from the largest connected component.
All labelled voxels contribute to the area calculation.

Measurements are recorded as missing when the muscle volume is below
50 mm³ or when a valid MCSA cannot be obtained.

## Reference groups and statistical analysis

For each muscle and measurement type, the lower and higher reference
groups are defined using the 30th and 70th percentiles of clinical CT
measurements within the eligible patient subset.

Patients with reference measurements at or below the 30th percentile
form the lower group, while those at or above the 70th percentile
form the higher group.

The relative change from the fixed atlas is calculated as follows.

`Relative change (%) = 100 × (Generated measurement − Atlas measurement) / Atlas measurement`

The group difference is calculated by subtracting the mean relative
change of the lower group from that of the higher group and is
reported in percentage points (pp).

### Multi-seed aggregation and missing-data handling

The patient is the independent statistical unit.

- **Primary analysis:** All three seeds (2026, 42 and 1024) must provide
  valid measurements before calculating the patient-level mean.
- **Sensitivity analysis:** At least two valid seeds are required, and
  the available measurements are averaged.

Missing measurements are never replaced with zeros.

Reference-group thresholds are recalculated within the eligible
patient subset for each muscle, measurement type and missing-data rule.

### Statistical testing and patient correspondence

The multi-seed analysis includes Welch's t-test, Hedges' g, 10,000
bootstrap resamples for 95% confidence interval estimation and 10,000
group-label permutations.

Benjamini-Hochberg correction is applied separately across the eight
MCSA comparisons and eight volume comparisons for each statistical
test family and missing-data rule.

Patient correspondence is evaluated using 10,000 random reassignments
excluding self-matches. Each permutation uses a common 74-patient
reassignment across all eight muscles and both measurement types.

## Input data requirements

| Input | Description |
|---|---|
| Reference CT masks | A JSON manifest containing a `data` list with `anon_id` and `label` (CT segmentation mask path) for each patient. |
| Generated masks | Segmentation masks derived from generated orbital proxy images. |
| Reference measurement CSV | Patient-level muscle volume and MCSA measurements from clinical CT. |
| Generated measurement CSV | Patient-level muscle measurements for each inference run. |
| Fixed atlas | The shared orbital atlas mask or its corresponding measurement table. |

Each individual measurement CSV contains a `file_id` column and
16 measurement columns corresponding to eight rectus muscles and
two measurement types (MCSA and volume).

Consistent anonymized patient identifiers must be used across all
reference and generated measurement files.

The multi-seed analysis additionally requires a merged patient-level
table containing `merge_id`, reference measurements prefixed with
`gt_` and complete three-seed means prefixed with `gen_`, together
with the corresponding atlas measurement table.

The released multi-seed analysis script includes consistency checks
specific to the original 74-patient evaluation cohort.

## Example commands

Run the following commands from the repository root and adjust the
input and output paths according to the local data organization.

### 1. Extract muscle measurements

```bash
python code/analysis/extract_gt_morphometry.py \
  --dataset-json data/reference_masks.json \
  --output-csv outputs/metrics/ct.csv

python code/analysis/extract_generated_morphometry.py \
  --mask-dir outputs/fixed_atlas_masks \
  --output-csv outputs/metrics/seed_2026.csv
```

Repeat the generated-mask extraction for each inference run using
the corresponding mask directory and output filename.

### 2. Single-run analysis

```bash
python code/analysis/proxy_group_analysis.py \
  --generated-metrics-csv outputs/metrics/seed_2026.csv \
  --gt-metrics-csv outputs/metrics/ct.csv \
  --atlas-mask assets/fixed_orbital_atlas.nii.gz \
  --condition matched_2026 \
  --output-prefix outputs/single/matched_2026 \
  --bootstrap 10000 --permutations 10000 --seed 2026
```

Use the corresponding measurement files and separate output prefixes
for different experimental configurations.

### 3. Multi-seed analysis

Prepare the merged measurement table by matching patient identifiers
across the reference and three generated measurement files. Calculate
the patient-level mean for each measurement only when all three seeds
are valid, retaining missing values otherwise.

```bash
python code/analysis/multiseed_formal_reanalysis.py \
  --seed-2026-csv outputs/metrics/seed_2026.csv \
  --seed-42-csv outputs/metrics/seed_42.csv \
  --seed-1024-csv outputs/metrics/seed_1024.csv \
  --seedmean-merged-csv outputs/metrics/seedmean_merged.csv \
  --atlas-csv outputs/single/matched_2026_atlas_metrics.csv \
  --output-dir outputs/multiseed \
  --bootstrap 10000 \
  --group-permutations 10000 \
  --pairing-permutations 10000 \
  --seed 2026
```

The atlas measurement table must correspond to the atlas and
measurement method used for the generated measurements.

## Data availability

Patient-level images, masks, photographs, facial descriptors and
clinical records are excluded from the public repository because
of privacy, ethical and institutional data-governance requirements.
