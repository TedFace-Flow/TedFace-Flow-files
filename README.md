# TedFace-Flow

TedFace-Flow is a face-conditioned three-dimensional orbital morphology proxy
generation framework for thyroid eye disease (TED). It combines a frozen DINOv2
facial encoder, a MAISI-v2 rectified-flow backbone, anatomical ControlNet
conditioning, a Face Residual Adapter, label-priority-preserving mask perturbation,
progressive mask dropout, RSCL-face, and decoupled classifier-free guidance.

The output is an atlas-normalized research proxy. It does not reconstruct an
individual patient's CT. It is intended for research use only.

## Repository layout

```text
assets/                       Fixed orbital atlas and metadata
code/                         Cross-modal training and inference
code/preprocessing/           DINOv2 extraction and orbital segmentation
code/analysis/                Morphometry and statistical analysis
configs/                      Network, phase-specific, and environment files
examples/                     Example manifests with synthetic IDs
models/                       Model-weight placement instructions
```

## Installation

The study used Linux, Python 3.10 and NVIDIA A100-SXM4-40GB GPUs. Fixed-atlas
inference uses CUDA and NCCL. Install a CUDA-compatible PyTorch build, then
run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) lists minimum versions for most packages.
The segmentation script requires TotalSegmentator 2.15.0. The feature extractor
loads `dinov2_vitl14` from `facebookresearch/dinov2` through PyTorch Hub.

## Model weights

The released TedFace-Flow complete-model checkpoint is available in the
[TedFace-Flow v1.0.0 release](https://github.com/TedFace-Flow/TedFace-Flow-files/releases/tag/v1.0.0).

- [Download `tedface_flow_final.pt`](https://github.com/TedFace-Flow/TedFace-Flow-files/releases/download/v1.0.0/tedface_flow_final.pt)
- SHA-256: `153768cb0cb837e8ddccf17e54a6cbe5b1f02c3cb4dff50c0a2c4ee21c10fce7`

Obtain the MAISI-v2 autoencoder and rectified-flow backbone separately under
their original distribution terms. Use the paths below or update
[the inference configuration](configs/environment_inference.example.json).

| Component | Default path |
| --- | --- |
| TedFace-Flow ControlNet and Face Residual Adapter | `models/tedface_flow_final.pt` |
| MAISI-v2 autoencoder | `models/maisi/autoencoder_v1.pt` |
| MAISI-v2 rectified-flow backbone | `models/maisi/diff_unet_3d_rflow-ct.pt` |

## Facial descriptors

Use a frontal photograph in primary gaze with both eyes visible. Before running
the extractor, align the irises by translation and uniform scaling using iris
diameter as a scale reference. Crop the image to include the eyes, eyebrows and
nasal bridge. Ocular occlusion bands were applied only to photographs shown in
the manuscript figures to protect participant privacy.

The extractor converts each aligned crop to RGB, resizes it to 224 × 448 pixels
(height × width) by bicubic interpolation and scales the values to [0, 1].
It normalizes the RGB channels using means (0.485, 0.456, 0.406) and standard
deviations (0.229, 0.224, 0.225).

```bash
python code/preprocessing/extract_dinov2_features.py \
  --input-dir data/preprocessed_faces \
  --output-dir data/dinov2_features \
  --device cuda
```

The extractor concatenates the normalized class token with the mean and maximum
of the normalized patch tokens (1,024 features each). It saves the resulting
3,072-dimensional tensor for `P0001.png` as
`data/dinov2_features/P0001.pt`.

## Training schedule

For inference with the released checkpoint, skip to
[Fixed-atlas inference](#fixed-atlas-inference).

Orbital-domain adaptation used paired CT images and segmentation masks.
CT preprocessing included slice ordering by physical position, resampling to
0.5 × 0.5 × 1.0 mm, cropping or padding to 512 × 512 × 128 voxels, clipping
intensities to [−300, 300] HU and scaling them to [0, 1].

Cross-modal training introduced matched facial descriptors. The four phases
below covered 120 epochs. The released `tedface_flow_final.pt` checkpoint
includes a further 60 epochs of refinement with label-priority-preserving
mask perturbation.

| Cross-modal phase | Epochs | Initial LR | Mask perturbation | Mask dropout | RSCL-face weight |
|---|---:|---:|---:|---:|---:|
| 1 | 30 | 1e-5 | 0.50 | 0.15 | 0.010 |
| 2 | 30 | 5e-6 | 0.50 | 0.20 | 0.001 |
| 3 | 30 | 2e-6 | 0.50 | 0.30 | 0.001 |
| 4 | 30 | 1e-6 | 0.50 | 0.50 | 0.001 |

The phase-specific RSCL-face loss weights are set in [the training script](code/train_tedface_flow.py).

<details>
<summary>Configuration and commands for the initial 120 cross-modal epochs</summary>

Prepare the inputs shown in [the training manifest](examples/training_manifest.example.json).
For each phase (X = 1–4), set the data paths and `existing_ckpt_filepath` in
`configs/environment_train_phaseX.example.json`. Phase 1 expects the orbital-domain
checkpoint `models/tedface_flow_orbital_domain.pt`. Phases 2–4 each load the
preceding phase's `*_current.pt` checkpoint.

The `-c` option selects the phase hyperparameters and `-t` selects the network
and scheduler definitions.

```bash
torchrun --nproc_per_node=8 code/train_tedface_flow.py \
  -e configs/environment_train_phase1.example.json \
  -c configs/config_crossmodal_phase1.json \
  -t configs/config_network_rflow.json -g 8 --crossmodal-phase 1

torchrun --nproc_per_node=8 code/train_tedface_flow.py \
  -e configs/environment_train_phase2.example.json \
  -c configs/config_crossmodal_phase2.json \
  -t configs/config_network_rflow.json -g 8 --crossmodal-phase 2

torchrun --nproc_per_node=8 code/train_tedface_flow.py \
  -e configs/environment_train_phase3.example.json \
  -c configs/config_crossmodal_phase3.json \
  -t configs/config_network_rflow.json -g 8 --crossmodal-phase 3

torchrun --nproc_per_node=8 code/train_tedface_flow.py \
  -e configs/environment_train_phase4.example.json \
  -c configs/config_crossmodal_phase4.json \
  -t configs/config_network_rflow.json -g 8 --crossmodal-phase 4
```

</details>

## Fixed-atlas inference

Follow [the inference manifest](examples/inference_manifest.example.json) and
set `json_data_list` in [the inference configuration](configs/environment_inference.example.json)
to your local JSON file. Use one entry per subject in `data`, with `fold` set
to `-1`, `modality` set to `"CT"` and `spacing` in mm (`[0.5, 0.5, 1.0]` in the
study). Use unique alphanumeric IDs such as `P0001`. The generated-mask reader
truncates IDs at the first underscore or period.

The shared loader opens both `image` and `label` NIfTI files. Relative paths for
these fields resolve under `data_base_dir`. Set `dino_feature_path` to the
corresponding `.pt` file using an absolute path or a path relative to the working
directory. The generator uses the fixed atlas supplied via `--mask` for anatomical
conditioning and the photograph descriptor for the individual facial condition.

```bash
torchrun --nproc_per_node=1 code/infer_fixed_atlas.py \
  --env configs/environment_inference.example.json \
  --config configs/config_crossmodal_phase4.json \
  --net configs/config_network_rflow.json \
  --mask assets/fixed_orbital_atlas.nii.gz \
  --out outputs/fixed_atlas \
  --seed 2026 \
  --cfg-scale 3
```

The repeated-generation analysis used 60 sampling steps and decoupled
classifier-free guidance at scale 3. Run the example with seeds 2026, 42 and
1024, changing `--seed` and `--out` for each run. Keep the manifest order,
checkpoint, atlas and other settings fixed.

## Orbital segmentation

Run the `oculomotor_muscles` task separately for each configuration and seed.
Set `--input-dir` to the corresponding inference output directory. Give each
run its own mask directory and summary CSV.

```bash
python code/preprocessing/segment_oculomotor_muscles.py \
  --input-dir outputs/fixed_atlas \
  --output-dir outputs/fixed_atlas_masks \
  --summary-csv outputs/fixed_atlas_segmentation_summary.csv \
  --workers 1 \
  --device gpu
```

Inspect the summary for failed cases. The script returns a nonzero exit code
if any case fails. Check available GPU memory before increasing `--workers`.

## Experiment settings and scripts

| Experiment | Settings | Scripts |
| --- | --- | --- |
| Table 2. Complete model | Matched faces, seeds 2026, 42 and 1024 | [Inference](code/infer_fixed_atlas.py) and [patient-level analysis](code/analysis/multiseed_formal_reanalysis.py) |
| Table 3. Component ablations | Within-experiment reference and three ablated models | [Group analysis for each run](code/analysis/proxy_group_analysis.py) |
| Table 4. Conditioning controls | Matched face, null face and standard guidance, seed 2026 | [Conditioning control inference](code/infer_conditioning_controls.py) |

Table 3 requires the corresponding checkpoints for the complete reference
and the models trained without mask dropout, mask perturbation or RSCL-face.
The analysis script reads existing measurements.

For Table 4, use separate `--out` and `--selection-log` paths for each run.

- Matched face — `--face-mode matched --guidance-mode decoupled`
- Null face — `--face-mode null --guidance-mode decoupled`
- Standard CFG — `--face-mode matched --guidance-mode standard`

The [analysis guide](code/analysis/README.md) outlines the measurement and
statistical procedures. The three-seed script checks for 74 unique patients
and requires a merged patient-level table and an atlas table. Use patient
and atlas measurements from the same analysis when checking archived results.

## Data availability

Patient-level CT images, photographs, masks, derived facial features, and clinical
records are not included because of patient privacy, ethical restrictions, and
institutional data-governance requirements. Example manifests contain synthetic
identifiers and paths only. The released fixed atlas is a labelled, intensity-free,
de-identified derivative; its construction is documented in
`assets/fixed_orbital_atlas.json`.

## License and citation

Code is released under the Apache License 2.0. Third-party checkpoints and software
remain subject to their original licenses. Citation information will be updated after
publication.
