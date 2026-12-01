# DefectLens: Industrial Defect Detection

DefectLens is a Streamlit application for visual inspection of industrial
products. Select a product category, upload an image, and the app uses a
category-specific variational autoencoder (VAE) to reconstruct the image,
calculate a reconstruction-error score, and display a heatmap to help review
potential anomalies.

The app is an inspection aid, not a substitute for a qualified quality-control
process. Review results before making operational decisions.

## Features

- Supports 15 product categories: Bottle, Cable, Capsule, Carpet, Grid,
  Hazelnut, Leather, Metal nut, Pill, Screw, Tile, Toothbrush, Transistor,
  Wood, and Zipper.
- Downloads the selected model checkpoint from Hugging Face on first use and
  reuses the Hugging Face cache on subsequent runs.
- Resizes uploaded images to 256 × 256 pixels for inference.
- Shows the uploaded image, its VAE reconstruction, and an anomaly heatmap
  overlay.
- Compares the image score with a category-specific threshold calculated from
  normal training images.
- Uses CUDA when available and otherwise runs on CPU.

## Model repository

The application loads checkpoints from the public Hugging Face model repository:

[`madhubalakumar0725/industrial-defect-vae-models`](https://huggingface.co/madhubalakumar0725/industrial-defect-vae-models)

The repository is expected to contain these files:

```text
best_bottle_vae.pth
best_cable_vae.pth
best_capsule_vae.pth
best_carpet_vae.pth
best_grid_vae.pth
best_hazelnut_vae.pth
best_leather_vae.pth
best_metalnut_vae.pth
best_pill_vae.pth
best_screw_vae.pth
best_tile_vae.pth
best_toothbrush_vae.pth
best_transistor_vae.pth
best_wood_vae.pth
best_zipper_vae.pth
```

The model files are not stored in this GitHub repository. The app downloads a
checkpoint when it is first needed, so the machine running the app must have
internet access. The repository is public; no Hugging Face token is required
for inference.

## Requirements

- Python 3.11 (also specified in [`runtime.txt`](runtime.txt))
- Internet access for the initial model downloads
- The Python dependencies in [`requirements.txt`](requirements.txt)
- Optional: a CUDA-capable GPU and compatible PyTorch installation. CPU
  inference is supported.

## Install and run

From the project directory, create and activate a virtual environment, install
the dependencies, and start Streamlit:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. On the first analysis
for a product, the corresponding checkpoint is downloaded and cached locally.
The first download can take time because the checkpoint files are large.

## Using the application

1. Select the product category.
2. Upload a PNG, JPG, or JPEG image containing one product.
3. Select **Analyze image**.
4. Review the anomaly score, the threshold comparison, the reconstruction, and
   the heatmap overlay.

The score is the mean of the largest 1% of per-pixel RGB reconstruction errors.
The heatmap visualizes reconstruction error; higher-error regions are intended
to help direct a human review.

## Calibration thresholds

The app compares an uploaded image's score with a threshold for its product
category. Calibration thresholds are calculated as the 99th percentile of
scores for normal (`good`) training images. The app samples up to 64 evenly
spaced images per category; if fewer are available, it uses all of them.

### Generate a deployable threshold file

The full image dataset is intentionally excluded from Git. Generate the small
`calibration_thresholds.json` file on a machine that has:

- The normal training images in the expected directory layout below.
- The project dependencies installed.
- Internet access to download the model checkpoints from Hugging Face.

Run this command from the project directory:

```powershell
py -3.11 app.py --calibrate
```

The command processes each category, downloads its model if necessary, and
writes `calibration_thresholds.json` in the project root. Add this generated
JSON file to the deployment source control; do not add the image dataset.
Regenerate the file if the model checkpoints or calibration data change.

The expected local calibration data layout is:

```text
dataset/
├── bottle/
│   └── train/
│       └── good/
│           └── *.png
├── cable/
│   └── train/
│       └── good/
│           └── *.png
└── ...one category directory for each supported product
```

The category directory names must match the app's internal names (for example,
`metal_nut`, not `Metal nut`). Only the normal `train/good` images are used for
threshold calculation.

If `calibration_thresholds.json` is present, the deployed app uses its values.
If it is absent but the local dataset is available, the app calculates the
selected category's threshold at runtime. If neither source is available, the
app reports that a threshold is unavailable instead of labeling the image as
normal or defective.

## Deployment

For a Streamlit deployment:

1. Push the application source, `requirements.txt`, `runtime.txt`, and the
   generated `calibration_thresholds.json` to the deployment repository.
2. Configure the app entry point as `app.py`.
3. Do not push the `dataset/` directory or model checkpoint files. Both are
   excluded from Git; checkpoints are downloaded from Hugging Face.
4. Ensure the deployment has outbound internet access so it can download
   checkpoints on first use.

The calibration JSON is small and contains numeric thresholds only; it avoids
shipping hundreds of normal reference images with the application.

## Repository layout

```text
.
├── app.py                         # Streamlit application and VAE definition
├── requirements.txt               # Python dependencies
├── runtime.txt                    # Python runtime version
├── huggingfacemodels.py           # Helper for uploading model checkpoints
├── notebook/
│   └── Industrial_defect_VAE.ipynb # Model exploration and experiments
├── src/
│   ├── inspect_dataset.py         # Dataset inspection utility
│   └── visualize_dataset.py       # Dataset visualization utility
├── models/                         # Local checkpoints; ignored by Git
├── dataset/                        # Local dataset; ignored by Git
└── calibration_thresholds.json     # Generated calibration values for deployment
```

`calibration_thresholds.json` is created by the calibration command and may not
exist in a fresh checkout until calibration has been run.

## Updating the Hugging Face checkpoints

[`huggingfacemodels.py`](huggingfacemodels.py) uploads `.pth` files from the
local `models/` directory to the model repository. It uses the repository ID
configured in the script and a local Windows directory path. Before running it
on another machine, update `folder_path` to the local checkpoints directory
and authenticate with a Hugging Face account that has write access.

```powershell
py -3.11 huggingfacemodels.py
```

Do not run the upload helper just to start the application; inference downloads
the published checkpoints automatically.

## Troubleshooting

- **A model cannot be downloaded:** Check the internet connection, repository
  visibility, and that the checkpoint filename exists in the Hugging Face
  repository.
- **The app says no threshold is available:** Run the calibration command with
  the local `dataset/<category>/train/good/` directories present, then deploy
  the generated `calibration_thresholds.json`.
- **Calibration fails for a category:** Confirm its normal training directory
  exists and contains readable images. The command needs all supported
  categories.
- **Inference is slow:** The first run downloads a large checkpoint. CPU
  inference is supported but may be slower than CUDA.
- **Results vary between images or environments:** Image lighting, framing,
  background, and product presentation can affect reconstruction error. Use
  consistent images and treat the score and heatmap as review aids.

## Notes

- The model architecture and inference pipeline are implemented in `app.py`.
- Model weights are loaded with `weights_only=True`.
- Dataset files, local model checkpoints, virtual environments, and Python
  cache files are excluded by `.gitignore`.
