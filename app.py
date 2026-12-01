from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
DATASET_DIR = ROOT_DIR / "dataset"
IMAGE_SIZE = 256
LATENT_DIM = 128
REFERENCE_SAMPLE_LIMIT = 64

PRODUCTS = {
    "Bottle": ("bottle", "best_bottle_vae.pth"),
    "Cable": ("cable", "best_cable_vae.pth"),
    "Capsule": ("capsule", "best_capsule_vae.pth"),
    "Carpet": ("carpet", "best_carpet_vae.pth"),
    "Grid": ("grid", "best_grid_vae.pth"),
    "Hazelnut": ("hazelnut", "best_hazelnut_vae.pth"),
    "Leather": ("leather", "best_leather_vae.pth"),
    "Metal nut": ("metal_nut", "best_metalnut_vae.pth"),
    "Pill": ("pill", "best_pill_vae.pth"),
    "Screw": ("screw", "best_screw_vae.pth"),
    "Tile": ("tile", "best_tile_vae.pth"),
    "Toothbrush": ("toothbrush", "best_toothbrush_vae.pth"),
    "Transistor": ("transistor", "best_transistor_vae.pth"),
    "Wood": ("wood", "best_wood_vae.pth"),
    "Zipper": ("zipper", "best_zipper_vae.pth"),
}

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ]
)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(inputs)
        outputs = self.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.relu(outputs + residual)


class Encoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block1 = ResidualBlock(32, 32)
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = ResidualBlock(64, 64)
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block3 = ResidualBlock(128, 128)
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block4 = ResidualBlock(256, 256)
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(256 * 16 * 16, latent_dim)
        self.fc_log_var = nn.Linear(256 * 16 * 16, latent_dim)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.block1(self.initial(inputs))
        outputs = self.block2(self.down1(outputs))
        outputs = self.block3(self.down2(outputs))
        outputs = self.block4(self.down3(outputs))
        outputs = self.flatten(outputs)
        return self.fc_mu(outputs), self.fc_log_var(outputs)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 16 * 16)
        self.block1 = ResidualBlock(256, 256)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = ResidualBlock(128, 128)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block3 = ResidualBlock(64, 64)
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block4 = ResidualBlock(32, 32)
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.output_layer = nn.Sequential(
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        outputs = self.fc(latent).view(-1, 256, 16, 16)
        outputs = self.block1(outputs)
        outputs = self.block2(self.up1(outputs))
        outputs = self.block3(self.up2(outputs))
        outputs = self.block4(self.up3(outputs))
        return self.output_layer(self.up4(outputs))


class CNNVAE(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(max_entries=1)
def load_model(checkpoint_path: str, device_name: str) -> CNNVAE:
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")

    model = CNNVAE()
    state_dict = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(torch.device(device_name))
    model.eval()
    return model


def image_score(anomaly_map: torch.Tensor) -> torch.Tensor:
    flattened = anomaly_map.flatten(start_dim=1)
    top_count = max(1, int(0.01 * flattened.shape[1]))
    return flattened.topk(top_count, dim=1).values.mean(dim=1)


@st.cache_data(show_spinner=False)
def get_reference_threshold(
    category: str, checkpoint_name: str, device_name: str
) -> float | None:
    normal_dir = DATASET_DIR / category / "train" / "good"
    image_paths = sorted(normal_dir.glob("*")) if normal_dir.is_dir() else []
    image_paths = [path for path in image_paths if path.is_file()]
    if not image_paths:
        return None

    if len(image_paths) > REFERENCE_SAMPLE_LIMIT:
        indices = np.linspace(
            0, len(image_paths) - 1, REFERENCE_SAMPLE_LIMIT, dtype=int
        )
        image_paths = [image_paths[index] for index in indices]

    checkpoint_path = str(MODEL_DIR / checkpoint_name)
    model = load_model(checkpoint_path, device_name)
    device = torch.device(device_name)
    reference_scores: list[float] = []

    with torch.inference_mode():
        for start in range(0, len(image_paths), 4):
            batch_paths = image_paths[start : start + 4]
            images = torch.stack(
                [
                    IMAGE_TRANSFORM(Image.open(path).convert("RGB"))
                    for path in batch_paths
                ]
            ).to(device)
            mean, _ = model.encoder(images)
            reconstructed = model.decoder(mean)
            anomaly_map = (images - reconstructed).abs().mean(dim=1)
            reference_scores.extend(image_score(anomaly_map).cpu().tolist())

    return float(np.percentile(reference_scores, 99))


def make_heatmap(anomaly_map: np.ndarray) -> Image.Image:
    scale = max(float(np.percentile(anomaly_map, 99.5)), 1e-8)
    normalized = np.clip(anomaly_map / scale, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4 * normalized - 3), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4 * normalized - 2), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4 * normalized - 1), 0.0, 1.0)
    colors = np.stack((red, green, blue), axis=-1)
    return Image.fromarray((colors * 255).astype(np.uint8))


st.set_page_config(
    page_title="DefectLens | Visual Inspection",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f4f7fb; color: #17243a; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1120px; padding-top: 2rem; }
    .hero {
        padding: 2rem 2.2rem; border-radius: 20px; margin-bottom: 1.5rem;
        color: #f5fbff; background: linear-gradient(120deg, #10243b, #155e63);
    }
    .hero h1 { margin: 0 0 .45rem; font-size: 2.4rem; color: #f5fbff; }
    .hero p { margin: 0; color: #c7e4e6; font-size: 1.05rem; }
    .step {
        color: #16847f; font-size: .78rem; font-weight: 750;
        letter-spacing: .12em; text-transform: uppercase; margin-bottom: .35rem;
    }
    .section-title { color: #17243a; font-size: 1.12rem; font-weight: 700; }
    div[data-testid="stFileUploader"] {
        background: #fff; border: 1px solid #dfe7ef; border-radius: 14px;
        padding: .5rem;
    }
    div.stButton > button {
        background: #147d78; border: 0; color: #fff; font-weight: 700;
        border-radius: 10px; padding: .65rem 1.2rem;
    }
    div.stButton > button:hover { background: #106762; color: #fff; }
    .footnote { color: #66758a; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>DefectLens</h1>
        <p>AI-assisted visual inspection for a more confident quality check.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="step">Step 1 · Product</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">What are you inspecting?</div>', unsafe_allow_html=True)
selected_product = st.selectbox(
    "Product type",
    options=list(PRODUCTS),
    label_visibility="collapsed",
)
category, checkpoint_name = PRODUCTS[selected_product]

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="step">Step 2 · Image</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Upload a product image</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Choose a clear image of one product",
    type=["png", "jpg", "jpeg"],
    help="Use a well-lit image with the product centered in the frame.",
)

if uploaded_file is not None:
    input_image = Image.open(uploaded_file).convert("RGB")
    st.image(input_image, caption=f"Selected image · {selected_product}", width=320)

if st.button("Analyze image", type="primary", disabled=uploaded_file is None):
    checkpoint_path = MODEL_DIR / checkpoint_name
    if not checkpoint_path.is_file():
        st.error(
            f"The {selected_product} model is missing. Expected checkpoint: "
            f"`{checkpoint_path}`"
        )
        st.stop()

    device = get_device()
    with st.spinner(f"Analyzing with the {selected_product} model..."):
        model = load_model(str(checkpoint_path), str(device))
        image_tensor = IMAGE_TRANSFORM(input_image).unsqueeze(0).to(device)
        with torch.inference_mode():
            mean, _ = model.encoder(image_tensor)
            reconstruction = model.decoder(mean)
            anomaly_map_tensor = (image_tensor - reconstruction).abs().mean(dim=1)[0]
            score = float(image_score(anomaly_map_tensor.unsqueeze(0))[0].item())

    anomaly_map = anomaly_map_tensor.cpu().numpy()
    reconstructed_image = transforms.ToPILImage()(reconstruction[0].cpu())
    resized_input = input_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    overlay = Image.blend(resized_input, make_heatmap(anomaly_map), alpha=0.45)

    st.markdown("---")
    st.markdown("### Inspection result")
    with st.spinner("Comparing against normal reference images..."):
        threshold = get_reference_threshold(category, checkpoint_name, str(device))
    if threshold is None:
        st.info(
            f"Anomaly score: **{score:.4f}**. No normal training images were found "
            "for this product, so an automatic pass/defect threshold is unavailable. "
            "Use the heatmap as a visual review aid."
        )
    elif score > threshold:
        st.error(
            f"Potential defect detected · anomaly score **{score:.4f}** "
            f"(normal-reference threshold: {threshold:.4f})"
        )
    else:
        st.success(
            f"No significant anomaly detected · anomaly score **{score:.4f}** "
            f"(normal-reference threshold: {threshold:.4f})"
        )

    result_columns = st.columns(3)
    with result_columns[0]:
        st.image(resized_input, caption="Input", use_container_width=True)
    with result_columns[1]:
        st.image(reconstructed_image, caption="Model reconstruction", use_container_width=True)
    with result_columns[2]:
        st.image(overlay, caption="Anomaly heatmap overlay", use_container_width=True)
    st.markdown(
        '<p class="footnote">The heatmap highlights areas with higher reconstruction '
        "error. Results are an aid to inspection and should be confirmed by a person.</p>",
        unsafe_allow_html=True,
    )
