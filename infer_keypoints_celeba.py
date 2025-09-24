import random
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from keypoints.models import keynet
from keypoints.config import config as load_config

DATA_DIR = Path("data/celeba-low/img_align_celeba")
OUT_DIR = Path("outputs")
CONFIG_PATH = "configs/keypoints_celeba.yaml"
RUN_ID = 8
WEIGHTS_SUBDIR = "best"  # or "checkpoint"
IMG_SIZE = (128, 128)
RANDOM_PAIRS = 4  # number of extra random A->B pairs


def build_transform():
    return transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor()
    ])


def load_img(path, device, tfm):
    img = Image.open(path).convert('RGB')
    return tfm(img).unsqueeze(0).to(device)


def forward_one(model, device, tfm, a_path, b_path, out_prefix):
    x_a = load_img(a_path, device, tfm)
    x_b = load_img(b_path, device, tfm)
    model.eval()
    with torch.no_grad():
        x_out, z, k, m, p, heatmap = model(x_a, x_b)

    save_image(x_a.clamp(0, 1), OUT_DIR / f"{out_prefix}_A_input.png")
    save_image(x_b.clamp(0, 1), OUT_DIR / f"{out_prefix}_B_pose.png")
    save_image(x_out.clamp(0, 1), OUT_DIR / f"{out_prefix}_A_in_B_pose.png")


def main():
    # Build args exactly as training (YAML), fix run_id
    args = load_config(['--config', CONFIG_PATH, '--run_id', str(RUN_ID)])
    device = args.device

    # Model and weights
    model = keynet.make(args).to(device)
    run_dir = Path(f"data/models/keypoints/{args.model_type}/run_{args.run_id}")
    model.load(str(run_dir / WEIGHTS_SUBDIR))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tfm = build_transform()

    # Fixed pairs: 000001 and 000005
    img1 = DATA_DIR / "000001.jpg"
    img5 = DATA_DIR / "000005.jpg"
    forward_one(model, device, tfm, img1, img5, "pair_000001_to_000005")
    forward_one(model, device, tfm, img5, img1, "pair_000005_to_000001")

    # Additional random pairs
    all_images = sorted([p for p in DATA_DIR.glob("*.jpg")])
    if len(all_images) < 2:
        raise RuntimeError(f"Not enough images in {DATA_DIR}")

    # Avoid using the two fixed images again as A,B simultaneously to keep variety
    pool = [p for p in all_images if p.name not in {"000001.jpg", "000005.jpg"}]
    for i in range(RANDOM_PAIRS):
        a = random.choice(all_images)
        b = random.choice(pool) if pool else random.choice(all_images)
        forward_one(model, device, tfm, a, b, f"rand_{i+1}")

    print(f"Saved results to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()