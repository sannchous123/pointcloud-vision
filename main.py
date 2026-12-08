from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import label

from src.model import build_model, object_features
from src.scenes import make_scene


if __name__ == "__main__":
    model = build_model()
    weights_path = Path(__file__).parent / "src" / "terrain_model.pt"
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()

    rng = np.random.default_rng(42)
    depth = np.hstack([make_scene("tree", rng), make_scene("pit", rng)])
    height = np.median(depth, axis=0) - depth

    plt.imshow(height, cmap="RdBu_r", vmin=-0.65, vmax=0.65)
    plt.colorbar(label="Высота относительно грунта, м")

    class_names = ["Яма", "Условная крона"]

    with torch.no_grad():
        for mask in (height > 0.10, height < -0.10):
            labels, count = label(mask)

            for object_id in range(1, count + 1):
                rows, cols = np.where(labels == object_id)
                if rows.size < 10:
                    continue

                features = object_features(height[rows, cols])
                inputs = torch.tensor([features], dtype=torch.float32)
                class_id = model(inputs).argmax(dim=1).item()

                name = class_names[class_id]
                relief = features[2]
                print(f"{name}: перепад {relief:.3f} м")
                plt.text(cols.mean(), rows.mean(), f"{name}\n{relief:.2f} м",
                         ha="center", va="center")

    plt.show()