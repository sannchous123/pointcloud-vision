import numpy as np


def make_scene(kind, rng):
    """Создать карту глубины с одним объектом известного класса."""
    size = 96
    row, col = np.indices((size, size))

    ground = rng.uniform(2.0, 3.0)
    slope = rng.uniform(-0.3, 0.3)
    depth = ground + slope * col / (size - 1)

    center_row, center_col = rng.integers(38, 58, size=2)
    radius_row, radius_col = rng.uniform(12, 21, size=2)
    distance = ((row - center_row) / radius_row) ** 2
    distance += ((col - center_col) / radius_col) ** 2

    profile = np.maximum(0, 1 - distance)
    amplitude = rng.uniform(0.25, 0.65)

    if kind == "tree":
        depth -= amplitude * np.sqrt(profile)
    elif kind == "pit":
        depth += amplitude * profile
    else:
        raise ValueError(f"Неизвестный класс: {kind}")

    depth += rng.normal(0, 0.015, size=depth.shape)
    return depth

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2)

    for ax, kind in zip(axes, ["tree", "pit"]):
        depth = make_scene(kind, rng)
        height = np.median(depth, axis=0) - depth
        ax.imshow(height, cmap="RdBu_r", vmin=-0.65, vmax=0.65)
        ax.set_title(kind)

    plt.show()