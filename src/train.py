import numpy as np
import torch
from torch import nn
from pathlib import Path

from scenes import make_scene


def extract_features(depth):
    ground_depth = np.median(depth, axis=0)
    height = ground_depth - depth
    object_heights = height[np.abs(height) > 0.10]

    if object_heights.size == 0:
        raise ValueError("На сцене не найден объект выше порога 10 см")

    return [
        object_heights.mean(),
        np.abs(object_heights).mean(),
        np.abs(object_heights).max(),
    ]

def make_dataset(per_class, seed):
    rng = np.random.default_rng(seed)
    features = []
    labels = []

    for kind, class_id in [("pit", 0), ("tree", 1)]:
        for _ in range(per_class):
            depth = make_scene(kind, rng)
            features.append(extract_features(depth))
            labels.append(class_id)

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


if __name__ == "__main__":
    X, y = make_dataset(per_class=200, seed=10)

    print("Размер таблицы признаков:", X.shape)
    print("Размер массива ответов:", y.shape)
    print("Первая яма:", X[0], "класс:", y[0])
    print("Первое дерево:", X[200], "класс:", y[200])
    torch.manual_seed(42)
    inputs = torch.from_numpy(X)
    targets = torch.from_numpy(y)

    model = nn.Sequential(
        nn.Linear(3, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(100):
        optimizer.zero_grad()
        scores = model(inputs)
        loss = loss_fn(scores, targets)
        loss.backward()
        optimizer.step()

        if epoch in (0, 49, 99):
            print(f"Эпоха {epoch + 1}: ошибка {loss.item():.4f}")


    X_test, y_test = make_dataset(per_class=50, seed=20)

    model.eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(X_test))
        predictions = scores.argmax(dim=1).numpy()

    correct = np.count_nonzero(predictions == y_test)
    print(f"Нейросеть: {correct} из {len(y_test)}")

    baseline = (X_test[:, 0] > 0).astype(int)
    baseline_correct = np.count_nonzero(baseline == y_test)
    print(f"Правило по знаку: {baseline_correct} из {len(y_test)}")

    model_path = Path(__file__).with_name("terrain_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Веса модели сохранены: {model_path}")