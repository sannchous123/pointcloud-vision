import  numpy as np
import matplotlib.pyplot as plt
from camera import project, unproject, depth_to_points
from scipy.ndimage import label

eps = 1e-12
points = np.random.normal(size =(1000,3))

lengths = np.linalg.norm(points, axis = 1, keepdims=True )

points = points / np.maximum(eps, lengths)
points += np.array([0,0,3])
pix = project(points, 500, 500, 320, 240)
back = unproject(pix[:,0], pix[:,1], points[:,2], 500, 500 , 320, 240)
p = np.array([[0.5, -0.2, 2.0]])


depth = np.full((480, 640), 2.0)
depth += np.linspace(0.0, 0.6, 640)

depth[100:180, 120:200] -= 0.5

row, col = np.indices(depth.shape)
distance_squared = (row - 315) ** 2 + (col - 460) ** 2
radius = 40
pit_depth = 0.3 * np.maximum(0, 1 - distance_squared / radius**2)
depth += pit_depth

depth[200:230, 300:340] -= 0.3


points = depth_to_points(depth, 500, 500, 320, 240)
xyz = points.reshape(480, 640, 3)

print(xyz.shape)

ground_depth = np.median(depth, axis=0)
min_height = 0.10

above = depth < ground_depth - min_height
below = depth > ground_depth + min_height

above_labels, above_count = label(above)
below_labels, below_count = label(below)

print("Выступов:", above_count)
print("Впадин:", below_count)

height = ground_depth - depth
plt.imshow(height, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
plt.colorbar(label="Высота относительно земли, м")

groups = [
    ("Выступ", above_labels, above_count),
    ("Впадина", below_labels, below_count),
]

feature_rows = []

for name, labels, count in groups:
    for object_id in range(1, count + 1):
        rows, cols = np.where(labels == object_id)
        object_points = xyz[rows, cols]

        x = object_points[:, 0]
        z = object_points[:, 2]
        width = x.max() - x.min()

        local_height = ground_depth[cols] - z
        magnitude = np.abs(local_height)
        relief = magnitude.max()
        mean_relief = magnitude.mean()

        feature_rows.append([width, relief, local_height.mean()])

        print(f"{name} {object_id}: средний перепад {mean_relief:.3f} м")

        print(f"{name} {object_id}: ширина {width:.3f} м, перепад {relief:.3f} м")
        plt.text(cols.mean(), rows.mean(), f"{name} {object_id}\n{relief:.2f} м",
                 ha="center", va="center")

X = np.asarray(feature_rows, dtype=float).reshape(-1, 3)
print("Ширина, максимальный перепад, средняя высота (м):")
print(X.round(3))

plt.show()