import numpy as np
import matplotlib.pyplot as plt

eps = 1e-12
pts = np.random.normal(size =(1000,3))

lengths = np.linalg.norm(pts, axis = 1, keepdims=True)

sphere = pts / np.maximum(lengths, eps)

print(sphere.shape)
print(np.allclose(np.linalg.norm(sphere, axis=1), 1.0))
fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.scatter(sphere[:, 0], sphere[:, 1], sphere[:, 2], s=5)
ax.set_box_aspect((1, 1, 1))
plt.show()