import  numpy as np
from camera import project, unproject
eps = 1e-12
points = np.random.normal(size =(1000,3))

lengths = np.linalg.norm(points, axis = 1, keepdims=True )

points = points / np.maximum(eps, lengths)
points += np.array([0,0,3])
pix = project(points, 500, 500, 320, 240)
back = unproject(pix[:,0], pix[:,1], points[:,2], 500, 500 , 320, 240)
p = np.array([[0.5, -0.2, 2.0]])
print(project(p, 500, 500, 320, 240))