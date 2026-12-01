import numpy as np
def unproject(u,v,z,fx,fy,cx,cy):
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x,y,z], axis=1)

def project(points,fx,fy,cx,cy):
    u = fx * points[:,0] / points[:,2] + cx
    v = fy * points[:,1] / points[:,2] + cy
    return (np.stack([u,v], axis=1))

