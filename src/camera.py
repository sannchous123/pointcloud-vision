import numpy as np
def unproject(u,v,z,fx,fy,cx,cy):
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x,y,z], axis=1)


