import numpy as np
def unproject(u,v,z,fx,fy,cx,cy):
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x,y,z], axis=1)

def project(points,fx,fy,cx,cy):
    u = fx * points[:,0] / points[:,2] + cx
    v = fy * points[:,1] / points[:,2] + cy
    return (np.stack([u,v], axis=1))

def depth_to_points(depth, fx, fy, cx, cy):
    (h,w) = depth.shape;
    (u,v) = np.meshgrid(np.arange(w), np.arange(h))
    u_flat = u.reshape(-1)
    v_flat = v.reshape(-1)
    depth_flat = depth.reshape(-1)
    return unproject(u_flat, v_flat, depth_flat,fx, fy, cx, cy)