import numpy as np
import mujoco

def rot_z(angle): # matrice 3x3 de rotation de angle radians autour de z
    return np.array([[np.cos(angle), -np.sin(angle), 0],[np.sin(angle), np.cos(angle), 0],[0, 0, 1]])

def homogeneous(R,p) : # passage d'un repère à l'autre : rotation R puis décalage p, en une matrice 4x4
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T

def quat_to_rot(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]])

def fk(q, model): # position du bout de pince dans le repère monde, pour 5 angles q
    names = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]
    T = np.eye(4)
    for i, name in enumerate(names):
        b = model.body(name).id
        T_fixe = homogeneous(quat_to_rot(model.body_quat[b]), model.body_pos[b])
        T_joint = homogeneous(rot_z(q[i]), np.zeros(3))
        T = T @ T_fixe @ T_joint
    s = model.site("gripperframe").id
    p_site = np.append(model.site_pos[s], 1)
    return (T @ p_site)[:3]

if __name__ == "__main__":
    from pathlib import Path
    SCENE = Path(__file__).resolve().parent.parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    print(fk(np.zeros(5), model))