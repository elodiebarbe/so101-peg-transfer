import numpy as np
from so101.fk import fk

def jacobian(q, model, eps=1e-6): #matrice 3x5
    J = np.zeros((3, 5))
    p0 = fk(q, model) # position actuelle de la pince
    for i in range(5):
        q_moved = q.copy()
        q_moved[i] += eps # on tourne seulement l'angle i d'un tout petit peu
        J[:, i] = (fk(q_moved, model) - p0) / eps # déplacement de la pince divisé par eps
    return J

if __name__ == "__main__":
    import mujoco
    from pathlib import Path
    SCENE = Path(__file__).resolve().parent.parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    q = np.array([0.3, -0.5, 0.8, 0.2, 1.0])
    data.qpos[:5] = q
    mujoco.mj_forward(model, data)
    jac_mj = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac_mj, None, model.site("gripperframe").id)
    print(np.abs(jacobian(q, model) - jac_mj[:, :5]).max())