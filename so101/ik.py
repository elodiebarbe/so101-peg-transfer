import numpy as np
from so101.fk import fk

def jacobian(q, model, eps=1e-6): # matrice 3x5
    J = np.zeros((3, 5))
    p0 = fk(q, model) # position actuelle de la pince
    for i in range(5):
        q_moved = q.copy()
        q_moved[i] += eps # on tourne seulement l'angle i d'un tout petit peu
        J[:, i] = (fk(q_moved, model) - p0) / eps # déplacement de la pince divisé par eps
    return J

def ik(target, q_init, model):
    lam = 0.01
    I = np.eye(3)
    q = q_init.copy()
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    for i in range (200):
        error = target - fk(q, model)
        if np.linalg.norm(error) < 1e-4:
            break
        J = jacobian(q, model)
        Jt = J.T
        A = J @ Jt + lam**2 * I
        x = np.linalg.solve(A, error)
        dq = Jt @ x
        q = q + dq
        q = np.clip(q, low, high)
    return q, i

def ik_down(target, q_init, model):
    lam = 0.01
    I = np.eye(4)
    q = q_init.copy()
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    for i in range (200):
        error = target - fk(q, model)
        tilt_error = np.pi/2 - (q[1]+q[2]+q[3])  # ce qu'il manque pour arriver à pi/2
        error = np.append(error, tilt_error)  # 3 nombres + 1 = 4 nombres
        if np.linalg.norm(error) < 1e-4:
            break
        J = jacobian(q, model)
        J = np.vstack([J, [0, 1, 1, 1, 0]])
        Jt = J.T
        A = J @ Jt + lam**2 * I
        x = np.linalg.solve(A, error)
        dq = Jt @ x
        q = q + dq
        q = np.clip(q, low, high)
    return q, i

def ik_restarts(target, model, rng, q_start, n_tries=100):
    q_init = q_start.copy()
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    for i in range (n_tries):
        q, n_iter = ik(target, q_init, model)
        error = target - fk(q, model)
        if np.linalg.norm(error) < 1e-4:
            return q, n_iter
        else:
            q_init = rng.uniform(low, high)
    return q, n_iter

def ik_down_restarts(target, model, rng, q_start, n_tries=100):
    q_init = q_start.copy()
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    for i in range (n_tries):
        q, n_iter = ik_down(target, q_init, model)
        error = target - fk(q, model)
        tilt_error = np.pi/2 - (q[1] + q[2] + q[3])
        error = np.append(error, tilt_error)
        if np.linalg.norm(error) < 1e-4:
            return q, n_iter
        else:
            q_init = rng.uniform(low, high)
    return q, n_iter

if __name__ == "__main__": # test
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
    # test d'un pas d'ik
    target = np.array([0.25, 0.1, 0.15])
    q0 = np.zeros(5)
    q1, n_iter = ik(target, q0, model)
    print("avant :", np.linalg.norm(target - fk(q0, model)))
    print("après :", np.linalg.norm(target - fk(q1, model)))
    print("itérations :", n_iter)