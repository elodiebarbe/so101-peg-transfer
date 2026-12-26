from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
from so101.fk import fk
import numpy as np
from so101.ik import ik_restarts

SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
RESULTS = Path(__file__).resolve().parent / "results" # nouveau : dossier des résultats

def main() : # par défaut, on ouvre le viewer
    
    # chargement du modèle
    model = mujoco.MjModel.from_xml_path(str(SCENE)) # importe la structure fixe (orme et masses des segments, articulations et leurs limites, moteurs, le sol, le pas de temps...)
    data = mujoco.MjData(model) # initialise angles (qpos), vitesses (qvel), consignes (ctrl), temps et tout ce qui en découle (positions dans l'espace, contacts, forces)
    mujoco.mj_forward(model, data) # prend l'état actuel (angles, vitesses) et calcule tout ce qui s'en déduit à cet instant : position de chaque segment, contacts, forces, accélérations

    rng = np.random.default_rng(0) # tirage reproductible
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    
    errors = []
    iters = []
    rows = []

    for i in range (20):
        q = rng.uniform(low,high)
        target = fk(q, model)
        q_sol, n_iter = ik_restarts(target, model, rng)
        iters.append(n_iter)
        error = np.linalg.norm(target - fk(q_sol, model))
        errors.append(error)
        rows.append([*target, error * 1000, n_iter])

    print ("mean error: ",np.mean(errors)* 1000, "mm, max error: ", np.max(errors)* 1000, "mm, mean iterations:", np.mean(iters))
    
    RESULTS.mkdir(exist_ok=True)
    np.savetxt(RESULTS / "ik_validation.csv", rows, delimiter=",",
               header="x, y, z, error_mm, n_iter", comments="", fmt=["%.4f", "%.4f", "%.4f", "%.4f", "%d"])
    print("résultats sauvés dans", RESULTS / "ik_validation.csv")

    
if __name__ == "__main__": main()