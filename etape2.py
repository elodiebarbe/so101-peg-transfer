from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
from so101.fk import fk
import numpy as np

SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
RESULTS = Path(__file__).resolve().parent / "results" # nouveau : dossier des résultats

def main(use_viewer=True) : # par défaut, on ouvre le viewer
    
    # chargement du modèle
    model = mujoco.MjModel.from_xml_path(str(SCENE)) # importe la structure fixe (orme et masses des segments, articulations et leurs limites, moteurs, le sol, le pas de temps...)
    data = mujoco.MjData(model) # initialise angles (qpos), vitesses (qvel), consignes (ctrl), temps et tout ce qui en découle (positions dans l'espace, contacts, forces)
    mujoco.mj_forward(model, data) # prend l'état actuel (angles, vitesses) et calcule tout ce qui s'en déduit à cet instant : position de chaque segment, contacts, forces, accélérations

    rng = np.random.default_rng(0) # tirage reproductible
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    s = model.site("gripperframe").id
    
    errors = []
    rows = []

    for i in range (100):
        q = rng.uniform(low,high)
        data.qpos[:5] = q
        mujoco.mj_kinematics(model, data)
        pos_mujoco = data.site_xpos[s]
        pos_calc = fk(q, model)
        error = np.linalg.norm(pos_mujoco - pos_calc) * 1000
        errors.append(error)
        rows.append(list(q) + list(pos_calc) + [error])
    
    print ("mean: ",np.mean(errors), "mm, max: ", np.max(errors), "mm")

    RESULTS.mkdir(exist_ok=True)
    np.savetxt(RESULTS / "fk_validation.csv", rows, delimiter=",",
               header="q1,q2,q3,q4,q5,x,y,z,error_mm", comments="")
    print("résultats sauvés dans", RESULTS / "fk_validation.csv")

if __name__ == "__main__": main()