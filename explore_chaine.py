from pathlib import Path # module de gestion de chemins de fichiers
import mujoco

SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"

def main(use_viewer=True) : # par défaut, on ouvre le viewer
    
    # chargement du modèle
    model = mujoco.MjModel.from_xml_path(str(SCENE)) # importe la structure fixe (orme et masses des segments, articulations et leurs limites, moteurs, le sol, le pas de temps...)
    data = mujoco.MjData(model) # initialise angles (qpos), vitesses (qvel), consignes (ctrl), temps et tout ce qui en découle (positions dans l'espace, contacts, forces)
    mujoco.mj_forward(model, data) # prend l'état actuel (angles, vitesses) et calcule tout ce qui s'en déduit à cet instant : position de chaque segment, contacts, forces, accélérations
    for i in range(model.nbody): # parcourt tous les bodies
        print ("name:", model.body(i).name)
        print ("position:", model.body(i).pos)
        print("quaternion:", model.body(i).quat)

if __name__ == "__main__": main()