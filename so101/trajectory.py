def quintic(q0, qf, T, t): # T = durée totale du mouvement, en secondes et t = le temps écoulé depuis le début du mouvement
    tau = t / T
    s = 10*tau**3 - 15*tau**4 + 6*tau**5
    return q0 + (qf-q0)*s 