import time

def extract_features(parsed_nb, comparaison, temps_execution=0.0):
    """
    Construit le vecteur de 12 features pour le modele ML.

    Features issues de l'EXECUTION (dynamiques) :
      F1  - taux de match des outputs         [0.0 .. 1.0]
      F2  - taux d'erreurs des cellules        [0.0 .. 1.0]
      F3  - erreur globale (booleen)           {0, 1}
      F4  - temps d'execution normalise        [0.0 .. 1.0]

    Features issues du CODE SOURCE (statiques) :
      F5  - random() sans seed                 {0, 1}
      F6  - seed presente                      {0, 1}
      F7  - nombre d'appels reseau             entier norm.
      F8  - utilisation de datetime            {0, 1}
      F9  - lecture de fichiers externes       {0, 1}
      F10 - variables d'environnement          {0, 1}
      F11 - commandes pip install              {0, 1}

    Feature META :
      F12 - nombre de cellules normalise       [0.0 .. 1.0]
    """
    nb_total  = max(comparaison["nb_total"], 1)
    nb_cells  = max(len(parsed_nb.cells), 1)

    f1  = comparaison["nb_match"] / nb_total
    f2  = comparaison["nb_error"] / nb_total
    f3  = 1.0 if comparaison["erreur_globale"] else 0.0
    f4  = min(temps_execution / 120.0, 1.0)   # normalise sur 120s

    f5  = 1.0 if (parsed_nb.has_random and not parsed_nb.has_seed) else 0.0
    f6  = 1.0 if parsed_nb.has_seed     else 0.0
    f7  = min(len(parsed_nb.pip_installs) / 5.0, 1.0)
    f8  = 1.0 if parsed_nb.has_datetime else 0.0
    f9  = 1.0 if parsed_nb.has_file     else 0.0
    f10 = 1.0 if parsed_nb.has_environ  else 0.0
    f11 = 1.0 if parsed_nb.pip_installs else 0.0
    f12 = min(nb_cells / 50.0, 1.0)   # normalise sur 50 cellules

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12]

FEATURE_NAMES = [
    "taux_match", "taux_erreur", "erreur_globale",
    "temps_exec_norm", "random_sans_seed", "seed_presente",
    "nb_pip_norm", "has_datetime", "has_fichier",
    "has_environ", "has_pip_install", "nb_cellules_norm"
]