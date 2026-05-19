import os
import json
from sklearn.metrics import (classification_report,
                             confusion_matrix, accuracy_score)

# Jeu de test annote manuellement
JEU_TEST = [
    {"fichier": "tests/analyse_iris.ipynb",   "label": "reproductible"},
    {"fichier": "tests/scraping_prix.ipynb",  "label": "partiel"},
    {"fichier": "tests/model_training.ipynb", "label": "non_reproductible"},
    {"fichier": "tests/fichier_manq.ipynb",   "label": "non_reproductible"},
    {"fichier": "tests/pip_install.ipynb",    "label": "partiel"},
]

def evaluer_systeme(pipeline_fn):
    """
    Evalue le systeme complet sur le jeu de test.
    pipeline_fn : fonction qui prend un chemin .ipynb
                  et retourne un label predit
    """
    y_reel  = []
    y_predit = []
    details  = []

    for item in JEU_TEST:
        chemin = item["fichier"]
        if not os.path.exists(chemin):
            print(f"  [IGNORE] {chemin} introuvable")
            continue

        label_predit = pipeline_fn(chemin)
        y_reel.append(item["label"])
        y_predit.append(label_predit)

        correct = label_predit == item["label"]
        details.append({
            "fichier":       os.path.basename(chemin),
            "attendu":       item["label"],
            "predit":        label_predit,
            "correct":       correct
        })
        status = "OK" if correct else "ERREUR"
        print(f"  [{status}] {os.path.basename(chemin)}"
              f"  →  {label_predit}  (attendu : {item['label']})")

    if not y_reel:
        print("Aucun notebook disponible pour l'evaluation.")
        return {}

    classes = ["non_reproductible", "partiel", "reproductible"]
    print("\n=== Accuracy globale ===")
    print(f"  {accuracy_score(y_reel, y_predit):.0%}")

    print("\n=== Rapport de classification ===")
    print(classification_report(y_reel, y_predit,
                                labels=classes,
                                zero_division=0))

    print("=== Matrice de confusion ===")
    cm = confusion_matrix(y_reel, y_predit, labels=classes)
    print(f"  {'':15} NR    Part.  Repro")
    for label, row in zip(["NR", "Partiel", "Repro"], cm):
        print(f"  {label:<15} {row[0]:>3}   {row[1]:>3}   {row[2]:>3}")

    return {
        "accuracy": accuracy_score(y_reel, y_predit),
        "details":  details
    }