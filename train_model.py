import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report,
                             confusion_matrix, accuracy_score)
from sklearn.preprocessing import LabelEncoder

# ── Labels : 0 = non_reprod / 1 = partiel / 2 = reproductible ──
LABELS = {
    "non_reproductible": 0,
    "partiel":           1,
    "reproductible":     2
}

def creer_dataset_exemple():
    """
    Dataset d'entrainement manuel.
    Chaque ligne = [f1..f12] + label
    En production : remplacer par de vrais notebooks annotes.
    """
    # Format : [taux_match, taux_err, err_glob, temps,
    #           rand_ss, seed, pip, datetime, fich, env, pip_inst, cells]
    X = np.array([
        # REPRODUCTIBLES
        [1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
        [0.97,0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3],
        [1.0, 0.0, 0.0, 0.05,0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
        [0.96,0.0, 0.0, 0.15,0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4],
        [1.0, 0.0, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5],

        # PARTIELLEMENT REPRODUCTIBLES
        [0.75,0.1, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3],
        [0.80,0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2],
        [0.65,0.2, 0.0, 0.5, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.6],
        [0.70,0.1, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.4],
        [0.82,0.0, 0.0, 0.35,0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3],

        # NON REPRODUCTIBLES
        [0.2, 0.6, 1.0, 0.8, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5],
        [0.0, 1.0, 1.0, 0.9, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.4],
        [0.3, 0.5, 0.0, 0.6, 1.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.7],
        [0.1, 0.7, 1.0, 0.7, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.3],
        [0.4, 0.4, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.8],
    ])

    y = np.array([
        2, 2, 2, 2, 2,   # reproductible
        1, 1, 1, 1, 1,   # partiel
        0, 0, 0, 0, 0    # non_reproductible
    ])
    return X, y

def entrainer_modele(X=None, y=None, save_path="models/rf_model.pkl"):
    """
    Entraine le RandomForest et sauvegarde le modele.
    """
    if X is None or y is None:
        X, y = creer_dataset_exemple()

    print(f"Dataset : {len(X)} exemples, {X.shape[1]} features")
    print(f"Classes : {np.bincount(y)} (NR / Partiel / Repro)\n")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Modele RandomForest
    model = RandomForestClassifier(
        n_estimators  = 100,
        max_depth     = 5,
        min_samples_split = 2,
        random_state  = 42,
        class_weight  = "balanced"
    )
    model.fit(X_train, y_train)

    #Evaluation
    y_pred = model.predict(X_test)

    print("=== Resultats sur le jeu de test ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.2%}\n")

    print("Rapport de classification :")
    print(classification_report(
        y_test, y_pred,
        target_names=["Non reprod.", "Partiel", "Reproductible"]
    ))

    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    #Validation croisee
    scores_cv = cross_val_score(model, X, y, cv=3, scoring="accuracy")
    print(f"\nValidation croisee (3-fold) : {scores_cv.mean():.2%}"
          f" (+/- {scores_cv.std():.2%})")

    #Importance des features 
    from feature_extractor import FEATURE_NAMES
    importances = model.feature_importances_
    print("\nImportance des features (top 5) :")
    ranked = sorted(zip(FEATURE_NAMES, importances),
                    key=lambda x: x[1], reverse=True)
    for name, imp in ranked[:5]:
        bar = "█" * int(imp * 40)
        print(f"  {name:<25} {imp:.3f}  {bar}")

    #Sauvegarde
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print(f"\nModele sauvegarde : {save_path}")

    return model

if __name__ == "__main__":
    entrainer_modele()