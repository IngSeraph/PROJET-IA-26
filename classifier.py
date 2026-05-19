import joblib
import os
import numpy as np
from feature_extractor import extract_features

MODEL_PATH = "models/rf_model.pkl"
CLASSES    = ["non_reproductible", "partiel", "reproductible"]

def charger_modele():
    """Charge le modele ML si disponible."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def classify_par_regles(score, parsed_nb):
    """Fallback : classification deterministe par seuils."""
    problemes = []
    if parsed_nb.has_random and not parsed_nb.has_seed:
        problemes.append("random_sans_seed")
    if parsed_nb.has_datetime:
        problemes.append("datetime_now")
    if parsed_nb.has_network:
        problemes.append("appel_reseau")
    if parsed_nb.has_file:
        problemes.append("fichier_externe")

    if score >= 95:
        label = "reproductible"
    elif score >= 60:
        label = "partiel"
    else:
        label = "non_reproductible"

    # Penalite si problemes graves
    if problemes and label == "reproductible":
        label = "partiel"

    return label, round(score, 1), "regles", problemes

def classify_par_ml(model, features, score):
    """Classification par RandomForest avec probabilites."""
    X          = np.array(features).reshape(1, -1)
    label_idx  = model.predict(X)[0]
    probas     = model.predict_proba(X)[0]
    label      = CLASSES[label_idx]
    confiance  = round(probas[label_idx] * 100, 1)
    return label, confiance, "machine_learning"

def classify(parsed_nb, comparaison, temps_execution=0.0):
    """
    Fonction principale de classification.
    Strategie hybride : ML si modele disponible, regles sinon.
    """
    features = extract_features(parsed_nb, comparaison, temps_execution)
    score    = comparaison["score"]

    model = charger_modele()

    if model is not None:
        #Voie ML
        label, confiance, methode = classify_par_ml(
            model, features, score
        )
        problemes = []
        if parsed_nb.has_random and not parsed_nb.has_seed:
            problemes.append("random_sans_seed")
        if parsed_nb.has_datetime:
            problemes.append("datetime_now")
        if parsed_nb.has_network:
            problemes.append("appel_reseau")
        if parsed_nb.has_file:
            problemes.append("fichier_externe")
    else:
        #Voie regles (fallback)
        label, confiance, methode, problemes = classify_par_regles(
            score, parsed_nb
        )

    #Recommandations
    recommandations = []
    if "random_sans_seed" in problemes:
        recommandations.append(
            "Ajouter np.random.seed(42) en debut de notebook"
        )
    if "datetime_now" in problemes:
        recommandations.append(
            "Eviter datetime.now() — les valeurs changent a chaque execution"
        )
    if "appel_reseau" in problemes:
        recommandations.append(
            "Remplacer les appels reseau par des donnees locales"
        )
    if "fichier_externe" in problemes:
        recommandations.append(
            "Inclure les fichiers de donnees dans le projet"
        )

    return {
        "label":           label,
        "confiance":       confiance,
        "methode":         methode,
        "score_reprod":    score,
        "problemes":       problemes,
        "recommandations": recommandations,
        "features":        features
    }