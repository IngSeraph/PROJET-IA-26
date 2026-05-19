from flask import Flask, request, jsonify
import os, uuid, time, tempfile, nbformat

from notebook_parser    import parse_notebook
from docker_runner      import run_notebook_in_docker
from comparator         import compare_notebooks
from classifier         import classify
from evaluation         import evaluer_systeme
from feature_extractor  import extract_features
app      = Flask(__name__)
from flask import render_template

@app.route("/")
def index():
    return render_template("index.html")
RAPPORTS = {}

def pipeline_complet(notebook_path):
    """
    Execution du pipeline complet sur un notebook.
    Retourne le rapport final.
    """
    # 1. Parser
    parsed_nb = parse_notebook(notebook_path)

    # 2. Reexecuter dans Docker
    t_debut = time.time()
    nb_reexecute, err = run_notebook_in_docker(notebook_path)
    temps_exec = time.time() - t_debut

    if nb_reexecute is None:
        return None, f"Echec execution Docker : {err}"

    # 3. Comparer
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb_original = nbformat.read(f, as_version=4)
    comparaison = compare_notebooks(nb_original, nb_reexecute)

    # 4. Classifier (ML ou regles)
    resultat = classify(parsed_nb, comparaison, temps_exec)

    return {
        "classification":   resultat,
        "statistiques": {
            "score":          comparaison["score"],
            "cellules_ok":    comparaison["nb_match"],
            "cellules_erreur":comparaison["nb_error"],
            "cellules_total": comparaison["nb_total"],
            "temps_exec_sec": round(temps_exec, 2)
        },
        "details_cellules": comparaison["details"]
    }, None

@app.route("/check", methods=["POST"])
def check():
    if "file" not in request.files:
        return jsonify({"erreur": "Fichier manquant"}), 400

    fichier = request.files["file"]
    if not fichier.filename.endswith(".ipynb"):
        return jsonify({"erreur": "Format invalide"}), 400

    tmp = os.path.join(tempfile.gettempdir(),
                       f"{uuid.uuid4()}.ipynb")
    fichier.save(tmp)

    try:
        rapport, err = pipeline_complet(tmp)
        if err:
            return jsonify({"erreur": err}), 500

        rapport_id        = str(uuid.uuid4())[:8]
        rapport["id"]     = rapport_id
        rapport["fichier"]= fichier.filename
        RAPPORTS[rapport_id] = rapport
        return jsonify(rapport), 200
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

@app.route("/report/<rid>", methods=["GET"])
def get_report(rid):
    r = RAPPORTS.get(rid)
    return (jsonify(r), 200) if r else (jsonify({"erreur": "Introuvable"}), 404)

@app.route("/reports", methods=["GET"])
def list_reports():
    return jsonify(list(RAPPORTS.values())), 200

@app.route("/evaluate", methods=["POST"])
def evaluate():
    def pred_fn(path):
        r, _ = pipeline_complet(path)
        return r["classification"]["label"] if r else "erreur"
    resultats = evaluer_systeme(pred_fn)
    return jsonify(resultats), 200

@app.route("/health", methods=["GET"])
def health():
    import os
    model_ok = os.path.exists("models/rf_model.pkl")
    return jsonify({
        "status":        "ok",
        "modele_ml":     "charge" if model_ok else "absent (mode regles)",
        "nb_rapports":   len(RAPPORTS)
    }), 200

if __name__ == "__main__":
    app.run(debug=True, port=5000)