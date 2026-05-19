import math

def normalize(text):
    return " ".join(str(text).strip().split())

def floats_equal(a, b, tol=1e-6):
    try:
        return math.isclose(float(a), float(b), rel_tol=tol)
    except (ValueError, TypeError):
        return False

def compare_outputs(orig_outputs, new_outputs):
    if not orig_outputs and not new_outputs:
        return "match"
    if len(orig_outputs) != len(new_outputs):
        return "mismatch"
    for orig, new in zip(orig_outputs, new_outputs):
        if new.get("output_type") == "error":
            return "error"
        orig_text = normalize("".join(orig.get("text", [])))
        new_text  = normalize("".join(new.get("text",  [])))
        if orig_text == new_text:
            continue
        if floats_equal(orig_text, new_text):
            continue
        return "mismatch"
    return "match"

def compare_notebooks(nb_original, nb_reexecute):
    """
    Compare cellule par cellule.
    Retourne un dict avec score global + detail par cellule.
    """
    orig_cells = [c for c in nb_original.cells   if c.cell_type == "code"]
    new_cells  = [c for c in nb_reexecute.cells  if c.cell_type == "code"]

    details   = []
    nb_match  = 0
    nb_error  = 0
    nb_total  = 0

    for i, (orig, new) in enumerate(zip(orig_cells, new_cells)):
        if not orig.outputs and not new.outputs:
            continue
        status = compare_outputs(orig.outputs, new.outputs)
        details.append({"cellule": i + 1, "status": status})
        nb_total += 1
        if status == "match":
            nb_match += 1
        elif status == "error":
            nb_error += 1

    score = (nb_match / nb_total * 100) if nb_total > 0 else 100.0

    return {
        "score":      round(score, 2),
        "nb_match":   nb_match,
        "nb_error":   nb_error,
        "nb_total":   nb_total,
        "erreur_globale": nb_error == nb_total and nb_total > 0,
        "details":    details
    }