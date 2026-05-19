import nbformat
import ast
import re

class ParsedNotebook:
    def __init__(self, kernel, cells, deps, pip_installs,
                 has_seed, has_random, has_datetime,
                 has_network, has_file, has_environ):
        self.kernel       = kernel
        self.cells        = cells
        self.deps         = deps
        self.pip_installs = pip_installs
        self.has_seed     = has_seed
        self.has_random   = has_random
        self.has_datetime = has_datetime
        self.has_network  = has_network
        self.has_file     = has_file
        self.has_environ  = has_environ

def parse_notebook(path):
    with open(path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    code_cells   = [c for c in nb.cells if c.cell_type == "code"]
    source_total = "\n".join("".join(c.source) for c in code_cells)

    deps         = set()
    pip_installs = []

    for cell in code_cells:
        source = "".join(cell.source)
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        deps.add(a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    deps.add(node.module.split(".")[0])
        except SyntaxError:
            pass
        pip_installs.extend(re.findall(r"!pip install (.+)", source))

    kernel = nb.metadata.get("kernelspec", {}).get("name", "python3")

    return ParsedNotebook(
        kernel       = kernel,
        cells        = code_cells,
        deps         = list(deps),
        pip_installs = pip_installs,
        has_seed     = bool(re.search(r"\.seed\(|random_state\s*=", source_total)),
        has_random   = bool(re.search(r"random\.random\(\)|np\.random\.", source_total)),
        has_datetime = bool(re.search(r"datetime\.now\(\)|time\.time\(\)", source_total)),
        has_network  = bool(re.search(r"requests\.|urllib\.request", source_total)),
        has_file     = bool(re.search(r"read_csv\(|open\(|read_excel\(", source_total)),
        has_environ  = bool(re.search(r"os\.environ", source_total)),
    )