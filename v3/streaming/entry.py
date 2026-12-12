"""Run an original v3 stage with this experiment's explicit model/config."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
if __name__ == "__main__":
    stage = sys.argv.pop(1)
    assert stage in ("dev", "select_models", "polish_train", "train", "polish_select", "benchmark", "gate")
    sys.path.insert(0, str(HERE))
    sys.path.append(str(V3))
    # Use original stages verbatim where they have no fixed legacy paths.
    file = HERE / (stage + ".py")
    runpy.run_path(str(file if file.exists() else V3 / file.name), run_name="__main__")
