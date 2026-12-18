from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "scripts"))

from algorithm_workflow import analyze


if __name__ == "__main__":
    analyze(ROOT)
