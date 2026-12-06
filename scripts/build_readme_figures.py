"""Compatibility entry point; the figure builder lives in the reusable package."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seoul_foreigners_ml.overview_figures import main

if __name__ == "__main__":
    main()
