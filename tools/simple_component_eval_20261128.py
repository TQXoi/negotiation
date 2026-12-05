"""Standard SimpleEnv evaluator with isolated Z3 component interventions registered."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Simple_Env.buyer.component_ablation_20261128 import register
register()
from Simple_Env.eval import main
if __name__ == "__main__":
    main()
