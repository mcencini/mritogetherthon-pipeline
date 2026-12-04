from edmri.paths import CONFIG_PATH, RESULTS_PATH
import subprocess
from pathlib import Path
import numpy as np
import sys

out = Path(RESULTS_PATH, f"optimisation/examples/ADC{sys.argv[1]}/tadred_results")
b_sel = np.loadtxt(out / "optimised_protocol.txt")
print("selected b-values:", b_sel)

target_test = np.load("/home/mri/team/stages/analysis/full_targets_test.npy")

def rmse(true, est):
    return np.sqrt(np.mean((true-est)**2))

subprocess.run(["edmri-apply", "--force", "--example", f"ADC{sys.argv[1]}", "--config", "apply_default.yaml",
                "data.input=/home/mri/team/stages/analysis/full_signals_test.npy", f"task_network={out}/trained_task_network.pt"], check=True)


D_net = np.load(Path(RESULTS_PATH, f"application/examples/ADC{sys.argv[1]}/predictions.npy"))

for i in range(D_net.shape[1]):
    rmse_val = rmse(target_test[:, i], D_net[:, i])
    print(f"RMSE for b={b_sel[i]}: {rmse_val:.4f}")