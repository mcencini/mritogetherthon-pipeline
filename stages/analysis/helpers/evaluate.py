from edmri.paths import CONFIG_PATH, RESULTS_PATH
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

results = np.zeros((6, 5))
for i in range(6, 24, 3):
    out = Path(RESULTS_PATH, f"optimisation/examples/ADW{i}/tadred_results")
    b_sel = np.loadtxt(out / "optimised_protocol.txt")
    print("selected b-values:", b_sel)

    target_test = np.load("/home/mri/team/stages/analysis/full_targets_test.npy")

    def rmse(true, est):
        return np.sqrt(np.mean((true - est) ** 2))

    subprocess.run(
        [
            "edmri-apply",
            "--force",
            "--example",
            f"ADW{i}",
            "--config",
            "/home/mri/team/stages/analysis/apply_default.yaml",
            "data.input=/home/mri/team/stages/analysis/full_signals_test.npy",
            f"task_network={out}/trained_task_network.pt",
        ],
        check=True,
    )
    D_net = np.load(Path(RESULTS_PATH, f"application/examples/ADW{i}/predictions.npy"))

    for j in range(D_net.shape[1]):
        rmse_val = rmse(target_test[:, j], D_net[:, j])
        print(f"RMSE for b={b_sel[j]}: {rmse_val:.4f}")
        results[i // 3 - 2, j] = rmse_val

norm_results = results / np.max(results[-1:, :], axis=0)

for i, k in enumerate(["f", "s0_1", "d1", "s0_2", "d2"]):
    plt.plot(range(6, 24, 3), norm_results[:, i], label=k)
plt.xlabel("Number of b-values")
plt.ylabel("Normalized RMSE")
plt.title("RMSE vs Number of b-values")
plt.legend()
plt.savefig("/home/mri/team/stages/analysis/rmse_vs_bvals.png")
plt.close()
