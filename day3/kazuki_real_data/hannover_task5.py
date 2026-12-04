# Exported analysis cells; no notebook outputs included.

# Exploratory work in progress; run cells interactively.

# Hannover settings are provisional, pending team final settings.

# %%
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

pipeline_dir = (
    Path(__file__).resolve().parent.parent / "team05_pipeline"
)

# Also allow access to the organiser helpers used earlier
helpers_dir = Path(__file__).resolve().parent.parent / "process-055T"

sys.path.insert(0, str(helpers_dir))
sys.path.insert(0, str(pipeline_dir))

import t5_core as core
import t5_denoise as denoise

data_h, grad_h, mask_h, affine_h, slice_h = core.load()

print("Image shape:", data_h.shape)
print("Gradient table shape:", grad_h.shape)
print("Mask voxels:", mask_h.sum())
print("All image values finite:", np.isfinite(data_h).all())
print("Plotting slice:", slice_h)

# %%
# Proposed noise setting for the Hannover comparison
SIGMA_H = 1.0 / 49
N_JOBS_H = 2

# Normalise and average diffusion directions
da_h, da_grad_h = core.prepare(data_h, grad_h)
signals_h_before = da_h[mask_h]

print("Masked signal shape:", signals_h_before.shape)
print("All masked values finite:", np.isfinite(signals_h_before).all())
print("Normalised sigma:", SIGMA_H)
print("Parallel workers:", N_JOBS_H)

# %%
from joblib import Parallel, delayed, parallel_config
import time

started = time.time()

print("Searching starting parameters...", flush=True)

starts_h_before = core.grid_start(
    signals_h_before,
    da_grad_h,
    objective="rician",
    sigma=SIGMA_H,
    chunk=40,
)

print("Fitting the one-compartment model...", flush=True)

with parallel_config(
    backend="loky",
    n_jobs=N_JOBS_H,
    inner_max_num_threads=1,
):
    results = Parallel(batch_size=128, verbose=5)(
        delayed(core.fit_voxel)(
            signal,
            da_grad_h,
            x0=start,
            objective="rician",
            sigma=SIGMA_H,
        )
        for signal, start in zip(signals_h_before, starts_h_before)
    )

params_1c_h_before = np.asarray(results)

print("Parameter shape:", params_1c_h_before.shape)
print("All estimates finite:", np.isfinite(params_1c_h_before).all())
print("Median T2* (ms):", np.median(params_1c_h_before[:, 0]))
print("Median ADC (mm²/s):", np.median(params_1c_h_before[:, 1]))
print("Elapsed seconds:", round(time.time() - started, 1))

# %%
started = time.time()

print("Fitting the two-compartment model before MP-PCA...", flush=True)

with parallel_config(
    backend="loky",
    n_jobs=N_JOBS_H,
    inner_max_num_threads=1,
):
    params_2c_h_before = core.fit_2c_many(
        signals_h_before,
        da_grad_h,
        params_1c_h_before,
        objective="rician",
        sigma=SIGMA_H,
        n_jobs=N_JOBS_H,
    )

print("Parameter shape:", params_2c_h_before.shape)
print("All estimates finite:", np.isfinite(params_2c_h_before).all())

for k, name in enumerate(core.NAMES_2C):
    print(f"Median {name}: {np.nanmedian(params_2c_h_before[:, k]):.6g}")

print("Elapsed seconds:", round(time.time() - started, 1))

# %%
import nibabel as nib

results_h_dir = Path.home() / "data/zebra-placenta/team05_output/kazuki_hannover"
results_h_dir.mkdir(parents=True, exist_ok=True)

# Save parameter maps using the source image geometry
for name, params in [
    ("hannover_1c_before.nii.gz", params_1c_h_before),
    ("hannover_2c_before.nii.gz", params_2c_h_before),
]:
    image = nib.Nifti1Image(core.to_img(params, mask_h), affine_h)
    nib.save(image, str(results_h_dir / name))

# Save numerical results and fitting settings
np.savez_compressed(
    results_h_dir / "hannover_before_results.npz",
    params_1c=params_1c_h_before,
    params_2c=params_2c_h_before,
    names_1c=np.array(["T2_star", "ADC"]),
    names_2c=np.array(core.NAMES_2C),
    mask=mask_h,
    affine=affine_h,
    grad=da_grad_h,
    sigma=SIGMA_H,
    objective="rician",
    bounds_1c=np.array(core.BOUNDS),
    bounds_2c=np.array(core.BOUNDS_2C),
)

print("Before-denoising results saved to:", results_h_dir)

# %%
def plot_hannover_maps(params_1c, params_2c, mask, slice_index, label):
    """Plot f from the two-compartment fit and T2*/ADC from the one-compartment fit."""
    values = [
        params_2c[:, 0],
        params_1c[:, 0],
        params_1c[:, 1],
    ]

    titles = [
        "f (two-compartment)",
        "T2* (ms; one-compartment)",
        "ADC (mm²/s; one-compartment)",
    ]

    cmaps = ["viridis", "hot", "magma"]

    # Fixed ranges can also be used for the after-denoising figure
    limits = [(0, 1), (0, 250), (0, 0.01)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    slice_mask = mask[:, :, slice_index]
    x, y = np.where(slice_mask)

    for ax, voxel_values, title, cmap, (vmin, vmax) in zip(
        axes, values, titles, cmaps, limits
    ):
        image = np.full(mask.shape, np.nan)
        image[mask] = voxel_values

        im = ax.imshow(
            np.ma.masked_invalid(image[:, :, slice_index].T),
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_facecolor("black")
        ax.set_xlim(max(0, x.min() - 3), min(mask.shape[0] - 1, x.max() + 3))
        ax.set_ylim(max(0, y.min() - 3), min(mask.shape[1] - 1, y.max() + 3))
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, extend="max")

    fig.suptitle(f"Hannover: {label} — slice {slice_index}")
    fig.tight_layout()
    return fig

# %%
fig_h_before = plot_hannover_maps(
    params_1c=params_1c_h_before,
    params_2c=params_2c_h_before,
    mask=mask_h,
    slice_index=slice_h,
    label=f"Before denoising (provisional sigma = {SIGMA_H:.4f})",
)

plt.show()

# %%
def plot_hannover_comparison(
    p1_before, p2_before,
    p1_after, p2_after,
    mask, slice_index,
    settings_label,
):
    """Compare before/after maps using identical display ranges."""
    datasets = [
        [p2_before[:, 0], p1_before[:, 0], p1_before[:, 1]],
        [p2_after[:, 0], p1_after[:, 0], p1_after[:, 1]],
    ]

    titles = [
        "f (two-compartment)",
        "T2* (ms; one-compartment)",
        "ADC (mm²/s; one-compartment)",
    ]
    cmaps = ["viridis", "hot", "magma"]
    limits = [(0, 1), (0, 250), (0, 0.01)]
    row_labels = ["Before denoising", "After denoising"]

    x, y = np.where(mask[:, :, slice_index])

    fig, axes = plt.subplots(
        2, 3, figsize=(14, 8), layout="constrained"
    )

    for k in range(3):
        for row in range(2):
            image = np.full(mask.shape, np.nan)
            image[mask] = datasets[row][k]

            ax = axes[row, k]
            im = ax.imshow(
                np.ma.masked_invalid(image[:, :, slice_index].T),
                origin="lower",
                cmap=cmaps[k],
                vmin=limits[k][0],
                vmax=limits[k][1],
            )

            ax.set_facecolor("black")
            ax.set_xlim(
                max(0, x.min() - 3),
                min(mask.shape[0] - 1, x.max() + 3),
            )
            ax.set_ylim(
                max(0, y.min() - 3),
                min(mask.shape[1] - 1, y.max() + 3),
            )
            ax.set_title(f"{row_labels[row]}: {titles[k]}")
            ax.axis("off")

        fig.colorbar(
            im,
            ax=axes[:, k].tolist(),
            fraction=0.046,
            extend="max",
        )

    fig.suptitle(
        f"Hannover: before/after comparison — slice {slice_index}\n"
        f"{settings_label}"
    )
    return fig

# %%
def plot_hannover_differences(
    p1_before, p2_before,
    p1_after, p2_after,
    mask, slice_index,
    settings_label,
):
    """Plot paired parameter differences: after minus before."""
    differences = [
        p2_after[:, 0] - p2_before[:, 0],
        p1_after[:, 0] - p1_before[:, 0],
        p1_after[:, 1] - p1_before[:, 1],
    ]

    titles = [
        "Δf (two-compartment)",
        "ΔT2* (ms; one-compartment)",
        "ΔADC (mm²/s; one-compartment)",
    ]

    x, y = np.where(mask[:, :, slice_index])
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.5), layout="constrained"
    )

    for ax, values, title in zip(axes, differences, titles):
        image = np.full(mask.shape, np.nan)
        image[mask] = values
        shown_slice = image[:, :, slice_index]

        finite = shown_slice[np.isfinite(shown_slice)]
        if finite.size == 0:
            raise ValueError("No finite differences in the selected slice.")

        limit = max(float(np.percentile(np.abs(finite), 98)), 1e-12)

        im = ax.imshow(
            np.ma.masked_invalid(shown_slice.T),
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )

        ax.set_facecolor("black")
        ax.set_xlim(max(0, x.min() - 3), min(mask.shape[0] - 1, x.max() + 3))
        ax.set_ylim(max(0, y.min() - 3), min(mask.shape[1] - 1, y.max() + 3))
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, extend="both")

    fig.suptitle(
        f"Hannover: after − before — slice {slice_index}\n"
        f"{settings_label}"
    )
    return fig
