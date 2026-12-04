# Exported analysis cells; no notebook outputs included.

# Exploratory work in progress; run cells interactively.

# Hannover settings are provisional, pending team final settings.

# %%
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# Set this to your local Nottingham input directory.
NOTTINGHAM_DIR = Path.home() / "data/nottingham-placenta-dwi"
data_dir = NOTTINGHAM_DIR
source_path = data_dir / "placenta_DWI.nii.gz"

nottingham_img = nib.load(str(source_path))
nottingham_data = nottingham_img.get_fdata(dtype=np.float32)

print("Image shape:", nottingham_data.shape)
print("Header zooms:", nottingham_img.header.get_zooms())
print("Spatial units:", nottingham_img.header.get_xyzt_units())
print("Affine:")
print(nottingham_img.affine)
print("All values finite:", np.isfinite(nottingham_data).all())

# %%
# b-values from the supplied README, in acquisition order.
bvals_nottingham = np.array([
    0, 1, 3, 9, 18, 32, 54, 88, 110, 147,
    180, 200, 230, 270, 300, 350, 400, 450, 500
], dtype=float)

# Convert (x, y, measurements) to (x, y, slice, measurements).
dwi_nottingham = nottingham_data[:, :, None, :]

assert dwi_nottingham.shape[3] == len(bvals_nottingham)

print("Working image shape:", dwi_nottingham.shape)

plt.figure(figsize=(6, 6))
plt.imshow(
    dwi_nottingham[:, :, 0, 0].T,
    origin="lower",
    cmap="gray",
)
plt.title("Nottingham: b = 0")
plt.xlabel("x [pixels]")
plt.ylabel("y [pixels]")
plt.show()

# %%
b0_image = dwi_nottingham[:, :, 0, 0]

# Candidate mask based on the supplied zeroed background.
mask_nottingham = (
    (b0_image > 0)
    & np.all(np.isfinite(dwi_nottingham[:, :, 0, :]), axis=2)
)

if not mask_nottingham.any():
    raise ValueError("The candidate mask is empty.")

x, y = np.where(mask_nottingham)
padding = 5

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(b0_image.T, origin="lower", cmap="gray")
ax.contour(
    mask_nottingham.T,
    levels=[0.5],
    colors="red",
    linewidths=0.8,
)

ax.set_xlim(max(0, x.min() - padding), min(255, x.max() + padding))
ax.set_ylim(max(0, y.min() - padding), min(255, y.max() + padding))
ax.set_title("Nottingham: nonzero-signal mask candidate")
ax.set_xlabel("x [pixels]")
ax.set_ylabel("y [pixels]")
plt.show()

print("Candidate mask voxels:", mask_nottingham.sum())

# %%
# Extract the 19 measurements from each masked voxel.
signals_nottingham = dwi_nottingham[:, :, 0, :][mask_nottingham]

# Normalise each voxel by its own b=0 signal.
b0_nottingham = np.isclose(bvals_nottingham, 0)
s0_nottingham = signals_nottingham[:, b0_nottingham].mean(axis=1)

normalised_nottingham = (
    signals_nottingham / s0_nottingham[:, None]
)

mean_signal_nottingham = normalised_nottingham.mean(axis=0)

plt.figure(figsize=(7, 4))
plt.plot(bvals_nottingham, mean_signal_nottingham, "o-")
plt.xlabel("b-value (s/mm²)")
plt.ylabel("Mean voxel-normalised signal")
plt.title("Nottingham: signal before denoising")
plt.grid(alpha=0.3)
plt.show()

print("Masked signal shape:", signals_nottingham.shape)
print("All values finite:", np.isfinite(normalised_nottingham).all())

# %%
from dipy.denoise.localpca import mppca

mask_nottingham_3d = mask_nottingham[:, :, None]

denoised_nottingham, sigma_nottingham = mppca(
    dwi_nottingham,
    mask=mask_nottingham_3d,
    patch_radius=[2, 2, 0],
    return_sigma=True,
    out_dtype=np.float32,
)

print("Output shape:", denoised_nottingham.shape)
print("All values finite:", np.isfinite(denoised_nottingham).all())
print(
    "Median estimated sigma inside mask:",
    np.median(sigma_nottingham[mask_nottingham_3d]),
)

# %%
print("Mask voxels:", np.count_nonzero(mask_nottingham_3d))

sigma_values = sigma_nottingham[mask_nottingham_3d]
print("Number of selected sigma values:", sigma_values.size)
print("Finite sigma values:", np.isfinite(sigma_values).sum())

print("Input maximum:", dwi_nottingham.max())
print("Output maximum:", denoised_nottingham.max())
print("Nonzero output values:", np.count_nonzero(denoised_nottingham))

# %%
denoised_nottingham_svd, sigma_nottingham_svd = mppca(
    dwi_nottingham.astype(np.float64),
    mask=mask_nottingham_3d,
    patch_radius=[2, 2, 0],
    pca_method="svd",
    return_sigma=True,
    out_dtype=np.float64,
)

selected_sigma = sigma_nottingham_svd[mask_nottingham_3d]
finite_sigma = np.isfinite(selected_sigma)

print("Finite sigma values:", finite_sigma.sum(), "/", selected_sigma.size)
print("All output values finite:", np.isfinite(denoised_nottingham_svd).all())

if finite_sigma.all():
    print("Median sigma:", np.median(selected_sigma))
else:
    print("Noise estimation is still incomplete.")

# %%
volume = int(np.flatnonzero(bvals_nottingham == 500)[0])

before = dwi_nottingham[:, :, 0, volume]
after = denoised_nottingham_svd[:, :, 0, volume]
residual = before - after

# %%
before = dwi_nottingham[:, :, 0, 0]
after = denoised_nottingham_svd[:, :, 0, 0]
residual = before - after

x, y = np.where(mask_nottingham)

# %%
# Select the b = 500 volume
volume = int(np.flatnonzero(np.isclose(bvals_nottingham, 500))[0])

before = dwi_nottingham[:, :, 0, volume]
after = denoised_nottingham_svd[:, :, 0, volume]
residual = before - after

x, y = np.where(mask_nottingham)

# Use the same intensity scale for before and after
vmax = before[mask_nottingham].max()
limit = max(np.abs(residual[mask_nottingham]).max(), 1e-12)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, image, title in zip(
    axes[:2],
    [before, after],
    ["Before MP-PCA", "After MP-PCA"],
):
    ax.imshow(
        image.T,
        origin="lower",
        cmap="gray",
        vmin=0,
        vmax=vmax,
    )
    ax.set_title(title)

im = axes[2].imshow(
    residual.T,
    origin="lower",
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit,
)
axes[2].set_title("Residual: before − after")
fig.colorbar(im, ax=axes[2], fraction=0.046)

# Zoom to the tissue region
for ax in axes:
    ax.set_xlim(
        max(0, x.min() - 5),
        min(before.shape[0] - 1, x.max() + 5),
    )
    ax.set_ylim(
        max(0, y.min() - 5),
        min(before.shape[1] - 1, y.max() + 5),
    )
    ax.set_xlabel("x [pixels]")
    ax.set_ylabel("y [pixels]")

fig.suptitle(
    f"Nottingham: b = {bvals_nottingham[volume]:g} s/mm²"
)
fig.tight_layout()
plt.show()

print("Displayed b-value:", bvals_nottingham[volume])

# %%
volume = int(np.flatnonzero(bvals_nottingham == 500)[0])

before = dwi_nottingham[:, :, 0, volume]
after = denoised_nottingham_svd[:, :, 0, volume]
residual = before - after

print("Displayed b-value:", bvals_nottingham[volume])

# %%
fig.suptitle(f"Nottingham: b = {bvals_nottingham[volume]:g} s/mm²")
fig.tight_layout()
plt.show()

# %%
# Select the b = 500 volume
volume = int(np.flatnonzero(np.isclose(bvals_nottingham, 500))[0])

before = dwi_nottingham[:, :, 0, volume]
after = denoised_nottingham_svd[:, :, 0, volume]
residual = before - after

x, y = np.where(mask_nottingham)

# Use the same intensity scale for before and after
vmax = before[mask_nottingham].max()
limit = max(np.abs(residual[mask_nottingham]).max(), 1e-12)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, image, title in zip(
    axes[:2],
    [before, after],
    ["Before MP-PCA", "After MP-PCA"],
):
    ax.imshow(
        image.T,
        origin="lower",
        cmap="gray",
        vmin=0,
        vmax=vmax,
    )
    ax.set_title(title)

im = axes[2].imshow(
    residual.T,
    origin="lower",
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit,
)
axes[2].set_title("Residual: before − after")
fig.colorbar(im, ax=axes[2], fraction=0.046)

# Zoom to the tissue region
for ax in axes:
    ax.set_xlim(
        max(0, x.min() - 5),
        min(before.shape[0] - 1, x.max() + 5),
    )
    ax.set_ylim(
        max(0, y.min() - 5),
        min(before.shape[1] - 1, y.max() + 5),
    )
    ax.set_xlabel("x [pixels]")
    ax.set_ylabel("y [pixels]")

fig.suptitle(
    f"Nottingham: b = {bvals_nottingham[volume]:g} s/mm²"
)
fig.tight_layout()
plt.show()

print("Displayed b-value:", bvals_nottingham[volume])

# %%
def ivim_signal(b, f, D, D_star):
    """Return the normalised two-component IVIM signal."""
    slow = np.exp(-b * D)
    fast = np.exp(-b * D_star)

    return (1 - f) * slow + f * fast

# %%
test_signal = ivim_signal(
    bvals_nottingham,
    f=0.3,
    D=0.001,
    D_star=0.02,
)

print("Predicted signal shape:", test_signal.shape)
print("Signal at b=0:", test_signal[np.isclose(bvals_nottingham, 0)])
print("All values finite:", np.isfinite(test_signal).all())

# %%
def ivim_mse(params, b, measured_signal):
    """Return the mean squared error for normalised IVIM signals."""
    f, D, D_star = params

    predicted_signal = ivim_signal(b, f, D, D_star)
    return float(np.mean((measured_signal - predicted_signal) ** 2))


# Identical signals should give zero error
print(
    "Self-check MSE:",
    ivim_mse([0.3, 0.001, 0.02], bvals_nottingham, test_signal),
)

# %%
def ivim_mse(params, b, measured_signal):
    """Return the mean squared error for the normalised IVIM signal."""
    f, D, D_star = params
    predicted_signal = ivim_signal(b, f, D, D_star)

    return float(np.mean((measured_signal - predicted_signal) ** 2))

# %%
from scipy.optimize import minimize

# Normalise each voxel by its own b=0 signal, then average
signals_before = dwi_nottingham[:, :, 0, :][mask_nottingham]
s0_before = signals_before[:, np.isclose(bvals_nottingham, 0)].mean(axis=1)
mean_before = (signals_before / s0_before[:, None]).mean(axis=0)

# Scale parameters to help numerical optimisation
ivim_scale = np.array([1.0, 0.001, 0.01])

# Parameter order: f, D, D_star
ivim_bounds = np.array([
    [0.0, 1.0],
    [0.000001, 0.005],
    [0.005, 0.3],
])

initial_params = np.array([0.3, 0.001, 0.02])

fit_mean_before = minimize(
    lambda scaled_params: ivim_mse(
        scaled_params * ivim_scale,
        bvals_nottingham,
        mean_before,
    ),
    x0=initial_params / ivim_scale,
    bounds=ivim_bounds / ivim_scale[:, None],
    method="L-BFGS-B",
)

params_mean_before = fit_mean_before.x * ivim_scale

print("Success:", fit_mean_before.success)
print("Message:", fit_mean_before.message)
print("Estimated [f, D, D_star]:", params_mean_before)
print("Mean squared error:", fit_mean_before.fun)

# %%
# Plot the measured mean signal and fitted IVIM curve
b_curve = np.linspace(0, bvals_nottingham.max(), 500)

predicted_curve = ivim_signal(
    b_curve,
    *params_mean_before,
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax in axes:
    ax.plot(
        bvals_nottingham,
        mean_before,
        "o",
        label="Measured mean signal",
    )
    ax.plot(
        b_curve,
        predicted_curve,
        "-",
        label="IVIM fit",
    )
    ax.set_xlabel("b-value (s/mm²)")
    ax.set_ylabel("Normalised signal")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_title("Before MP-PCA: full b-value range")

axes[1].set_xlim(0, 35)
axes[1].set_title("Low-b detail")

fig.tight_layout()
plt.show()

# %%
# Check sensitivity to the upper bound on D_star
wider_bounds = ivim_bounds.copy()
wider_bounds[2, 1] = 1.0

fit_mean_wider = minimize(
    lambda scaled_params: ivim_mse(
        scaled_params * ivim_scale,
        bvals_nottingham,
        mean_before,
    ),
    x0=params_mean_before / ivim_scale,
    bounds=wider_bounds / ivim_scale[:, None],
    method="L-BFGS-B",
)

params_mean_wider = fit_mean_wider.x * ivim_scale

print("Success:", fit_mean_wider.success)
print("Original [f, D, D_star]:", params_mean_before)
print("Wider-bound [f, D, D_star]:", params_mean_wider)
print("Original MSE:", fit_mean_before.fun)
print("Wider-bound MSE:", fit_mean_wider.fun)

# %%
from scipy.optimize import least_squares

# Check the fit using a least-squares solver
fit_mean_check = least_squares(
    lambda params: (
        ivim_signal(bvals_nottingham, *params) - mean_before
    ),
    x0=params_mean_before,
    bounds=(wider_bounds[:, 0], wider_bounds[:, 1]),
    x_scale=ivim_scale,
    ftol=1e-10,
    xtol=1e-10,
    gtol=1e-10,
    max_nfev=3000,
)

params_mean_check = fit_mean_check.x

print("Success:", fit_mean_check.success)
print("Message:", fit_mean_check.message)
print("Estimated [f, D, D_star]:", params_mean_check)
print(
    "Mean squared error:",
    ivim_mse(params_mean_check, bvals_nottingham, mean_before),
)

# %%
# Normalise each denoised voxel by its own denoised b=0 signal
signals_after = denoised_nottingham_svd[:, :, 0, :][mask_nottingham]
s0_after = signals_after[:, np.isclose(bvals_nottingham, 0)].mean(axis=1)

if not np.isfinite(signals_after).all() or np.any(s0_after <= 0):
    raise ValueError("Invalid denoised signals or non-positive b=0 signal.")

mean_after = (signals_after / s0_after[:, None]).mean(axis=0)

# Fit with the same solver and bounds as the before-denoising check
fit_mean_after = least_squares(
    lambda params: (
        ivim_signal(bvals_nottingham, *params) - mean_after
    ),
    x0=params_mean_check,
    bounds=(wider_bounds[:, 0], wider_bounds[:, 1]),
    x_scale=ivim_scale,
    ftol=1e-10,
    xtol=1e-10,
    gtol=1e-10,
    max_nfev=3000,
)

params_mean_after = fit_mean_after.x

print("Success:", fit_mean_after.success)
print("Before [f, D, D_star]:", params_mean_check)
print("After  [f, D, D_star]:", params_mean_after)
print(
    "After mean squared error:",
    ivim_mse(params_mean_after, bvals_nottingham, mean_after),
)

# %%
def fit_ivim_voxels(signals, initial_params):
    """Fit each voxel using the same bounds and solver settings."""
    n_voxels = signals.shape[0]
    params = np.full((n_voxels, 3), np.nan)
    mse = np.full(n_voxels, np.nan)
    success = np.zeros(n_voxels, dtype=bool)

    s0 = signals[:, np.isclose(bvals_nottingham, 0)].mean(axis=1)

    for i in range(n_voxels):
        if not np.isfinite(signals[i]).all() or s0[i] <= 0:
            continue

        measured = signals[i] / s0[i]

        result = least_squares(
            lambda p: ivim_signal(bvals_nottingham, *p) - measured,
            x0=initial_params,
            bounds=(wider_bounds[:, 0], wider_bounds[:, 1]),
            x_scale=ivim_scale,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=3000,
        )

        if result.success and np.isfinite(result.x).all():
            params[i] = result.x
            mse[i] = np.mean(result.fun ** 2)
            success[i] = True

        if (i + 1) % 100 == 0 or i + 1 == n_voxels:
            print(f"  {i + 1}/{n_voxels} voxels")

    return params, mse, success


# Use the same starting parameters for both datasets
print("Fitting before MP-PCA...")
params_voxels_before, mse_before, success_before = fit_ivim_voxels(
    signals_before, params_mean_check
)

print("Fitting after MP-PCA...")
params_voxels_after, mse_after, success_after = fit_ivim_voxels(
    signals_after, params_mean_check
)

print("Successful fits before:", success_before.sum(), "/", len(success_before))
print("Successful fits after:", success_after.sum(), "/", len(success_after))

# %%
# Restore fitted parameters to their image locations
maps_before = np.full(mask_nottingham.shape + (3,), np.nan)
maps_after = np.full(mask_nottingham.shape + (3,), np.nan)

maps_before[mask_nottingham] = params_voxels_before
maps_after[mask_nottingham] = params_voxels_after

names = ["f", "D (mm²/s)", "D* (mm²/s)"]
cmaps = ["viridis", "magma", "magma"]

x, y = np.where(mask_nottingham)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))

for k, (name, cmap) in enumerate(zip(names, cmaps)):
    # Shared display range for before and after
    pooled = np.concatenate([
        params_voxels_before[:, k],
        params_voxels_after[:, k],
    ])
    finite = pooled[np.isfinite(pooled)]
    vmax = max(float(np.percentile(finite, 98)), 1e-12)

    for row, (maps, label) in enumerate([
        (maps_before, "Before MP-PCA"),
        (maps_after, "After MP-PCA"),
    ]):
        ax = axes[row, k]
        im = ax.imshow(
            np.ma.masked_invalid(maps[:, :, k].T),
            origin="lower",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
        )
        ax.set_facecolor("black")
        ax.set_xlim(max(0, x.min() - 3), min(255, x.max() + 3))
        ax.set_ylim(max(0, y.min() - 3), min(255, y.max() + 3))
        ax.set_title(f"{label}: {name}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, extend="max")

fig.suptitle("Nottingham: IVIM parameter maps")
fig.tight_layout()
plt.show()

# %%
# Count estimates within 1% of each parameter's bound range
for label, params in [
    ("Before MP-PCA", params_voxels_before),
    ("After MP-PCA", params_voxels_after),
]:
    print(label)

    for k, name in enumerate(["f", "D", "D_star"]):
        lower, upper = wider_bounds[k]
        tolerance = 0.01 * (upper - lower)

        values = params[:, k]
        finite = np.isfinite(values)

        near_lower = finite & (values <= lower + tolerance)
        near_upper = finite & (values >= upper - tolerance)

        print(
            f"  {name}: "
            f"near lower = {near_lower.sum()}, "
            f"near upper = {near_upper.sum()}, "
            f"non-finite = {(~finite).sum()}"
        )

# %%
from pathlib import Path

results_dir = Path.home() / "data/zebra-placenta/team05_output/kazuki_nottingham"
results_dir.mkdir(parents=True, exist_ok=True)

# Save the parameter-map figure
figure_path = results_dir / "ivim_maps_before_after.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")

# Save results and settings for reproducibility
results_path = results_dir / "ivim_results.npz"
np.savez_compressed(
    results_path,
    bvals=bvals_nottingham,
    mask=mask_nottingham,
    parameter_names=np.array(["f", "D", "D_star"]),
    params_before=params_voxels_before,
    params_after=params_voxels_after,
    maps_before=maps_before,
    maps_after=maps_after,
    mse_before=mse_before,
    mse_after=mse_after,
    success_before=success_before,
    success_after=success_after,
    bounds=wider_bounds,
    parameter_scale=ivim_scale,
    initial_params=params_mean_check,
    fit_method="Bounded least squares on voxel-normalised signals",
    model="(1-f)*exp(-b*D) + f*exp(-b*D_star)",
)

print("Figure saved:", figure_path)
print("Results saved:", results_path)

# %%
def estimate_high_b_adc(signals, bvals):
    """Estimate ADC from a high-b log-linear fit with a free intercept."""
    selected = bvals >= 200
    b = bvals[selected]
    high_b_signals = signals[:, selected]

    # Model: log(S) = intercept - b * ADC
    design = np.column_stack([np.ones(b.size), -b])

    valid = (
        np.isfinite(high_b_signals).all(axis=1)
        & (high_b_signals > 0).all(axis=1)
    )

    adc = np.full(signals.shape[0], np.nan)

    coefficients = np.linalg.lstsq(
        design,
        np.log(high_b_signals[valid]).T,
        rcond=None,
    )[0]

    adc[valid] = coefficients[1]
    return adc


adc_before = estimate_high_b_adc(signals_before, bvals_nottingham)
adc_after = estimate_high_b_adc(signals_after, bvals_nottingham)

print("Selected b-values:", bvals_nottingham[bvals_nottingham >= 200])

for label, values in [
    ("Before MP-PCA", adc_before),
    ("After MP-PCA", adc_after),
]:
    print(label)
    print("  Finite ADC estimates:", np.isfinite(values).sum())
    print("  Negative ADC estimates:", np.sum(values < 0))
    print("  Median ADC (mm²/s):", np.nanmedian(values))

# %%
# Restore ADC estimates to image locations
adc_map_before = np.full(mask_nottingham.shape, np.nan)
adc_map_after = np.full(mask_nottingham.shape, np.nan)

adc_map_before[mask_nottingham] = adc_before
adc_map_after[mask_nottingham] = adc_after

# Use a shared symmetric colour scale
pooled = np.concatenate([adc_before, adc_after])
finite = pooled[np.isfinite(pooled)]
limit = max(float(np.max(np.abs(finite))), 1e-12)

x, y = np.where(mask_nottingham)
fig_adc, axes = plt.subplots(1, 2, figsize=(10, 5))

for ax, image, title in zip(
    axes,
    [adc_map_before, adc_map_after],
    ["Before MP-PCA", "After MP-PCA"],
):
    im = ax.imshow(
        np.ma.masked_invalid(image.T),
        origin="lower",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.set_facecolor("black")
    ax.set_xlim(max(0, x.min() - 3), min(255, x.max() + 3))
    ax.set_ylim(max(0, y.min() - 3), min(255, y.max() + 3))
    ax.set_title(title)
    ax.axis("off")
    fig_adc.colorbar(im, ax=ax, fraction=0.046, label="ADC (mm²/s)")

fig_adc.suptitle("Nottingham: high-b ADC (b ≥ 200 s/mm²)")
fig_adc.tight_layout()
plt.show()

# %%
# Save the ADC figure
adc_figure_path = results_dir / "adc_maps_before_after.png"
fig_adc.savefig(adc_figure_path, dpi=200, bbox_inches="tight")

# Save ADC estimates and analysis settings
adc_results_path = results_dir / "adc_results.npz"
np.savez_compressed(
    adc_results_path,
    bvals=bvals_nottingham,
    selected_bvals=bvals_nottingham[bvals_nottingham >= 200],
    mask=mask_nottingham,
    adc_before=adc_before,
    adc_after=adc_after,
    adc_map_before=adc_map_before,
    adc_map_after=adc_map_after,
    fit_method="High-b log-linear fit with a free intercept",
    units="mm²/s",
)

print("Figure saved:", adc_figure_path)
print("Results saved:", adc_results_path)

# %%
# Estimate effective noise from a four-parameter raw-signal IVIM fit
params_4p_before = np.full((len(signals_before), 4), np.nan)
sigma_residual_before = np.full(len(signals_before), np.nan)

n = len(bvals_nottingham)
k = 4

for i, raw_signal in enumerate(signals_before):
    reference_s0 = s0_before[i]
    measured = raw_signal / reference_s0

    # Parameters: f, D, D_star, relative S0
    initial = np.r_[params_voxels_before[i], 1.0]
    lower = np.r_[wider_bounds[:, 0], 1e-6]
    upper = np.r_[wider_bounds[:, 1], np.inf]

    result = least_squares(
        lambda p: (
            p[3] * ivim_signal(bvals_nottingham, *p[:3]) - measured
        ),
        x0=initial,
        bounds=(lower, upper),
        x_scale=np.r_[ivim_scale, 1.0],
        max_nfev=3000,
    )

    if result.success and np.isfinite(result.x).all():
        params_4p_before[i] = result.x
        params_4p_before[i, 3] *= reference_s0

        # Convert residuals back to original image intensity units
        raw_residual = result.fun * reference_s0
        rss = np.sum(raw_residual ** 2)
        sigma_residual_before[i] = np.sqrt(rss / (n - k))

sigma_residual_median = np.nanmedian(sigma_residual_before)
sigma_mppca_median = np.nanmedian(
    sigma_nottingham_svd[mask_nottingham_3d]
)

print("Valid residual estimates:", np.isfinite(sigma_residual_before).sum())
print("Median residual sigma:", sigma_residual_median)
print("Median MP-PCA sigma:", sigma_mppca_median)
print("Residual / MP-PCA ratio:", sigma_residual_median / sigma_mppca_median)

# %%
# Reconstruct the raw-signal predictions from the four-parameter fits
predicted_raw = np.array([
    p[3] * ivim_signal(bvals_nottingham, *p[:3])
    for p in params_4p_before
])

residual_raw = signals_before - predicted_raw

median_residual = np.nanmedian(residual_raw, axis=0)
q25, q75 = np.nanpercentile(residual_raw, [25, 75], axis=0)

fig_residual, ax = plt.subplots(figsize=(8, 4))

ax.axhline(0, color="black", linestyle="--")
ax.plot(bvals_nottingham, median_residual, "o-", label="Median residual")
ax.fill_between(
    bvals_nottingham, q25, q75,
    alpha=0.2, label="Voxel residual IQR",
)
ax.set_xlabel("b-value (s/mm²)")
ax.set_ylabel("Measured − fitted signal (original units)")
ax.set_title("Nottingham: four-parameter IVIM residuals")
ax.legend()
ax.grid(alpha=0.3)
fig_residual.tight_layout()
plt.show()

# %%
fig_residual.savefig(
    results_dir / "ivim_residual_diagnostic.png",
    dpi=200,
    bbox_inches="tight",
)
