import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0e


def plot_param_maps(param_img, slice_idx, vmax=(200,0.01),cmaps=("hot", "jet")):
    "Plot T2 and ADC maps for each mibirth in param_img."
    mib_keys = list(param_img.keys())
    num_mib = len(mib_keys)

    fig, axes = plt.subplots(num_mib, 2, figsize=(8, 3 * num_mib))


    # Handle case where there's only one mib
    if num_mib == 1:
        axes = [axes]

    for i, mib in enumerate(mib_keys):
        # T2 (column 0)
        im1 = axes[i][0].imshow(param_img[mib][:, :, slice_idx[mib], 0], vmin=0, vmax=vmax[0], cmap=cmaps[0])
        axes[i][0].set_title("T2 (ms)")
        axes[i][0].axis('off')
        fig.colorbar(im1, ax=axes[i][0])


        # ADC (column 1)
        im2 = axes[i][1].imshow(param_img[mib][:, :, slice_idx[mib], 1], vmin=0, vmax=vmax[1], cmap=cmaps[1])
        axes[i][1].set_title("ADC (mm$^2$/s)")
        axes[i][1].axis('off')
        fig.colorbar(im2, ax=axes[i][1])

        #label in column 0
        axes[i][0].set_ylabel(f"mibirth {mib}", rotation=90, labelpad=20, va='center')

    plt.tight_layout()
    plt.show()


    
def normalise(signal, grad):
    """
    Normalise by mean of b0 (and lowest TE if available).

    signal:
        - (M, N) OR
        - (X, Y, Z, N)

    grad:
        expected to work with unpack_grad -> returns b, TE
    """

    _, b, te = unpack_grad(grad)

    # find lowest b-value
    min_b = np.min(b)
    ref_mask = (b == min_b)

    # among those, find lowest TE if available
    if te is not None:
        min_te = np.min(te[ref_mask])
        ref_mask = ref_mask & (te == min_te)

    ref_idx = np.where(ref_mask)[0]

    if ref_idx.size == 0:
        raise ValueError("No normalisation volume found.")

    # compute mean reference along last axis
    ref_signal = np.mean(signal[..., ref_idx], axis=-1, keepdims=True)

    # avoid divide-by-zero
    ref_signal = np.clip(ref_signal, 1e-8, None)

    # normalise (broadcasts automatically)
    norm_signal = signal / ref_signal

    return norm_signal



def unpack_grad(grad):
    g = grad[:, :3]
    b = grad[:, 3]
    te = grad[:, 4]

    return g, b, te



def direction_average(img, grad):
    """
    Direction-average a 4D image by unique (b, TE) pairs.

    Parameters
    ----------
    img : np.ndarray
        4D image of shape (X, Y, Z, N)
    grad : np.ndarray
        Array of shape (N, 5) with columns [gx, gy, gz, b, TE]

    Returns
    -------
    da_img : np.ndarray
        Direction-averaged image of shape (X, Y, Z, M)
    da_grad : np.ndarray
        Array of shape (M, 5) with columns [gx, gy, gz, b, TE]
    """

    _, b, TE = unpack_grad(grad)

    # define shells using b and TE only
    shell_table = np.column_stack((b, TE))

    # unique shells and mapping from each volume to shell index
    unique_shells, inverse = np.unique(shell_table, axis=0, return_inverse=True)

    n_shells = unique_shells.shape[0]

    # preallocate output image
    da_img = np.zeros(img.shape[:3] + (n_shells,), dtype=img.dtype)

    # preallocate output grad: [gx gy gz b TE]
    da_grad = np.zeros((n_shells, 5), dtype=grad.dtype)

    for i in range(n_shells):
        shell_index = (inverse == i)

        # average all directions in this shell
        da_img[..., i] = img[..., shell_index].mean(axis=-1)

        # set gradient direction to zero after direction averaging
        da_grad[i, 0:3] = 0
        da_grad[i, 3] = unique_shells[i, 0]   # b
        da_grad[i, 4] = unique_shells[i, 1]   # TE

    return da_img, da_grad


#voxelwise t2-adc model function 
def t2adc(t2, d, grad):
    b = grad[:,3]  # b-value
    te = grad[:,4]  # TE

    return np.exp(-(te-np.min(te))/t2) * np.exp(-b*d)


def mse_objective(params, data, grad):
    """Mean squared error objective."""
    t2, d = params
    model = t2adc(t2, d, grad)
    return np.mean((data - model) ** 2)


def rician_objective(params, data, grad, sigma, eps=1e-12):
    """Negative mean Rician log-likelihood."""
    t2, d = params
    s = t2adc(t2, d, grad)

    data = np.maximum(data, eps)
    s = np.maximum(s, eps)
    sigma = max(sigma, eps)

    z = (data * s) / (sigma ** 2)

    log_likelihood = (
        np.log(data)
        - 2 * np.log(sigma)
        - (data ** 2 + s ** 2) / (2 * sigma ** 2)
        + np.log(i0e(z) + eps) + z  # log I0(z), without I0 overflowing for large z
    )

    return -np.mean(log_likelihood)


def make_objective(obj, sigma=None):
    """Return the requested objective function."""
    if obj == "mse":
        return mse_objective
    if obj == "rician":
        if sigma is None:
            raise ValueError("sigma must be provided for the Rician objective.")

        def objective(params, data, grad):
            return rician_objective(params, data, grad, sigma=sigma)

        return objective

    raise ValueError(f"Unknown objective: {obj}")



def add_rician_noise(data: np.ndarray, snr: float = 20.0) -> np.ndarray:
    """
    Add Rician noise to MRI magnitude data (NumPy version).
    """
    if snr <= 0:
        return data

    scale = 1.0 / snr

    noise_real = np.random.randn(*data.shape) * scale
    noise_imag = np.random.randn(*data.shape) * scale

    data_real = data + noise_real
    data_imag = noise_imag

    data_noisy = np.sqrt(data_real**2 + data_imag**2)

    return data_noisy