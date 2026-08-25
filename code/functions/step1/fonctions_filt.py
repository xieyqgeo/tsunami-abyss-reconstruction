import scipy as scipy
import scipy.signal as sp
#from skimage.draw import polygon
from scipy.ndimage import gaussian_filter
import scipy.fft
import h5py
import hdf5plugin

import numpy as np
def taper(data, window="cosine", fftbins=False, axis=None):
    """
    Apply tapering along specifed axes 

Parameters
----------
data: array
    The data to taper.
window: float, str, tuple or iterable.
    The window to apply. If the window requires a parameter, a tuple can be passed
    (e.g. ("tukey", 0.05)). Please refer to `scipy.signal.get_window` for more
    details. If `window`can be parsed, it will be used for all axes. Otherwise, an
    iterable with one window per axis to taper must be supplied.
fftbins: bool
    Either to apply periodic tapering (True) or symetric tapering (False).
axis: None, int, or iterable of int.
    The axes along which the tapering must be applied. If None all axis are tapered.
    If some axis are reapeted, tapering will only be applied once.
"""
    if axis is None:
        axes = set(range(data.ndim))
    elif isinstance(axis, int):
        axes = (axis,)
    elif hasattr(axis, "__iter__"):
        axes = set(axis)
    else:
        raise ValueError("axis must be None, integer or an iterable of integer")
    try:
        sp.get_window(window, 0)
        windows = (window,) * len(axes)
    except:
        if not len(window) == len(axes):
            raise ValueError("`window` could not be parsed")
        else:
            windows = window
    out = np.copy(data)
    for window, axis in zip(windows, axes):
        out = taper_along_axis(out, window, fftbins, axis)
    return out

def taper_along_axis(data, window="cosine", fftbins=False, axis=0):
    if not isinstance(axis, int):
        raise ValueError("axis must be an integer")
    check_axis(axis, data.ndim)
    w = sp.get_window(window, data.shape[axis], fftbins=fftbins)
    w = expand_vector(w, data.ndim, axis)
    return data * w

def expand_vector(v, ndim, axis):
    check_axis(axis, ndim)
    axis = axis % ndim
    shape = [-1 if ax == axis else 1 for ax in range(ndim)]
    return v.reshape(shape)

def check_axis(axis, ndim):
    if axis < -ndim or axis >= ndim:
        raise np.AxisError(axis, ndim)

def fk_transform(data, samp, psd=True, window="cosine"):
    """Create an fk-diagram (2D FFT)

The notation assumes that the first axis of data is the
temporal axis, and the second one being the spatial axis,
though the routine generally applies to any axis order.

Parameters
----------
data : 2d array
    Data to compute the FK-diagram for
samp : tuple of size 2
    Sampling frequencies along the two axes of `data`.
    If the first axis represents time and the second axis space,
    then the units of `samp` are 1/s and 1/m, respectively.
PSD : bool
    Whether or not to return the fk-spectrum of the data.
    If true, the spectrum will be cut along the second
    dimension, which is redundant due to symmetry.
    Default: true
window : float, str or tuple
    Applied window before computing the FFT to reduces edge effects.
    Please refer to scipy.signal.get_window. If None, no tappering will be applied.
    Default: "cosine"

    Returns
    -------
    fk : 2d array
        The shifted Fourier transform of the data. If PSD == true,
        the fk-spectrum is returned, defined as 2 * np.log2(|F|)
    f : 1d array
        The vector of frequencies along the first axis
    k : 1d array
        The vector of frequencies along the second axis. This vector
        is cut by half if PSD == true
    """

    Nt, Nch = data.shape
    fs, ks = samp

    # If a taper is requested, apply an isotropic cosine taper
    if window is not None:
        data = taper(data, window)

    # FFT and shift
    fk = scipy.fft.fftshift(scipy.fft.fft2(data))
    # Frequency vectors
    k = -scipy.fft.fftshift(scipy.fft.fftfreq(Nch, 1 / ks))
    f = scipy.fft.fftshift(scipy.fft.fftfreq(Nt, 1 / fs))

    if psd:
        fk = 20 * np.log10(np.abs(fk))
        fk = fk + np.flip(fk, axis=(0, 1))
        fk = fk[Nt // 2 :]
        f = f[Nt // 2 :]

    return fk, f, k

def fk_filter(data, samp, vmin, vmax, window="cosine", spatial_axis=1):
    """Filter the data within a given velocity range

    Parameters
    ----------
    data : 2d array
        The data to be filtered. The second axis is assumed to be
        the spatial axis. The axes can be swapped by setting
        `spatial_axis = 0`.
    samp : tuple of size 2
        Sampling frequencies along the two axes of `data`.
        If the first axis represents time and the second axis space,
        then the units of `samp` are 1/s and 1/m, respectively.
    vmin, vmax : float
        Signed velocities outside of which the data are attenuated.
        Requires -np.inf <= vmin < vmax <= +np.inf
    window : float, str or tuple
        Applied window before computing the FFT to reduces edge effects.
        Please refer to scipy.signal.get_window. If None, no tappering will be applied.
        Default: "cosine"
    spatial_axis : int
        Which axis of `data` denotes the spatial axis. Default: 1

    Returns
    -------
    data_fk : 2d array
        Filtered data
    win : 2d array
        The wedge-shaped taper that was applied to the data
    """

    # If the first axis is the spatial axis, transpose input
    if spatial_axis == 0:
        data = data.T
        samp = samp[::-1]

    # Get the 2D FFT
    fk, f, k = fk_transform(data=data, samp=samp, psd=False, window=window)
    # Create a wedge-shaped taper
    win = _draw_polygon_win(f, -k, -vmax, -vmin)
    # Apply the taper and invert the FFT shift
    fk_win = scipy.fft.ifftshift(win * fk)
    # Inverse FFT
    data_fk = np.real(scipy.fft.ifft2(fk_win))

    # If the first axis is the spatial axis, transpose result
    if spatial_axis == 0:
        data_fk = data_fk.T

    return data_fk, win


def mask_high_energy_channels(data, threshold_factor=10.0, metric='std'):
    """
    Masque (met à zéro) les canaux avec une énergie anormalement élevée
    
    Parameters:
    -----------
    data : array 2D (distance x temps)
        Données DAS
    threshold_factor : float
        Facteur multiplicatif du seuil (ex: 3.0 pour 3*std)
    metric : str
        'rms' : énergie RMS (racine carrée de la moyenne des carrés)
        'std' : écart-type
        'both' : utilise le minimum des deux seuils
    
    Returns:
    --------
    masked_data : array 2D
        Données avec canaux énergétiques masqués
    mask : array 1D (boolean)
        Masque des canaux gardés (True) ou rejetés (False)
    energy : array 1D
        Énergie de chaque canal
    """
    #energyalongdistance=np.sqrt((data**2).mean(dim='time'))

    if metric == 'rms':
        # Énergie RMS le long du temps pour chaque canal
        energy = np.sqrt((data**2).mean(dim='time'))
    elif metric == 'std':
        # Écart-type le long du temps
        energy = data.std(dim='time')
 
    else:
        raise ValueError("metric doit être 'rms', 'std', ou 'both'")
    
    # Calculer le seuil basé sur la médiane et MAD (robust à outliers)
    median_energy = np.median(energy)
    mad = np.median(np.abs(energy - median_energy))
    threshold = median_energy + threshold_factor * 1.4826 * mad  # 1.4826 pour approximer std
    
    # Alternative : seuil basé sur la moyenne et std
    # mean_energy = np.mean(energy)
    # std_energy = np.std(energy)
    # threshold = mean_energy + threshold_factor * std_energy
    
    # Créer le masque
    mask = energy <= threshold
    
    # Appliquer le masque
    masked_data = data.copy()
    masked_data[:,~mask] = 0
    
    n_masked = np.sum(~mask)
    n_total = len(mask)
  #  print(f"  Canaux masqués: {n_masked}/{n_total} ({100*n_masked/n_total:.1f}%)")
  #  print(f"  Seuil d'énergie: {threshold:.2e}")
  #  print(f"  Énergie médiane: {median_energy:.2e}")
  #  print(f"  Énergie max: {np.max(energy):.2e}")
    
    return masked_data, mask, energy


def _draw_polygon_win(f, k, vmin, vmax):
    """Helper routine to create a wedge-shaped 2D window

    Used by fk_filter to taper FK-transformed data around
    a given velocity range
    """

    Nk, Nf = len(k), len(f)

    # In the trivial case that vmin = -inf and vmax = inf, all the coefficients are kept
    if (vmax == np.inf) and (vmin == -np.inf):
        return np.ones((Nf, Nk))

    k_range = np.linspace(k.min(), k.max(), 1001)
    try:
        f_range_min = vmin * k_range
        f_range_max = vmax * k_range
    except RuntimeWarning:
        print(k_range)

    dir_vmin = np.sign(vmin)
    dir_vmax = np.sign(vmax)

    win = np.zeros((Nf, Nk))

    k_centre = np.argmin(np.abs(k))
    right = Nk - 1
    down = 0
    up = Nf - 1

    f_centre = np.argmin(np.abs(f))

    """ Centre point """
    r = [f_centre]
    c = [k_centre]

    """ Upper bound """

    # If vmax is zero
    if vmax == 0:
        r.append(f_centre)
        c.append(right)
    # If vmax is infinite
    elif not np.isfinite(vmax):
        r.append(up)
        r.append(up)
        c.append(k_centre)
        c.append(right)
    # If vmax is very large but finite
    elif f_range_max.max() > f.max():
        if dir_vmax > 0:
            r.append(up)
            r.append(up)
        else:
            r.append(down)
            r.append(down)
        c.append(np.argmin(np.abs(k - dir_vmax * f.max() / vmax)))
        c.append(right)
    else:
        r.append(np.argmin(np.abs(dir_vmax * f - f_range_max.max())))
        c.append(right)

    """ Lower bound """

    # If min is zero
    if vmin == 0:
        r.append(f_centre)
        c.append(right)
    # If vmin is (negative) infinite
    elif not np.isfinite(vmin):
        r.append(down)
        r.append(down)
        c.append(right)
        c.append(k_centre)
    # If vmin is very small but finite
    elif f_range_min.max() > f.max():
        if dir_vmin > 0:
            r.append(up)
            r.append(up)
        else:
            r.append(down)
            r.append(down)
        c.append(right)
        c.append(np.argmin(np.abs(k - dir_vmin * f.max() / vmin)))
    else:
        r.append(np.argmin(np.abs(dir_vmin * f - f_range_min.max())))
        c.append(right)

    """ Centre point """
    r.append(f_centre)
    c.append(k_centre)

    rr, cc = polygon(r, c)
    win[rr, cc] = 1
    win = win + np.flip(win, axis=(0, 1))

    # Smooth the edges of the taper
    win = gaussian_filter(win, sigma=30.0, mode="constant") #initialement c'était 2.0

    return win

import numpy as np
from matplotlib.path import Path

def polygon(r, c, shape=None):
    """
    Approximate replacement for skimage.draw.polygon.

    Parameters
    ----------
    r, c : array-like
        Coordinates of polygon vertices (row, col).
    shape : tuple (optional)
        Shape of the image (rows, cols). If provided, the output
        will be clipped to this shape.

    Returns
    -------
    rr, cc : ndarray of ints
        Row and column indices of pixels inside the polygon.
    """
    r = np.asarray(r)
    c = np.asarray(c)
    vertices = np.vstack((c, r)).T  # (x, y) order for Path

    if shape is None:
        rmin, rmax = np.floor(r.min()), np.ceil(r.max())
        cmin, cmax = np.floor(c.min()), np.ceil(c.max())
    else:
        rmin, rmax = 0, shape[0]
        cmin, cmax = 0, shape[1]

    rr_grid, cc_grid = np.meshgrid(
        np.arange(rmin, rmax, dtype=int),
        np.arange(cmin, cmax, dtype=int),
        indexing='ij'
    )
    coords = np.vstack((cc_grid.ravel(), rr_grid.ravel())).T

    path = Path(vertices)
    mask = path.contains_points(coords).reshape(rr_grid.shape)

    rr = rr_grid[mask]
    cc = cc_grid[mask]
    return rr, cc

# Example usage
r = [1, 4, 4, 1]
c = [1, 1, 4, 4]

rr, cc = polygon(r, c, shape=(10, 10))
print(rr, cc)
