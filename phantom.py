"""Generate paired clean and ghosted short-axis cardiac phantoms."""
import numpy as np
from scipy.ndimage import gaussian_filter


def motion_ghost(image, shift):
    """Replace alternating phase-encoding lines with those of a displaced image."""
    spectrum = np.fft.fft2(image)
    displaced = np.fft.fft2(np.roll(image, shift, axis=1))
    spectrum[1::2] = displaced[1::2]
    return np.abs(np.fft.ifft2(spectrum))


def make_subject(subject_id, seed):
    rng = np.random.default_rng([seed, subject_id])
    y, x = np.mgrid[-1:1:32j, -1:1:32j]
    x = x - rng.uniform(-0.12, 0.12)
    y = y - rng.uniform(-0.12, 0.12)
    radius = rng.uniform(0.23, 0.36)
    contrast = rng.uniform(0.5, 0.9)
    rows = []
    for level in (0.80, 1.00, 0.90):
        r = radius * level
        body = (x / 0.83) ** 2 + (y / 0.78) ** 2 < 1
        lv = np.hypot(x + 0.12, y)
        rv = ((x - 0.15) / r) ** 2 + ((y + 0.06) / (1.1 * r)) ** 2 < 1
        tissue = 0.06 + 0.17 * body + 0.34 * rv
        tissue[lv < r] = 0.36
        tissue[lv < 0.68 * r] = contrast
        tissue = gaussian_filter(tissue, rng.uniform(0.45, 0.85))
        shifted = motion_ghost(tissue, rng.integers(1, 5))
        # Matched noise keeps each pair balanced for anatomy, level and noise.
        noise = rng.normal(0, rng.uniform(0.018, 0.055), tissue.shape)
        rows.extend([tissue + noise, shifted + noise])
    return np.array(rows, dtype=np.float32)


def dataset(subject_ids, seed):
    images = np.concatenate([make_subject(int(i), seed) for i in subject_ids])
    labels = np.tile([0, 1], len(images) // 2)
    return images, labels, np.repeat(subject_ids, 6)
