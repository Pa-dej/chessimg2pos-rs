"""Refine the locator's corners on flat dark checkerboard images."""

import numpy as np

from .preprocess import box_to_corners, corners_to_box


def _sample(luma, xs, ys):
    valid = (xs >= 0) & (xs < luma.shape[1]) & (ys >= 0) & (ys < luma.shape[0])
    return luma[ys[valid].astype(int), xs[valid].astype(int)]


def _edge_profile(luma, low, high):
    margin = (high - low) / 16
    start, stop = np.clip([low + margin, high - margin], 0, luma.shape[0]).astype(int)
    if stop <= start:
        return np.zeros(luma.shape[1])
    scanlines = luma[start:stop:max(1, (stop - start) // 96)]
    return np.r_[0, np.minimum(np.abs(np.diff(scanlines, axis=1)), 48).mean(axis=0)]


def _fit_axis(edges, start, length):
    pitch = length / 8
    scales = np.arange(-18, 19)[:, None]
    offsets = np.arange(-42, 43)[None, :]
    steps = pitch * (1 + scales / 100)
    origins = start + length / 2 - 4 * steps + pitch * offsets / 48
    indexes = np.floor(origins[..., None] + steps[..., None] * np.arange(1, 8) + 0.5).astype(int)
    valid = (indexes > 0) & (indexes + 1 < len(edges))
    smoothed = np.convolve(edges, [0.45, 1, 0.45], mode="same")
    values = np.where(valid, smoothed[indexes.clip(0, len(edges) - 1)], 0)
    minimum = values.min(axis=-1)
    scores = minimum * 0.55 + values.mean(axis=-1) * 0.45 - 0.012 * (abs(offsets) + abs(scales))
    scores[minimum < 3.5] = 0
    scale, offset = np.unravel_index(scores.argmax(), scores.shape)
    if scores[scale, offset] < 4.5:
        return None
    return origins[scale, offset], steps[scale, 0]


def refine_board_grid(image, corners):
    """Snap a nearly frontal dark board to its visible checkerboard grid."""
    bounds = corners_to_box(corners)
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if (
        min(width, height) < 64 or not np.isfinite(corners).all()
        or np.max(np.abs(np.asarray(corners) - box_to_corners(bounds))) > 0.08 * max(width, height)
    ):
        return corners

    grid_x, grid_y = np.meshgrid(np.arange(8), np.arange(8))
    rgb = np.asarray(image)
    # Check only the coarse region before computing luminance for the full image.
    xs = left + (grid_x + 0.5) * width / 8
    ys = top + (grid_y + 0.5) * height / 8
    valid = (xs >= 0) & (xs < image.width) & (ys >= 0) & (ys < image.height)
    sampled = rgb[ys[valid].astype(int), xs[valid].astype(int)]
    weights = np.array([77, 150, 29], dtype=np.uint16)
    intensity = sampled @ weights // 256
    if len(intensity) < 32 or np.sort(intensity)[len(intensity) // 2] > 110:
        return corners
    luma = (rgb @ weights // 256).astype(np.int16)
    xfit = _fit_axis(_edge_profile(luma, top, bottom), left, width)
    yfit = _fit_axis(_edge_profile(luma.T, left, right), top, height)
    if xfit is None or yfit is None:
        return corners
    x, dx = xfit
    y, dy = yfit
    if abs(dx - dy) > 0.08 * max(dx, dy):
        return corners

    parity = (grid_x + grid_y) % 2 == 0
    groups = []
    for mask in (parity, ~parity):
        xs = x + (grid_x[mask, None] + [0.15, 0.15, 0.85, 0.85]) * dx
        ys = y + (grid_y[mask, None] + [0.15, 0.85, 0.15, 0.85]) * dy
        groups.append(_sample(luma, xs, ys))
    if any(len(group) < 88 for group in groups):
        return corners
    medians = [np.sort(group)[len(group) // 2] for group in groups]
    contrast = abs(medians[0] - medians[1])
    if max(medians) > 110 or contrast < 8:
        return corners
    if any((np.abs(group - median) <= contrast // 3).mean() < 0.75
           for group, median in zip(groups, medians)):
        return corners
    return box_to_corners((x, y, x + 8 * dx, y + 8 * dy))
