"""Offline colour-only second pass on a blurred paper end.

Runs after validating that the unmodified crop has a single white component.
The mask is used for the auxiliary observation only, never for the driving
line. Neither the depth map nor the control gains are changed.
"""

import cv2
import numpy as np
from optical import edges
from rim_sensor import paper


def correct(im):
    try:
        rough, end = paper(im)
    except ValueError:
        return im, "no initial component"
    widths = edges(im, rough, end)
    if len(widths) < 6 or np.median(widths) < 1.6:
        return im, "unmodified"
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
    bg = np.median(g[:32:2, ::4])
    inner = cv2.erode(rough, np.ones((19, 19), np.uint8))
    if inner.sum() < 50:
        return im, "insufficient interior"
    bright = np.median(g[inner > 0])
    if bright - bg < 35:
        return im, "insufficient contrast"
    # The dark seam can cross the lower contour of the light sleeve.
    # Blend the white interior and a local background sample 8 px below.
    # The estimate is clipped at the surrounding ground level. Restrict
    # the new component to a 4 px margin around the original silhouette.
    local = np.full_like(g, bg)
    local[:-8] = np.minimum(bg, g[8:])
    local = cv2.GaussianBlur(local, (5, 5), 1.3)
    threshold = 0.45 * bright + 0.55 * local
    allowed = cv2.dilate(rough, np.ones((9, 9), np.uint8)) > 0
    mask = ((g > threshold) & allowed).astype(np.uint8) * 255
    result = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    try:
        region, last = paper(result)
    except ValueError:
        return im, "inconsistent mask"
    if (
        abs(last - end) > 4
        or np.logical_and(region, rough).sum() < 0.84 * np.logical_or(region, rough).sum()
    ):
        return im, "inconsistent contour"
    return result, "refined"
