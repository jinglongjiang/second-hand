import numpy as np


def point_to_segment_dist(x1, y1, x2, y2, x3, y3):
    """
    Calculate the closest distance between point(x3, y3) and a line segment with two endpoints (x1, y1), (x2, y2)

    """
    px = x2 - x1
    py = y2 - y1

    if px == 0 and py == 0:
        return np.linalg.norm((x3-x1, y3-y1))

    u = ((x3 - x1) * px + (y3 - y1) * py) / (px * px + py * py)

    if u > 1:
        u = 1
    elif u < 0:
        u = 0

    # (x, y) is the closest point to (x3, y3) on the line segment
    x = x1 + u * px
    y = y1 + u * py

    return np.linalg.norm((x - x3, y-y3))


def segment_origin_dists(x1, y1, x2, y2):
    """point_to_segment_dist(x1, y1, x2, y2, 0, 0) for 1-D arrays of segments at once, bit-identical:
    same element ops, and batched matmul reproduces norm's BLAS dot (checked on random inputs)"""
    px = x2 - x1
    py = y2 - y1
    zero = (px == 0) & (py == 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        u = ((0 - x1) * px + (0 - y1) * py) / (px * px + py * py)
    u = np.where(u > 1, 1, np.where(u < 0, 0, u))
    x = x1 + u * px
    y = y1 + u * py
    v = np.where(zero[:, None], np.stack([0 - x1, 0 - y1], 1), np.stack([x - 0, y - 0], 1))
    return np.sqrt((v[:, None, :] @ v[:, :, None]).ravel())
