import numpy as np
import scipy
import scipy.optimize

try:
    import lapx as lap
except ImportError:
    import lap

from .kalman_filter import chi2inv95


def _bbox_ious(atlbrs, btlbrs):
    """Pure numpy IoU — no cython_bbox needed."""
    atlbrs = np.asarray(atlbrs, dtype=np.float64)
    btlbrs = np.asarray(btlbrs, dtype=np.float64)
    ious = np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float64)
    if ious.size == 0:
        return ious

    area_a = (atlbrs[:, 2] - atlbrs[:, 0]) * (atlbrs[:, 3] - atlbrs[:, 1])
    area_b = (btlbrs[:, 2] - btlbrs[:, 0]) * (btlbrs[:, 3] - btlbrs[:, 1])

    for i, a in enumerate(atlbrs):
        xx1 = np.maximum(a[0], btlbrs[:, 0])
        yy1 = np.maximum(a[1], btlbrs[:, 1])
        xx2 = np.minimum(a[2], btlbrs[:, 2])
        yy2 = np.minimum(a[3], btlbrs[:, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ious[i] = inter / (area_a[i] + area_b - inter + 1e-7)

    return ious


class Matching:

    @staticmethod
    def _indices_to_matches(cost_matrix, indices, thresh):
        matched_cost = cost_matrix[tuple(zip(*indices))]
        matched_mask = (matched_cost <= thresh)
        matches = indices[matched_mask]
        unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
        unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))
        return matches, unmatched_a, unmatched_b

    @staticmethod
    def linear_assignment(cost_matrix, thresh):
        if cost_matrix.size == 0:
            return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
        cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
        matches = np.array([[ix, mx] for ix, mx in enumerate(x) if mx >= 0])
        unmatched_a = np.where(x < 0)[0]
        unmatched_b = np.where(y < 0)[0]
        return matches, unmatched_a, unmatched_b

    @staticmethod
    def ious(atlbrs, btlbrs):
        return _bbox_ious(atlbrs, btlbrs)

    @staticmethod
    def iou_distance(atracks, btracks):
        if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or \
           (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
            atlbrs = atracks
            btlbrs = btracks
        else:
            atlbrs = [track.tlbr for track in atracks]
            btlbrs = [track.tlbr for track in btracks]
        cost_matrix = 1 - _bbox_ious(atlbrs, btlbrs)
        return cost_matrix

    @staticmethod
    def fuse_score(cost_matrix, detections):
        if cost_matrix.size == 0:
            return cost_matrix
        iou_sim = 1 - cost_matrix
        det_scores = np.array([det.score for det in detections])
        det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
        fuse_sim = iou_sim * det_scores
        return 1 - fuse_sim
