import json
from tqdm import tqdm
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple


def extract_hit_regions(scores, threshold=0.1):
    regions = []
    start = None
    for i, score in enumerate(scores):
        if score >= threshold:
            if start is None:
                start = i
        else:
            if start is not None:
                regions.append((start, i - 1))
                start = None

    if start is not None:
        regions.append((start, len(scores) - 1))
    return regions


def get_coverage_redundancy(cleaned_labels, cleaned_predicts, tau=-1):
    """
    Compute the coverage and redundancy of the predicted regions with respect to the ground truth regions.
    :param cleaned_labels: residue-level labels of antigen sequence
    :param cleaned_predicts: residue-level scores of antigen sequence
    :param tau: threshold for determining hit between gt and predicted region. If tau==-1, compute soft coverage.
    :return: coverage and redundancy lists
    """

    gt_regions = extract_hit_regions(cleaned_labels, threshold=1e-6)

    # 1. compute the weighting score w_i for each ground truth region
    weights = []
    for gt_region_i in gt_regions:
        w_i = np.log(1 + cleaned_labels[gt_region_i[0]: gt_region_i[1] + 1]).mean()  # version 1
        # w_i = np.log(1 + cleaned_labels[gt_region_i[0]: gt_region_i[1] + 1].mean())  # version 2
        weights.append(w_i)

    coverage_list, redundancy_list = [], []
    for threshold in np.arange(0, 1.01, 0.05):
        pred_regions = extract_hit_regions(cleaned_predicts, threshold=threshold)

        # 2. compute normalized coverage based on different threshold
        coverage = 0
        for i, gt_region_i in enumerate(gt_regions):
            # check if there exist a predicted region that pass the overlap threshold (tau)
            for pred_region_j in pred_regions:
                intersection = set(range(gt_region_i[0], gt_region_i[1] + 1)) & \
                               set(range(pred_region_j[0], pred_region_j[1] + 1))
                intersection_size = len(intersection)
                overlap_ratio = intersection_size / (gt_region_i[1] - gt_region_i[0] + 1)

                if tau > 0:
                    if overlap_ratio > tau:
                        coverage += weights[i] / sum(weights)
                        break
                else:
                    coverage += overlap_ratio * weights[i] / sum(weights)

        coverage_list.append(coverage)

        # 3. compute normalized redundancy based on different threshold
        n_res = 0
        for j, pred_region_j in enumerate(pred_regions):
            n_res += (pred_region_j[1] - pred_region_j[0] + 1)

        redundancy = n_res / len(cleaned_predicts)
        redundancy_list.append(redundancy)

    return coverage_list, redundancy_list
