import re
import torch
import numpy as np


def canonicalize_mid(mid):
    # filter out invalid mids
    if mid is None or not isinstance(mid, str):
        return ''
    if 'or' in mid:
        return ''
    if 'BoLA' in mid:  # cattle mids
        return ''
    if 'mutant' in mid:
        return ''

    mid = mid.replace('*', '').replace(':', '')
    if re.match('HLA-(.*)', mid):
        mid = re.match('HLA-(.*)', mid).group(1)

    if len(mid) < 8:  # incomplete information (e.g., DBR1)
        return ''

    if re.match('.*D[A-Z]{2}[0-9]+(-|/|_)D.*', mid):
        sep = re.match('.*D[A-Z]{2}[0-9]+(-|/|_)D.*', mid).group(1)
        mid_tokens = mid.split(sep)
    elif re.match('DRB.*', mid):
        mid = mid.replace('_', '')
        mid_tokens = [mid]
    else:
        return ''

    mid_tokens = sorted(mid_tokens)  # move A chain to the front
    mid = '-'.join(mid_tokens)
    if 'DRB' in mid and len(mid.split('-')) == 1:
        mid = 'DRA0101-' + mid
    return mid


def normalize_ic50(ic50: float) -> float:
    return 1 - np.log10(min(ic50, 50000)) / np.log10(50000)


def get_negative_pair_inds(batch_size, rand_k=0):
    indices = torch.arange(batch_size)
    index_pairs = torch.cartesian_prod(indices, indices)
    negative_pairs = index_pairs[index_pairs[:, 0] != index_pairs[:, 1]]
    if rand_k > 0:
        negative_pairs = negative_pairs[torch.randperm(negative_pairs.size(0))[:rand_k]]
    return negative_pairs


def normalize_subsequence(arr):
    arr = np.array(arr, dtype=float)
    result = arr.copy()

    start = None
    for i, val in enumerate(arr):
        if val != 0:
            if start is None:
                start = i
        else:
            if start is not None:
                end = i
                subseq = arr[start:end]
                if np.min(subseq) == np.max(subseq):
                    result[start:end] = 1.0
                else:
                    result[start:end] = (subseq - np.min(subseq)) / (np.max(subseq) - np.min(subseq))
                start = None

    # Handle trailing subsequence
    if start is not None:
        subseq = arr[start:]
        if np.min(subseq) == np.max(subseq):
            result[start:] = 1.0
        else:
            result[start:] = (subseq - np.min(subseq)) / (np.max(subseq) - np.min(subseq))

    return result

