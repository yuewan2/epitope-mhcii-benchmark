import json
from tqdm import tqdm
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple


def merge_intervals(intervals, tolerance=2):
    if not intervals:
        return []

    intervals = [inter for inter in intervals if len(inter)]
    if not intervals:
        return []

    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for current in intervals[1:]:
        last = merged[-1]
        if current[0] + tolerance <= last[1]:
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)

    return merged


def truncate(args: Tuple[str, str, List[Tuple]],
             truncate_window: int = 1000,
             truncate_padding: int = 0,
             cache: Dict = None,):
    """
    Randomly truncate the full sequence (antigen) into a subsequence with the given window size. The intervals,
    along with the padding around the intervals, are guaranteed to be excluded from the cut.
    :param args: a tuple of (full_seq: sequence to be truncated,
    intervals: list of (start_pos, end_pos) tuples to be excluded from the cut)
    :param truncate_window: window size
    :param truncate_padding: padding size
    :param cache: a dictionary of cached start_inds_labels
    :return: truncated sequence and the intervals that are covered in the truncated sequence
    """
    seq_id, full_seq, intervals = args

    if truncate_window >= len(full_seq):
        return (0, len(full_seq)-1), (seq_id, None)

    if cache is not None:
        start_inds_labels = cache
    else:
        if not intervals:
            start_inds_labels = {'positive': set(), 'negative': set(range(len(full_seq) - truncate_window))}
        else:
            raw_merged_intervals = merge_intervals(intervals)
            merged_intervals = []
            for start_pos, end_pos in raw_merged_intervals:
                if end_pos - start_pos + 2 * truncate_padding < truncate_window:  # some merged_interval is too large
                    merged_intervals.append((start_pos, end_pos))

            # if exist intervals that need to be protected
            if merged_intervals:
                start_inds_labels = defaultdict(set)
                for start_pos, end_pos in merged_intervals:
                    assert end_pos - start_pos + 2 * truncate_padding < truncate_window

                    # Condition #1: fully cover the interval
                    condition_1_inds = list(range(
                        max(0, end_pos + truncate_padding - truncate_window + 1),
                        min(len(full_seq) - truncate_window, start_pos + truncate_padding)
                    ))
                    start_inds_labels['positive'].update(condition_1_inds)

                    # Condition #2: cover no interval
                    condition_2_inds = list(range(0, start_pos - truncate_padding - truncate_window)) + \
                                       list(range(end_pos + truncate_padding + 1, len(full_seq) - truncate_window))
                    start_inds_labels['negative'].update(condition_2_inds)
            else:  # all interval ranges are larger than truncate_window
                start_inds_labels = {'positive': set(), 'negative': set(range(len(full_seq) - truncate_window))}

    # balance sampling of positive and negative truncated samples
    if np.random.rand() > 0.5 and len(start_inds_labels['positive']) > 0:
        r_idx = np.random.randint(len(start_inds_labels['positive']))
        random_start_idx = list(start_inds_labels['positive'])[r_idx]
    elif len(start_inds_labels['negative']) > 0:
        r_idx = np.random.randint(len(start_inds_labels['negative']))
        random_start_idx = list(start_inds_labels['negative'])[r_idx]
    else:
        random_start_idx = np.random.randint(0, len(full_seq) - truncate_window)

    return (random_start_idx, random_start_idx + truncate_window - 1), (seq_id, start_inds_labels)


def build_augmentation(annot_list: List[Dict],
                       pid2pseq: Dict,
                       aid2aseq: Dict,
                       verbose: bool = False):
    """
    Build augmentation for the given annotation list.
    :param annot_list: the annotation list loaded from {splits}.json file
    :param pid2pseq: the mapping from pid to pseq
    :param aid2aseq: the mapping from aid to aseq
    :param verbose: whether to show progress bar
    :return: a new annotation list with augmented samples
    """
    if verbose:
        pbar = tqdm(annot_list)
    else:
        pbar = annot_list

    unique_seqs = set()
    augmentation = set()
    for annot in pbar:
        if annot['aid'] is not None:
            label = annot['label']
            if not label:  # only perform augmentation if original label is positive
                continue
            aseq = aid2aseq[annot['aid']]
            pseq = pid2pseq[annot['pid']]
            start_pos, end_pos = annot['alignment']
            if pseq != aseq[start_pos: end_pos + 1]:  # has mutation
                aug_seq = aseq[start_pos: end_pos + 1]
                unique_seqs.add(aug_seq)
                augmentation.add((aug_seq, annot['mid_a'], annot['mid_b'], True))

            # expand 1 more neighboring aa as positive augmentation
            if start_pos > 0 or end_pos < len(aseq) - 1:
                aug_seq = aseq[max(start_pos - 1, 0): min(end_pos + 2, len(aseq))]
                assert aug_seq
                unique_seqs.add(aug_seq)
                augmentation.add((aug_seq, annot['mid_a'], annot['mid_b'], True))

            # left neighboring sequence with no overlap aa as negative augmentation
            if start_pos >= len(pseq):
                aug_seq = aseq[start_pos - len(pseq): start_pos]
                assert aug_seq
                unique_seqs.add(aug_seq)
                augmentation.add((aug_seq, annot['mid_a'], annot['mid_b'], False))

            # right neighboring sequence with no overlap aa as negative augmentation
            if end_pos <= len(aseq) - len(pseq):
                aug_seq = aseq[end_pos + 1: end_pos + len(pseq) + 1]
                assert aug_seq
                unique_seqs.add(aug_seq)
                augmentation.add((aug_seq, annot['mid_a'], annot['mid_b'], False))

    # assign new pid to augmented sequences
    unique_seqs = sorted(unique_seqs)
    aug_pseq2pid = {seq: f'Aug_{i}_A' for i, seq in enumerate(unique_seqs)}

    # build augmented annotation list
    augmented_annot_list = []
    for aug_pseq, mid_a, mid_b, aug_label in augmentation:
        augmented_annot_list.append({
            'pid': aug_pseq2pid[aug_pseq],
            'mid_a': mid_a,
            'mid_b': mid_b,
            'aid': None,
            'alignment': None,
            'label': aug_label
        })

    return augmented_annot_list
