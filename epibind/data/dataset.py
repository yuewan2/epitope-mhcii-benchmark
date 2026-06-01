import os
import gc
import json
import h5py
import lmdb, zlib
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import SeqIO
import multiprocessing
from functools import partial
from collections import defaultdict, Counter
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from epibind.data.featurizer import seq_feature, ESM2Featurizer
from epibind.utils.data import merge_intervals, truncate


class EpitopeDataset(Dataset):
    def __init__(self,
                 splits: str,
                 data_dir: str,
                 esm_dir: str = '',
                 scope: str = 'peptide',
                 task: str = 'joint',
                 aux_task: str = None,
                 load_seqfeat: bool = False,
                 load_esm: bool = False,
                 load_structure: bool = False,
                 structure_input_type: str = None,
                 augment: bool = False,
                 truncate_window: int = 0,
                 truncate_padding: int = 0,
                 single_hit: bool = False,
                 core_length: int = 9,
                 min_core_score: float = 0.3,):

        """
        Epitope Binding Dataset, supporting multiple tasks.
        :param splits: data splits in ['train', 'validation', 'test']
        :param data_dir: data directory
        :param esm_dir: directory of ESM embeddings
        :param scope: scope of the dataset in ['peptide', 'antigen']
        :param task: task in ['ba', 'el', 'joint']
        :param aux_task: auxiliary tasks in ['', 'align', 'core', 'joint']
        :param load_seqfeat: whether to load sequence features
        :param load_esm: whether to load ESM embeddings
        :param load_structure: whether to load structure features
        :param augment: whether to add augmentation for peptide binding task
        :param (antigen) truncate_window: whether to truncate the sequence for efficient training
        :param (antigen) truncate_padding: padding size for truncation around the internals
        :param (antigen) single_hit: whether to use single hit/interval for training antigen-MHCII task
        :param (peptide) core_length: length of identified peptide core (aligned with MoDec)
        :param (peptide) min_core_score: minimum score of peptide core to be considered
        """

        assert splits in ['train', 'val', 'test'], f"Invalid splits: {splits}"
        assert task in ['ba', 'el', 'joint'], f"Invalid task: {task}"
        assert aux_task in [None, 'align', 'core', 'joint'], f"Invalid aux_task: {aux_task}"

        if load_esm:
            assert esm_dir != ''
            assert os.path.exists(esm_dir), f"Invalid esm_dir: {esm_dir}"

        assert scope in ['antigen', 'peptide']
        if scope == 'antigen':
            assert task in ['el'], f"Task {task} not supported for antigen inputs"

        self.data_dir = Path(data_dir)
        self.esm_dir = Path(esm_dir)
        self.scope = scope
        self.task = task
        self.aux_task = aux_task
        self.splits = splits
        self.load_esm = load_esm
        self.load_seqfeat = load_seqfeat
        self.load_structure = load_structure
        self.structure_input_type = structure_input_type
        self.augment = augment  # for peptide-MHCII el task
        self.core_length = core_length
        self.min_core_score = min_core_score
        self.truncate_window = truncate_window
        self.truncate_padding = truncate_padding
        self.single_hit = single_hit  # whether to use single hit for binding affinity task

        # Build main data list
        if self.task == 'ba':
            with open(self.data_dir / 'binding_affinity' / f'{self.splits}.json', 'r') as f:
                self.dataset = json.load(f)
        elif self.task == 'el':
            with open(self.data_dir / 'eluted_ligand' / f'{self.splits}.json', 'r') as f:
                self.dataset = json.load(f)
        else:
            with open(self.data_dir / 'binding_affinity' / f'{self.splits}.json', 'r') as f:
                ba_dataset = json.load(f)
            with open(self.data_dir / 'eluted_ligand' / f'{self.splits}.json', 'r') as f:
                el_dataset = json.load(f)

            joint_annotation = {}
            for t_i, dataset in enumerate([ba_dataset, el_dataset]):
                for annot in dataset:
                    pseq = annot['pseq']
                    mid = annot['mid']
                    antigen_info = [tuple(a) for a in annot['antigen']]
                    key = (pseq, mid)
                    if key not in joint_annotation:
                        joint_annotation[key] = {'antigen': set(antigen_info)}
                    else:
                        joint_annotation[key]['antigen'].update(antigen_info)
                    if 'label' in annot:
                        joint_annotation[key]['label'] = annot['label']
                    elif 'score' in annot:
                        if 'score' not in joint_annotation[key]:  # binding affinity can have multiple values
                            joint_annotation[key]['score'] = [annot['score']]
                        else:
                            joint_annotation[key]['score'].append(annot['score'])

            self.dataset = []
            for key in joint_annotation:
                annot = {
                    'pseq': key[0],
                    'mid': key[1],
                    'label': joint_annotation[key].get('label', -1),
                    'score': joint_annotation[key].get('score', [-1]),
                    'antigen': list(joint_annotation[key]['antigen'])
                }
                self.dataset.append(annot)

        # Data preparation
        ## Antigen-level data preparing
        self.aid2aseq = {}
        if self.scope == 'antigen':
            self.aid2aseq = {}
            for record in SeqIO.parse(self.data_dir / 'fasta' / 'antigen.fasta', "fasta"):
                assert record.id not in self.aid2aseq
                self.aid2aseq[record.id] = str(record.seq)

            key2hit_windows = defaultdict(set)
            for annot in self.dataset:
                if annot['label'] == 1:
                    for aid, start_pos, end_pos in annot['antigen']:
                        key2hit_windows[(aid, annot['mid'])].add((int(start_pos), int(end_pos)))

            dataset = []
            for aid, mid in key2hit_windows:
                dataset.append({'aid': aid, 'mid': mid, 'hit_windows': sorted(key2hit_windows[(aid, mid)])})
            self.dataset = dataset

            # Precompute the available index for antigen truncation (try not be cut over existing peptides)
            self.cached_truncated_inds = {}
            if self.truncate_window > 0:
                tasks = [
                    (annot['aid'], self.aid2aseq[annot['aid']], [inter for inter in annot['hit_windows'] if len(inter)])
                    for annot in self.dataset
                ]
                n_proc = multiprocessing.cpu_count()
                func = partial(truncate, truncate_window=self.truncate_window, truncate_padding=self.truncate_padding)
                with multiprocessing.Pool(n_proc) as pool:
                    for results in tqdm(pool.imap_unordered(func, tasks), total=len(tasks)):
                        _, (seq_id, start_inds_labels) = results
                        self.cached_truncated_inds[seq_id] = start_inds_labels

        ## Peptide-level data preparing
        else:
            # Extract unique keys
            unique_keys = set()
            for annot in self.dataset:
                unique_keys.add((annot['pseq'], annot['mid']))

            # Build auxiliary data dictionary
            if aux_task == 'align':
                raise NotImplementedError
            elif aux_task == 'core':
                self.key2core = {}
                for mhcii_file in os.listdir(self.data_dir / 'motif'):
                    mid = mhcii_file.split("_")[0]
                    if os.path.isdir(self.data_dir / 'motif' / mhcii_file):
                        for file in os.listdir(self.data_dir / 'motif' / mhcii_file):
                            if 'bestPepResp' in file:
                                result_data = pd.read_csv(self.data_dir / 'motif' / mhcii_file / file, sep='\t')
                                for i in range(len(result_data)):
                                    instance = result_data.iloc[i]
                                    pseq = instance['Peptide']
                                    cores_info = [(instance['Core_1st'], instance['resp_1st'])]
                                    if instance['Core_1st'] != instance['Core_2nd'] and instance['resp_2nd'] > self.min_core_score:
                                        cores_info.append((instance['Core_2nd'], instance['resp_2nd']))
                                    if (pseq, mid) in unique_keys:
                                        self.key2core[(pseq, mid)] = cores_info
            elif aux_task == 'joint':
                raise NotImplementedError

            # Build data augmentation (eluted data only)
            # if validation, expand the data with negative augmentation off-the-shelf
            # if training, augmentation is sampled on-the-fly if `augmented` is True
            self.key2pos_aug, self.key2neg_aug = {}, {}
            if self.task in ['el', 'joint'] and self.splits == 'val':
                with open(self.data_dir / 'eluted_ligand' / 'augmentation' / f'{self.splits}_key2pos_aug.pk', 'rb') as f:
                    key2pos_aug = pickle.load(f)
                with open(self.data_dir / 'eluted_ligand' / 'augmentation' / f'{self.splits}_key2neg_aug.pk', 'rb') as f:
                    key2neg_aug = pickle.load(f)

                expanded_dataset = []
                for annot in self.dataset:
                    expanded_dataset.append(annot)
                    pseq, mid = annot['pseq'], annot['mid']
                    key = (pseq, mid)

                    for pseq_aug in key2pos_aug.get(key, []):
                        new_annot = annot.copy()
                        new_annot['pseq'] = pseq_aug
                        new_annot['label'] = 1
                        new_annot['augmented'] = True
                        expanded_dataset.append(new_annot)

                    for pseq_aug in key2neg_aug.get(key, []):
                        new_annot = annot.copy()
                        new_annot['pseq'] = pseq_aug
                        new_annot['label'] = 0
                        new_annot['augmented'] = True
                        expanded_dataset.append(new_annot)

                self.dataset = expanded_dataset

            elif self.task in ['el', 'joint'] and self.augment:
                with open(self.data_dir / 'eluted_ligand' / 'augmentation' / f'{self.splits}_key2pos_aug.pk', 'rb') as f:
                    self.key2pos_aug = pickle.load(f)
                with open(self.data_dir / 'eluted_ligand' / 'augmentation' / f'{self.splits}_key2neg_aug.pk', 'rb') as f:
                    self.key2neg_aug = pickle.load(f)

        # Load MHCII sequence dictionary
        self.mid2mseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'mhcii.fasta', "fasta"):
            assert record.id not in self.mid2mseq
            self.mid2mseq[record.id] = str(record.seq)

        self.antigen_env = None
        self.peptide_env = None
        self.peptide_aug_env = None
        self.mhcii_env = None

    def _lazy_init_env(self):
        if self.scope == 'peptide':
            if self.peptide_env is None:
                self.peptide_env = lmdb.open(
                    str(self.esm_dir / 'peptide.lmdb'),
                    readonly=True,
                    lock=False,
                    readahead=False,  # better for random access
                    meminit=False
                )

            if self.peptide_aug_env is None and (self.augment or self.splits == 'val'):
                self.peptide_aug_env = lmdb.open(
                    str(self.esm_dir / 'peptide_aug.lmdb'),
                    readonly=True,
                    lock=False,
                    readahead=False,  # better for random access
                    meminit=False
                )
        else:
            if self.antigen_env is None:
                self.antigen_env = lmdb.open(
                    str(self.esm_dir / 'antigen.lmdb'),
                    readonly=True,
                    lock=False,
                    readahead=False,  # better for random access
                    meminit=False
                )

        if self.mhcii_env is None:
            self.mhcii_env = lmdb.open(
                str(self.esm_dir / 'mhcii.lmdb'),
                readonly=True,
                lock=False,
                readahead=False,  # better for random access
                meminit=False
            )
            
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if self.load_esm:
            self._lazy_init_env()

        annot = self.dataset[idx]
        output = {}

        # mhcii inputs
        mid_a, mid_b = annot['mid'].split('-')
        output['seq_ma'] = self.mid2mseq[mid_a]
        output['seq_mb'] = self.mid2mseq[mid_b]

        if self.load_seqfeat:
            output['feat_ma'] = seq_feature(output['seq_ma'])
            output['feat_mb'] = seq_feature(output['seq_mb'])

        if self.load_esm:
            with self.mhcii_env.begin() as txn:
                buf = txn.get(mid_a.encode("utf-8"))
                output['esm_ma'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)
                buf = txn.get(mid_b.encode("utf-8"))
                output['esm_mb'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

        if self.load_structure:
            if self.structure_input_type == 'token':
                structure_info = np.load(self.data_dir / f'./structure/{annot["mid"].lower()}.npy')
                structure_info = [int(i) for i in structure_info]
                output['struct_m'] = structure_info
            elif self.structure_input_type == 'geometry':
                pass
            else:
                raise NotImplementedError

        # peptide / antigen inputs
        is_augmented = False
        truncated_window = None

        if self.scope == 'peptide':
            pseq = annot['pseq']
            label = annot.get('label', -1)
            score = float(np.random.choice(annot.get('score', [-1.0])) if self.task == 'joint' else annot.get('score', -1.0))

            if self.splits == 'train' and self.augment and label == 1:
                key = (annot['pseq'], annot['mid'])
                if np.random.rand() < 0.5 and key in self.key2neg_aug:
                    pseq = np.random.choice(list(self.key2neg_aug[key]))
                    is_augmented = True
                    label = 0
                elif key in self.key2pos_aug:
                    pseq = np.random.choice(list(self.key2pos_aug[key]))
                    is_augmented = True
            elif 'augmented' in annot:
                is_augmented = True

            # annotation
            annotation = [
                int(label),
                float(score)
            ]

            if self.aux_task == 'core':
                core_candidates = [pseq[i:i + self.core_length] for i in range(len(pseq) - self.core_length + 1)]
                core_info = self.key2core.get((annot['pseq'], annot['mid']), [])
                normalized_score = np.array([info[1] for info in core_info]) / sum([info[1] for info in core_info])
                core_labels = torch.zeros(len(core_candidates), dtype=float)

                for i in range(len(core_info)):
                    core = core_info[i][0]
                    if core in core_candidates:
                        indices = [j for j, core_cand in enumerate(core_candidates) if core_cand == core]
                        for index in indices:
                            core_labels[index] = normalized_score[i]

                annotation.append(core_labels)

            output['annotation'] = annotation
            output['seq_p'] = pseq
            output['mid'] = annot['mid']

        else:
            aid = annot['aid']
            aseq = self.aid2aseq[aid]
            intervals = [inter for inter in annot['hit_windows'] if len(inter)]
            label = torch.zeros(len(aseq), dtype=float)

            if self.truncate_window > 0 and self.splits == 'train':
                # the truncated interval is needed for single task training
                cache = self.cached_truncated_inds[annot['aid']]
                truncated_window, _ = truncate((annot['aid'], aseq, intervals),
                                               truncate_window=self.truncate_window,
                                               truncate_padding=self.truncate_padding,
                                               cache=cache)

                # randomized truncation (hard-coded)
                # self.truncate_window = np.random.choice([64, 128, 256, 512, 768, 1024])
                # truncated_window, _ = truncate((annot['aid'], aseq, intervals),
                #                                truncate_window=self.truncate_window,
                #                                truncate_padding=self.truncate_padding)

                truncated_intervals = []
                if self.single_hit and self.splits == 'train':
                    for start_pos, end_pos in intervals:
                        if max(start_pos, truncated_window[0]) < min(end_pos, truncated_window[1]):
                            truncated_intervals.append((max(start_pos, truncated_window[0]),
                                                        min(end_pos, truncated_window[1])))
                    intervals = truncated_intervals

            if self.single_hit and self.splits == 'train' and len(intervals):
                start_pos, end_pos = intervals[np.random.randint(len(intervals))]
                label[start_pos:end_pos + 1] = 1

            elif len(intervals):
                for start_pos, end_pos in intervals:
                    label[start_pos: end_pos + 1] = 1

            if truncated_window is not None:
                aseq = aseq[truncated_window[0]: truncated_window[1] + 1]
                label = label[truncated_window[0]: truncated_window[1] + 1]

            output['seq_p'] = aseq
            output['annotation'] = [label]
            output['mid'] = annot['mid']
            output['aid'] = annot['aid']

        if self.load_seqfeat:
            output['feat_p'] = seq_feature(output['seq_p'])

        if self.load_esm:
            if self.scope == 'peptide':
                key = output['seq_p']
                if is_augmented:
                    with self.peptide_aug_env.begin() as txn:
                        buf = txn.get(key.encode("utf-8"))
                        output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)
                else:
                    with self.peptide_env.begin() as txn:
                        buf = txn.get(key.encode("utf-8"))
                        output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)
            else:
                key = annot['aid']
                with self.antigen_env.begin() as txn:
                    buf = txn.get(key.encode("utf-8"))
                    esm_p = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

                if truncated_window is not None:
                    esm_p = esm_p[truncated_window[0]: truncated_window[1] + 1]

                output['esm_p'] = esm_p

        return output


def collate_fn(batch):
    num_labels = len(batch[0]['annotation'])
    labels_dict = {}
    seq_len = torch.LongTensor([len(batch[i]['seq_p']) for i in range(len(batch))])

    for i in range(num_labels):
        if isinstance(batch[0]['annotation'][i], int):  # eluted ligand labels
            labels_i = torch.LongTensor([item['annotation'][i] for item in batch])
            label_name = 'el'
        elif isinstance(batch[0]['annotation'][i], float):  # binding affinity labels
            labels_i = torch.FloatTensor([item['annotation'][i] for item in batch])
            label_name = 'ba'
        elif isinstance(batch[0]['annotation'][i], torch.Tensor):  # core labels / antigen labels
            labels_i = [item['annotation'][i] for item in batch]
            labels_i = pad_sequence(labels_i, batch_first=True, padding_value=-1)
            label_name = 'core'
        else:
            # print(i, batch[0]['annotation'][i], type(batch[0]['annotation'][i]))
            raise NotImplementedError
        labels_dict[label_name] = labels_i

    # pad sequences for peptides / antigens
    feats = pad_sequence([torch.tensor(item['feat_p']) for item in batch], batch_first=True)
    feats = torch.concat([torch.zeros((feats.size(0), 1, feats.size(2))), feats], dim=1)
    padding_mask = (feats != 0).any(dim=-1)
    padding_mask[:, 0] = 1

    esms = None
    if 'esm_p' in batch[0]:
        esms = pad_sequence([torch.tensor(item['esm_p']) for item in batch], batch_first=True)
        esms = torch.concat([torch.zeros((esms.size(0), 1, esms.size(2))), esms], dim=1)
        esms = esms.float()

    # pad sequences for mhcii (A+B chains)
    m_feats_list = [torch.tensor(
        np.concatenate([item['feat_ma'], np.zeros((1, 33)), item['feat_mb']])
    ) for item in batch]
    m_feats = pad_sequence(m_feats_list, batch_first=True)
    m_feats = torch.concat([torch.zeros((m_feats.size(0), 1, m_feats.size(2))), m_feats], dim=1)

    m_padding_mask = torch.zeros((len(batch), m_feats.size(1))).bool()
    m_special_tokens = torch.zeros((len(batch), m_feats.size(1))).long()
    m_special_tokens[:, 0] = 1  # 0: padding, 1: cls, 2: sep
    for i, item in enumerate(batch):
        m_padding_mask[i, :len(item['seq_ma']) + len(item['seq_mb']) + 2] = 1
        m_special_tokens[i, len(item['seq_ma']) + 1] = 2

    m_esms = None
    if 'esm_ma' in batch[0]:
        m_esms_list = [torch.tensor(
            np.concatenate([item['esm_ma'], np.zeros((1, 1280)), item['esm_mb']])
        ) for item in batch]
        m_esms = pad_sequence(m_esms_list, batch_first=True)
        m_esms = torch.concat([torch.zeros((m_esms.size(0), 1, m_esms.size(2))), m_esms], dim=1)
        m_esms = m_esms.float()

    m_structs = None
    if 'struct_m' in batch[0]:
        if isinstance(batch[0]['struct_m'], list):
            m_max_len = max(
                [len(item['seq_ma']) + len(item['seq_mb']) for item in batch]) + 2  # +1 for cls and separator
            m_structs = torch.zeros((len(batch), m_max_len)).long().fill_(2048)  # 2048: padding
            for i, item in enumerate(batch):
                anchor_pos = item['feat_ma'].shape[0]
                m_structs[i, 1:anchor_pos + 1] = torch.LongTensor(item['struct_m'][:anchor_pos])
                m_structs[i, anchor_pos + 2:len(item['struct_m']) + 2] = torch.LongTensor(item['struct_m'][anchor_pos:])
        else:
            raise NotImplementedError

    aids = [item['aid'] for item in batch] if 'aid' in batch[0] else None
    mids = [item['mid'] for item in batch] if 'mid' in batch[0] else None
    pseq = [item['seq_p'] for item in batch] if 'seq_p' in batch[0] else None

    return {'aid': aids,
            'mid': mids,
            'pseq': pseq,
            'seq_len': seq_len,
            'feat': feats.float(),
            'esm': esms,
            'padding_mask': ~padding_mask,
            'm_feat': m_feats.float(),
            'm_esm': m_esms,
            'm_padding_mask': ~m_padding_mask,
            'm_special_token': m_special_tokens,
            'm_struct': m_structs,
            'label': labels_dict}