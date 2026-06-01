import os
import gc
import json
import h5py
import lmdb, zlib
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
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
from epibind.data.utils import merge_intervals, truncate
from epibind.utils.misc import normalize_subsequence, canonicalize_mid, normalize_ic50


class EvalEpitopeBaseDataset(Dataset):
    def __init__(self,
                 pseq_list: List[str],
                 mid_list: List[str],
                 data_dir: str,
                 esm_dir: str = '',
                 load_seqfeat: bool = False,
                 load_esm: bool = False,
                 load_structure: bool = False,
                 structure_input_type: str = 'token',
                 device: str = 'cpu',
                 ):
        """
        (antigen-level only) Epitope Binding Dataset that takes fasta file.
        :param fasta_path: path to the fasta file
        :param data_path: path to the CSV file
        :param esm_dir: directory of ESM embeddings
        :param load_seqfeat: whether to load sequence features
        :param load_esm: whether to load ESM embeddings
        :param load_structure: whether to load structure features
        :param device: device of ESM2 featurizer
        """

        self.data_dir = Path(data_dir)
        self.esm_dir = Path(esm_dir)
        self.load_seqfeat = load_seqfeat
        self.load_esm = load_esm
        self.load_structure = load_structure
        self.structure_input_type = structure_input_type
        self.device = device

        # Load MHCII sequence dictionary
        self.mid2mseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'mhcii.fasta', "fasta"):
            assert record.id not in self.mid2mseq
            self.mid2mseq[record.id] = str(record.seq)

        # Build dataset from given list
        assert len(pseq_list) == len(mid_list), f"Length of pseq_list and mid_list must be equal."
        self.input_list = list(zip(pseq_list, mid_list))
        unique_peptides = [(pseq, pseq) for pseq in pseq_list]

        # 2. Precompute ESM2 embedding for peptides
        save_name = f'tmp.lmdb'
        save_path = self.esm_dir / save_name
        if self.load_esm and os.path.exists(save_path):
            os.system(f'rm -rf {save_path}')

        if self.load_esm:
            featurizer = ESM2Featurizer(device=device, batch_size=32, save_dir=self.esm_dir, save_method='lmdb')
            _ = featurizer.featurize(unique_peptides, save_name=save_name, verbose=True, return_device='cpu')

        self.peptide_env = None
        self.mhcii_env = None

    def _lazy_init_env(self):
        if self.peptide_env is None:
            name = 'tmp.lmdb'
            self.peptide_env = lmdb.open(
                str(self.esm_dir / name),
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
        return len(self.input_list)

    def __getitem__(self, idx):
        if self.load_esm:
            self._lazy_init_env()

        output = {}
        pseq, mid = self.input_list[idx]

        # peptide
        # output['aid'] = aid
        output['seq_p'] = pseq
        output['mid'] = mid

        if self.load_seqfeat:
            output['feat_p'] = seq_feature(output['seq_p'])

        if self.load_esm:
            with self.peptide_env.begin() as txn:
                buf = txn.get(pseq.encode("utf-8"))
                output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

        # mhcii
        mid_a, mid_b = mid.split('-')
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
                structure_info = np.load(self.data_dir / f'./structure/{mid.lower()}.npy')
                structure_info = [int(i) for i in structure_info]
                output['struct_m'] = structure_info
            elif self.structure_input_type == 'geometry':
                pass
            else:
                raise NotImplementedError

        return output


class EvalEpitopeFastaDataset(Dataset):
    def __init__(self,
                 fasta_path: str,
                 data_dir: str,
                 esm_dir: str = '',
                 load_seqfeat: bool = False,
                 load_esm: bool = False,
                 load_structure: bool = False,
                 structure_input_type: str = 'token',
                 device: str = 'cpu',
                 ):
        """
        (antigen-level only) Epitope Binding Dataset that takes fasta file.
        :param fasta_path: path to the fasta file
        :param data_path: path to the CSV file
        :param esm_dir: directory of ESM embeddings
        :param load_seqfeat: whether to load sequence features
        :param load_esm: whether to load ESM embeddings
        :param load_structure: whether to load structure features
        :param device: device of ESM2 featurizer
        """

        self.fasta_path = Path(fasta_path)
        self.data_dir = Path(data_dir)
        self.esm_dir = Path(esm_dir)
        self.load_seqfeat = load_seqfeat
        self.load_esm = load_esm
        self.load_structure = load_structure
        self.structure_input_type = structure_input_type
        self.device = device

        # Load MHCII sequence dictionary
        self.mid2mseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'mhcii.fasta', "fasta"):
            assert record.id not in self.mid2mseq
            self.mid2mseq[record.id] = str(record.seq)

        # Build dataset from fasta file
        assert os.path.exists(fasta_path), f"Invalid fasta_path: {fasta_path}"
        self.input_list = set()
        unique_peptides = set()
        for record in SeqIO.parse(fasta_path, "fasta"):
            aseq = str(record.seq)
            pos_pseq, raw_mid, aid = record.description.split(' ')
            mid = canonicalize_mid(raw_mid)
            for sub_mid in mid.split('-'):
                if sub_mid not in self.mid2mseq:
                    print(f"Warning: MHCII sequence {sub_mid} not found in mhcii.fasta, skipping this entry.")
                    continue

            # Extracting all peptide candidates from the antigen sequence
            pseq_candidates = [aseq[i:i + len(pos_pseq)] for i in range(0, len(aseq) - len(pos_pseq) + 1, 1)]
            for pseq in pseq_candidates:
                self.input_list.add((pseq, mid))
                unique_peptides.add(pseq)

        self.input_list = sorted(self.input_list)

        # 2. Precompute ESM2 embedding for peptides
        fasta_name = self.fasta_path.name.split('.')[0]
        save_name = f'test_{fasta_name}.lmdb'
        save_path = self.esm_dir / save_name
        unique_peptides = [(s, s) for s in sorted(unique_peptides)]
        if self.load_esm and not os.path.exists(save_path):
            featurizer = ESM2Featurizer(device=device, batch_size=32, save_dir=self.esm_dir, save_method='lmdb')
            _ = featurizer.featurize(unique_peptides, save_name=save_name, verbose=True, return_device='cpu')

        self.peptide_env = None
        self.mhcii_env = None

    def _lazy_init_env(self):
        if self.peptide_env is None:
            fasta_name = self.fasta_path.name.split('.')[0]
            name = f'test_{fasta_name}.lmdb'
            self.peptide_env = lmdb.open(
                str(self.esm_dir / name),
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
        return len(self.input_list)

    def __getitem__(self, idx):
        if self.load_esm:
            self._lazy_init_env()

        output = {}
        pseq, mid = self.input_list[idx]

        # peptide
        # output['aid'] = aid
        output['seq_p'] = pseq
        output['mid'] = mid

        if self.load_seqfeat:
            output['feat_p'] = seq_feature(output['seq_p'])

        if self.load_esm:
            with self.peptide_env.begin() as txn:
                buf = txn.get(pseq.encode("utf-8"))
                output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

        # mhcii
        mid_a, mid_b = mid.split('-')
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
                structure_info = np.load(self.data_dir / f'./structure/{mid.lower()}.npy')
                structure_info = [int(i) for i in structure_info]
                output['struct_m'] = structure_info
            elif self.structure_input_type == 'geometry':
                pass
            else:
                raise NotImplementedError

        return output


class EvalEpitopeCsvDataset(Dataset):
    def __init__(self,
                 csv_path: str,
                 epitope_name: str,
                 mhcii_name: str,
                 data_dir: str,
                 label_name: str = '',
                 esm_dir: str = '',
                 load_seqfeat: bool = False,
                 load_esm: bool = False,
                 load_structure: bool = False,
                 device: str = 'cpu',
                 ):
        """
        (peptide-level only) Epitope Binding Dataset that takes CSV file.
        :param data_path: path to the CSV file
        :param epitope_name: column name for peptide sequences
        :param mhcii_name: column name for MHCII sequences
        :param label_name: column name for labels
        :param esm_dir: directory of ESM embeddings
        :param load_seqfeat: whether to load sequence features
        :param load_esm: whether to load ESM embeddings
        :param load_structure: whether to load structure features
        :param device: device of ESM2 featurizer
        """

        self.csv_path = Path(csv_path)
        self.data_dir = Path(data_dir)
        self.esm_dir = Path(esm_dir)
        self.load_seqfeat = load_seqfeat
        self.load_esm = load_esm
        self.load_structure = load_structure
        self.device = device

        # Load MHCII sequence dictionary
        self.mid2mseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'mhcii.fasta', "fasta"):
            assert record.id not in self.mid2mseq
            self.mid2mseq[record.id] = str(record.seq)

        assert os.path.exists(csv_path), f"Invalid csv_path: {csv_path}"
        csv = pd.read_csv(csv_path)
        mids = csv[mhcii_name].to_list()
        for mid in mids:
            if len(mid.split('-')) != 2:
                print(f"Warning: MHCII sequence {mid} is not in the format 'A-B', skipping this entry.")
            for sub_mid in mid.split('-'):
                if sub_mid not in self.mid2mseq:
                    print(f"Warning: MHCII sequence {sub_mid} not found in mhcii.fasta, skipping this entry.")

        # 1. Build dataset from csv file
        pseqs = csv[epitope_name].to_list()
        if not label_name:
            labels = [1] * len(pseqs)
        else:
            labels = csv[label_name].to_list()

        self.dataset = []
        for i, pseq in enumerate(pseqs):
            annot = {'pseq': pseqs[i], 'mid': mids[i], 'label': labels[i]}
            self.dataset.append(annot)

        # 2. Precompute ESM2 embedding for peptides
        csv_name = self.csv_path.name.split('.csv')[0]
        save_name = f'test_{csv_name}.lmdb'
        save_path = self.esm_dir / save_name
        unique_peptides = [(s, s) for s in sorted(set(pseqs))]
        if self.load_esm and not os.path.exists(save_path):
            featurizer = ESM2Featurizer(device=device, batch_size=32, save_dir=self.esm_dir, save_method='lmdb')
            _ = featurizer.featurize(unique_peptides, save_name=save_name, verbose=True, return_device='cpu')

        self.peptide_env = None
        self.mhcii_env = None

    def _lazy_init_env(self):
        if self.peptide_env is None:
            csv_name = self.csv_path.name.split('.csv')[0]
            name = f'test_{csv_name}.lmdb'
            self.peptide_env = lmdb.open(
                str(self.esm_dir / name),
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

        output = {}
        annot = self.dataset[idx]

        # peptide
        pseq = annot['pseq']
        output['seq_p'] = pseq
        output['mid'] = annot['mid']
        output['label'] = annot['label']

        if self.load_seqfeat:
            output['feat_p'] = seq_feature(output['seq_p'])

        if self.load_esm:
            with self.peptide_env.begin() as txn:
                buf = txn.get(pseq.encode("utf-8"))
                output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

        # mhcii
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

        return output


class EvalEpitopeDataset(Dataset):
    def __init__(self,
                 splits: str,
                 data_dir: str,
                 esm_dir: str = '',
                 task: str = 'joint',
                 aux_task: str = None,
                 load_seqfeat: bool = False,
                 load_esm: bool = False,
                 load_structure: bool = False,
                 structure_input_type: str = 'token',
                 diff_nontest_labels: bool = False,
                 eval_mode: int = 0,
                 peptide_window_size: int = 15,
                 peptide_stride: int = 3,
                 antigen_max_length: int = 1000,
                 device: str = 'cpu', ):

        """
        Epitope Binding Dataset, supporting multiple tasks.
        :param splits: data splits in ['train', 'validation', 'test']
        :param data_dir: data directory
        :param esm_dir: directory of ESM embeddings
        :param task: task in ['ba', 'el', 'joint']
        :param aux_task: auxiliary tasks in ['', 'align', 'core', 'joint']
        :param load_seqfeat: whether to load sequence features
        :param load_esm: whether to load ESM embeddings
        :param load_structure: whether to load structure features
        :param diff_nontest_labels: whether to differentiate training labels in the dataset (work for antigen-level
        evaluation where part of the antigen is seen during training).
        :param peptide_window_size: length of peptide window. If peptide_window_size = -1, then the window size is
        adaptively determined by the length of each positive peptide in antigen sequence (setting for computing FRANK).
        :param peptide_stride: stride of peptide window
        :param antigen_max_length: maximum length of antigen sequence
        :param antigen_eval_mode: evaluation mode for antigen-level evaluation.
            0: vanilla peptide-level evaluation (e.g., AUC)
            1: antigen-level per-epitope evaluation (e.g., FRANK, per-epitope AUC),
            2: antigen-level per-antigen evaluation (e.g., global score similarity for EL prediction)
        :param device: minimum score of peptide core to be considered
        """

        assert splits in ['val', 'test'], f"Invalid splits: {splits}"
        assert task in ['ba', 'el', 'joint'], f"Invalid task: {task}"
        assert aux_task in [None, 'align', 'core', 'joint'], f"Invalid aux_task: {aux_task}"
        assert eval_mode in [0, 1, 2], f"Invalid eval_mode: {antigen_eval_mode}"

        if load_esm:
            assert esm_dir != ''
            assert os.path.exists(esm_dir), f"Invalid esm_dir: {esm_dir}"

        if eval_mode == 0:
            diff_nontest_labels = False

        elif eval_mode == 1:
            peptide_window_size = -1
            peptide_stride = 1
            diff_nontest_labels = False

        self.data_dir = Path(data_dir)
        self.esm_dir = Path(esm_dir)
        self.task = task
        self.aux_task = aux_task
        self.splits = splits
        self.load_esm = load_esm
        self.load_structure = load_structure
        self.structure_input_type = structure_input_type
        self.load_seqfeat = load_seqfeat
        self.diff_nontest_labels = diff_nontest_labels
        self.peptide_window_size = peptide_window_size
        self.peptide_stride = peptide_stride
        self.antigen_max_length = antigen_max_length
        self.eval_mode = eval_mode
        self.device = device

        # Build main data list
        if self.task == 'ba':
            task_name = 'binding_affinity'
        else:
            task_name = 'eluted_ligand'

        with open(self.data_dir / task_name / f'{self.splits}.json', 'r') as f:
            dataset = json.load(f)

        train_dataset, val_dataset = [], []
        if self.diff_nontest_labels:
            with open(self.data_dir / task_name / 'train.json', 'r') as f:
                train_dataset = json.load(f)
            train_dataset = [annot for annot in train_dataset if len(annot['antigen'])]

            with open(self.data_dir / task_name / 'val.json', 'r') as f:
                val_dataset = json.load(f)
            val_dataset = [annot for annot in val_dataset if len(annot['antigen'])]

        # Load MHCII sequence dictionary
        self.mid2mseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'mhcii.fasta', "fasta"):
            assert record.id not in self.mid2mseq
            self.mid2mseq[record.id] = str(record.seq)

        # Load antigen sequence dictionary
        self.aid2aseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'antigen.fasta', "fasta"):
            assert record.id not in self.aid2aseq
            self.aid2aseq[record.id] = str(record.seq)

        # Build input_list and label_mapping based on `eval_mode`
        self.input_list = []
        self.label_mapping = {}
        unique_peptides = set()

        # 1. peptide-level evaluation (eval_mode == 0)
        if self.eval_mode == 0:
            for i, annot in enumerate(dataset):
                label = annot['score'] if self.task == 'ba' else annot['label']
                self.input_list.append({'pseq': annot['pseq'], 'mid': annot['mid'], 'aid': None})
                self.label_mapping[(annot['pseq'], annot['mid'])] = label
                unique_peptides.add((annot['pseq'], annot['pseq']))

        # 2. antigen-level evaluation (eval_mode == 1 or 2)
        else:
            # 2.1. Summarize peptide labels for each antigen-MHCII pair into `key2window_data`, where key is (aid, mid).
            key2window_data = defaultdict(set)
            unique_aids = set()
            for i, annot in enumerate(dataset):
                mid = annot['mid']
                for aid, start_pos, end_pos in annot['antigen']:
                    start_pos, end_pos = int(start_pos), int(end_pos)
                    label = annot['score'] if self.task == 'ba' else annot['label']
                    if len(self.aid2aseq[aid]) < self.antigen_max_length:
                        key2window_data[(aid, mid)].add((start_pos, end_pos, annot['pseq'], label, self.splits))
                        unique_aids.add(aid)

            if self.diff_nontest_labels:
                for i, annot in enumerate(train_dataset):
                    mid = annot['mid']
                    for aid, start_pos, end_pos in annot['antigen']:
                        if (aid, mid) not in key2window_data:  # ignore unique train antigens
                            continue
                        start_pos, end_pos = int(start_pos), int(end_pos)
                        label = annot['score'] if self.task == 'ba' else annot['label']
                        if len(self.aid2aseq[aid]) < self.antigen_max_length:
                            key2window_data[(aid, mid)].add((start_pos, end_pos, annot['pseq'], label, 'train'))

                for i, annot in enumerate(val_dataset):
                    mid = annot['mid']
                    for aid, start_pos, end_pos in annot['antigen']:
                        if (aid, mid) not in key2window_data:  # ignore unique val antigens
                            continue
                        start_pos, end_pos = int(start_pos), int(end_pos)
                        label = annot['score'] if self.task == 'ba' else annot['label']
                        if len(self.aid2aseq[aid]) < self.antigen_max_length:
                            key2window_data[(aid, mid)].add((start_pos, end_pos, annot['pseq'], label, 'val'))

            self.key2window_data = key2window_data
            # print(f'Number of unique antigens: {len(unique_aids)}')

            # 2.2. Compute labels and cut peptides from antigen for evaluation mode 1 (i.e., computing
            # BA's FRANK score and AUC, and EL's FRANK score and AUC).
            if self.eval_mode == 1:
                for (aid, mid) in self.key2window_data:
                    aseq = self.aid2aseq[aid]

                    pos_pseqs = set()
                    for _, _, pseq, label, split in self.key2window_data[(aid, mid)]:
                        if self.task == 'ba' and label > normalize_ic50(500):
                            pos_pseqs.add(pseq)
                        elif self.task == 'el' and label == 1:
                            pos_pseqs.add(pseq)

                    pseq_candidates = set()
                    for pseq_len in set([len(p) for p in pos_pseqs]):
                        pseq_candidates.update(
                            [aseq[i:i + pseq_len] for i in range(0, len(aseq) - pseq_len + 1, self.peptide_stride)]
                        )

                    for pseq in pseq_candidates:
                        is_pos = 1 if pseq in pos_pseqs else 0
                        annot = {'pseq': pseq, 'mid': mid, 'aid': aid}  # aid is used for backtracking the antigen
                        self.input_list.append(annot)
                        self.label_mapping[(pseq, mid, aid)] = is_pos
                        unique_peptides.add((pseq, pseq))

            # 2.3. Compute labels and cut peptides from antigen for evaluation mode 2 (i.e., computing
            # the global score similarity of EL prediction).
            elif self.eval_mode == 2:
                # 2.3.1. Compute antigen-level labels
                for (aid, mid) in self.key2window_data:
                    aseq = self.aid2aseq[aid]

                    pos_a_label = np.zeros(len(aseq))
                    pos_a_label_domain = np.zeros(len(aseq), dtype=int)  # 0: nan, 1: test, 2: val, 3: train

                    has_positive = False
                    for start_pos, end_pos, pseq, label, split in key2window_data[(aid, mid)]:
                        if label == 1:
                            pos_a_label[start_pos: end_pos + 1] += 1
                            pos_a_label_domain[start_pos: end_pos + 1] = 1 if split == 'test' else (
                                2 if split == 'val' else 3)
                            has_positive = True

                    if has_positive:
                        self.label_mapping[(mid, aid)] = (pos_a_label, pos_a_label_domain)

                # 2.3.2. Cut peptide candidates from each antigen (based on `peptide_window_size` and `peptide_stride`)
                for aid, mid in key2window_data:
                    aseq = self.aid2aseq[aid]
                    pseq_candidates = [aseq[i:i + self.peptide_window_size] for i in
                                       range(0, len(aseq) - self.peptide_window_size + 1, self.peptide_stride)]
                    for pseq in pseq_candidates:
                        annot = {'pseq': pseq, 'mid': mid, 'aid': aid}  # aid is used for backtracking the antigen
                        self.input_list.append(annot)
                        unique_peptides.add((pseq, pseq))

        unique_peptides = list(unique_peptides)

        # 4. Precompute ESM2 embedding for peptides
        save_name = f'{self.splits}_{self.task}_mode{self.eval_mode}_peptide_ws{self.peptide_window_size}_stri{self.peptide_stride}_aml{self.antigen_max_length}.lmdb'
        save_path = self.esm_dir / save_name
        if self.load_esm and not os.path.exists(save_path):
            featurizer = ESM2Featurizer(device=device, batch_size=32, save_dir=self.esm_dir, save_method='lmdb')
            _ = featurizer.featurize(unique_peptides, save_name=save_name, verbose=True,
                                     return_device='cpu', save_per_nbatch=100)

        self.peptide_env = None
        self.mhcii_env = None

    def remap_scores(self, aid, scores):
        aseq = self.aid2aseq[aid]
        residue_score_sum = np.zeros(len(aseq))
        residue_counts = np.zeros(len(aseq))

        for idx, i in enumerate(range(0, len(aseq) - self.peptide_window_size + 1, self.peptide_stride)):
            for j in range(i, i + self.peptide_window_size):
                residue_score_sum[j] += scores[idx]
                residue_counts[j] += 1

        residue_counts[residue_counts == 0] = 1
        residue_level_scores = residue_score_sum / residue_counts
        return residue_level_scores

    def _lazy_init_env(self):
        if self.peptide_env is None:
            name = f'{self.splits}_{self.task}_mode{self.eval_mode}_peptide_ws{self.peptide_window_size}_stri{self.peptide_stride}_aml{self.antigen_max_length}.lmdb'
            self.peptide_env = lmdb.open(
                str(self.esm_dir / name),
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
        return len(self.input_list)

    def __getitem__(self, idx):
        if self.load_esm:
            self._lazy_init_env()

        output = {}
        annot = self.input_list[idx]

        # peptide
        pseq = annot['pseq']
        output['seq_p'] = pseq
        output['aid'] = annot['aid']
        output['mid'] = annot['mid']

        if self.load_seqfeat:
            output['feat_p'] = seq_feature(output['seq_p'])

        if self.load_esm:
            with self.peptide_env.begin() as txn:
                buf = txn.get(pseq.encode("utf-8"))
                output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

        # mhcii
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

        return output


class EvalAntigenDataset(Dataset):
    def __init__(self,
                 splits: str,
                 data_dir: str,
                 esm_dir: str = '',
                 load_seqfeat: bool = False,
                 load_esm: bool = False,
                 load_structure: bool = False,
                 structure_input_type: str = 'token',
                 diff_nontest_labels: bool = False,):

        """
        Antigen Binding Evaluation Dataset, supporting only EL task.
        :param splits: data splits in ['train', 'validation', 'test']
        :param data_dir: data directory
        :param esm_dir: directory of ESM embeddings
        :param load_seqfeat: whether to load sequence features
        :param load_esm: whether to load ESM embeddings
        :param load_structure: whether to load structure features
        :param diff_nontest_labels: whether to differentiate training labels in the dataset (work for antigen-level
        evaluation where part of the antigen is seen during training).
        """

        assert splits in ['val', 'test'], f"Invalid splits: {splits}"

        if load_esm:
            assert esm_dir != ''
            assert os.path.exists(esm_dir), f"Invalid esm_dir: {esm_dir}"

        self.task = 'el'
        self.data_dir = Path(data_dir)
        self.esm_dir = Path(esm_dir)
        self.splits = splits
        self.load_esm = load_esm
        self.load_structure = load_structure
        self.structure_input_type = structure_input_type
        self.load_seqfeat = load_seqfeat
        self.diff_nontest_labels = diff_nontest_labels

        # Load antigen sequence dictionary
        self.aid2aseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'antigen.fasta', "fasta"):
            assert record.id not in self.aid2aseq
            self.aid2aseq[record.id] = str(record.seq)

        # Build main data list
        with open(self.data_dir / 'eluted_ligand' / f'{self.splits}.json', 'r') as f:
            dataset = json.load(f)

        key2hit_windows = defaultdict(set)
        for annot in dataset:
            if annot['label'] == 1:
                for aid, start_pos, end_pos in annot['antigen']:
                    key2hit_windows[(aid, annot['mid'])].add((int(start_pos), int(end_pos), self.splits))

        if self.diff_nontest_labels:
            with open(self.data_dir / 'eluted_ligand' / 'train.json', 'r') as f:
                train_dataset = json.load(f)

            for annot in train_dataset:
                if annot['label'] == 1:
                    for aid, start_pos, end_pos in annot['antigen']:
                        if (aid, annot['mid']) in key2hit_windows:
                            key2hit_windows[(aid, annot['mid'])].add((int(start_pos), int(end_pos), 'train'))

            if self.splits == 'test':
                with open(self.data_dir / 'eluted_ligand' / 'val.json', 'r') as f:
                    val_dataset = json.load(f)

                for annot in val_dataset:
                    if annot['label'] == 1:
                        for aid, start_pos, end_pos in annot['antigen']:
                            if (aid, annot['mid']) in key2hit_windows:
                                key2hit_windows[(aid, annot['mid'])].add((int(start_pos), int(end_pos), 'val'))

        # Load MHCII sequence dictionary
        self.mid2mseq = {}
        for record in SeqIO.parse(self.data_dir / 'fasta' / 'mhcii.fasta', "fasta"):
            assert record.id not in self.mid2mseq
            self.mid2mseq[record.id] = str(record.seq)

        self.dataset = []
        for aid, mid in key2hit_windows:
            aseq = self.aid2aseq[aid]
            pos_a_label = np.zeros(len(aseq))
            pos_a_label_domain = np.zeros(len(aseq), dtype=int)  # 0: nan, 1: test, 2: val, 3: train

            for start_pos, end_pos, split in key2hit_windows[(aid, mid)]:
                pos_a_label[start_pos: end_pos + 1] += 1
                pos_a_label_domain[start_pos: end_pos + 1] = 1 if split == 'test' else (
                    2 if split == 'val' else 3)

            self.dataset.append({'aid': aid, 'mid': mid, 'labels': (pos_a_label, pos_a_label_domain)})

        self.antigen_env = None
        self.mhcii_env = None

    def _lazy_init_env(self):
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

        output = {}
        annot = self.dataset[idx]

        # antigen
        aid = annot['aid']
        aseq = self.aid2aseq[aid]
        output['seq_p'] = aseq
        output['aid'] = annot['aid']
        output['mid'] = annot['mid']

        if self.load_seqfeat:
            output['feat_p'] = seq_feature(output['seq_p'])

        if self.load_esm:
            with self.antigen_env.begin() as txn:
                buf = txn.get(aid.encode("utf-8"))
                output['esm_p'] = np.array(pickle.loads(zlib.decompress(buf)), dtype=np.float64)

        # mhcii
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

        return output


def collate_fn(batch):
    aids = [annot.get('aid', '') for annot in batch]
    mids = [annot['mid'] for annot in batch]
    pseqs = [annot['seq_p'] for annot in batch]
    labels = torch.Tensor([annot.get('label', -1) for annot in batch])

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

    return {'aid': aids,
            'mid': mids,
            'pseq': pseqs,
            'feat': feats.float(),
            'esm': esms,
            'padding_mask': ~padding_mask,
            'm_feat': m_feats.float(),
            'm_esm': m_esms,
            'm_padding_mask': ~m_padding_mask,
            'm_special_token': m_special_tokens,
            'm_struct': m_structs,
            'label': labels}
