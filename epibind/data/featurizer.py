import esm
import math
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from pathlib import Path
import pickle
import h5py
import lmdb
import zlib


class ESM2Featurizer(nn.Module):
    def __init__(self, batch_size=8, device=None, save_dir='./', save_method='h5py'):
        super(ESM2Featurizer, self).__init__()
        assert save_method in ['h5py', 'lmdb'], 'save method should be h5py or lmdb'
        self.batch_size = batch_size
        self.save_dir = Path(save_dir)
        self.save_method = save_method

        # Build ESM-2 model
        self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.batch_converter = self.alphabet.get_batch_converter()
        if device is not None:
            self.model.to(device)

    def featurize(self, sequences, save_name='', verbose=False, return_device=None, save_per_nbatch=-1):
        """
        Featurize a list of protein sequences into token ESM2 embedding
        :param sequences: a list of tuple (sequence_id, sequence)
        :param save_name: the name of the database to save into (e.g., mhcii, peptide)
        :param verbose: whether to show progress bar
        :param return_device: return the tensor to a specific device if needed
        :return: sequence_representations: a list of token embeddings tensor
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        sequence_representations = []
        sequence_ids = [seq[0] for seq in sequences]
        global_count = 0
        if verbose:
            pbar = tqdm(range(math.ceil(len(sequences) / self.batch_size)))
        else:
            pbar = range(math.ceil(len(sequences) / self.batch_size))

        for batch_i in pbar:
            # Prepare batched input
            batch_sequences = sequences[batch_i * self.batch_size:(batch_i + 1) * self.batch_size]

            batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_sequences)
            batch_lens = (batch_tokens != self.alphabet.padding_idx).sum(1)

            # Extract per-residue representations
            with torch.no_grad():
                results = self.model(batch_tokens.to(device), repr_layers=[33], return_contacts=True)
            token_representations = results["representations"][33]
            if return_device is not None:
                token_representations = token_representations.to(return_device)

            # Generate per-sequence representations via averaging
            for i, tokens_len in enumerate(batch_lens):
                seq_representations = token_representations[i, 1: tokens_len - 1]
                sequence_representations.append(seq_representations)

            # Save intermediate results to avoid high CPU memory usage
            if save_per_nbatch > 0 and (batch_i+1) % save_per_nbatch == 0:
                if save_name:
                    if self.save_method == 'h5py':
                        with h5py.File(self.save_dir / f'{save_name}.h5', "w") as h5file:
                            for i in (range(len(sequence_representations))):
                                h5file.create_dataset(sequence_ids[global_count+i],
                                                      data=sequence_representations[i].cpu().numpy(),
                                                      compression="gzip")
                    else:
                        env = lmdb.open(str(self.save_dir / save_name), map_size=200 * 1024**3)
                        with env.begin(write=True) as txn:
                            for i in (range(len(sequence_representations))):
                                arr = sequence_representations[i].cpu().numpy()
                                blob = zlib.compress(pickle.dumps(arr, protocol=pickle.HIGHEST_PROTOCOL), 3)
                                txn.put(sequence_ids[global_count+i].encode("utf-8"), blob)

                    global_count += len(sequence_representations)
                    sequence_representations = []

        if save_name:
            if self.save_method == 'h5py':
                with h5py.File(self.save_dir / f'{save_name}.h5', "w") as h5file:
                    for i in (range(len(sequence_representations))):
                        h5file.create_dataset(sequence_ids[global_count+i],
                                              data=sequence_representations[i].cpu().numpy(),
                                              compression="gzip")
            else:
                env = lmdb.open(str(self.save_dir / save_name), map_size=200 * 1024 ** 3)
                with env.begin(write=True) as txn:
                    for i in (range(len(sequence_representations))):
                        arr = sequence_representations[i].cpu().numpy()
                        blob = zlib.compress(pickle.dumps(arr, protocol=pickle.HIGHEST_PROTOCOL), 3)
                        txn.put(sequence_ids[global_count+i].encode("utf-8"), blob)

        return sequence_representations

    def featurize_single(self, sequences, max_size=768, window_size=512, save_name='', verbose=False, return_device=None):
        stride = window_size // 2
        self.model.eval()
        device = next(self.model.parameters()).device
        sequence_representations = []
        sequence_ids = [seq[0] for seq in sequences]
        if verbose:
            pbar = tqdm(enumerate(sequences), total=len(sequences))
        else:
            pbar = enumerate(sequences)

        for s_i, sequence in pbar:
            if len(sequence[1]) < max_size:
                batch_labels, batch_strs, batch_tokens = self.batch_converter([sequence])
                batch_lens = (batch_tokens != self.alphabet.padding_idx).sum(1)

                # Extract per-residue representations
                with torch.no_grad():
                    results = self.model(batch_tokens.to(device), repr_layers=[33], return_contacts=True)
                token_representations = results["representations"][33]
                if return_device is not None:
                    token_representations = token_representations.to(return_device)

                # Generate per-sequence representations via averaging
                for i, tokens_len in enumerate(batch_lens):
                    seq_representations = token_representations[i, 1: tokens_len - 1]
                    sequence_representations.append(seq_representations)

            else:
                # Split the sequence into overlapping chunks
                chunks = []
                for i in range(0, len(sequence[1]), stride):
                    chunk = sequence[1][i:i + window_size]
                    chunks.append(('chunk_id', chunk))
                    if len(chunk) < window_size:  # reach the end of the sequence
                        break

                chunk_representations = []
                for j in range(math.ceil(len(chunks) / self.batch_size)):
                    batch_chunks = chunks[j * self.batch_size:(j + 1) * self.batch_size]

                    batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_chunks)
                    batch_lens = (batch_tokens != self.alphabet.padding_idx).sum(1)

                    with torch.no_grad():
                        results = self.model(batch_tokens.to(device), repr_layers=[33], return_contacts=True)
                    token_representations = results["representations"][33]

                    for i, tokens_len in enumerate(batch_lens):
                        seq_representations = token_representations[i, 1: tokens_len - 1]
                        chunk_representations.append(seq_representations)

                # Assign the chunk embeddings to the original sequence
                seq_representations = torch.zeros((
                    len(sequence[1]), chunk_representations[0].shape[1]), dtype=torch.float32).to(device)
                overlap_counter = torch.zeros((len(sequence[1]), 1), dtype=torch.float32).to(device)  # Track overlaps

                # Assign chunk embeddings to the full sequence, averaging overlaps
                for i in range(len(chunks)):
                    start = i * stride
                    end = start + window_size
                    seq_representations[start:end] += chunk_representations[i]  # Add embeddings
                    overlap_counter[start:end] += 1  # Increment overlap counter

                # Average overlapping regions
                seq_representations = seq_representations / overlap_counter
                if return_device is not None:
                    seq_representations = seq_representations.to(return_device)
                sequence_representations.append(seq_representations)

        if save_name:
            with h5py.File(self.save_dir / f'{save_name}.h5', "w") as h5file:
                for i in tqdm(range(len(sequence_representations))):
                    h5file.create_dataset(sequence_ids[i],
                                          data=sequence_representations[i].cpu().numpy(),
                                          compression="gzip")

        return sequence_representations


def featurize_long(self, sequences, max_window=1024, save_name='', verbose=False, return_device=None):
        """
        Featurize a list of protein sequences into token ESM2 embedding
        :param sequences: a list of tuple (sequence_id, sequence)
        :param max_window: the maximum window size to split the sequence
        :param save_name: the name of the database to save into (e.g., mhcii, peptide)
        :param verbose: whether to show progress bar
        :param return_device: return the tensor to a specific device if needed
        :return: sequence_representations: a list of token embeddings tensor
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        sequence_representations = []
        sequence_ids = [seq[0] for seq in sequences]
        if verbose:
            pbar = tqdm(range(math.ceil(len(sequences) / self.batch_size)))
        else:
            pbar = range(math.ceil(len(sequences) / self.batch_size))

        for batch_i in pbar:
            # Prepare batched input
            batch_sequences = sequences[batch_i * self.batch_size:(batch_i + 1) * self.batch_size]
            max_lens = max([len(seq[1]) for seq in batch_sequences])

            if max_lens > max_window:
                window_size = min(max_lens // 2, 512)
                sequence_chunk_representations = []
                for batch_j in range(math.ceil(max_lens / window_size)):
                    batch_sequences_window = [(seq[0], seq[1][batch_j * window_size:(batch_j + 1) * window_size]) \
                                                for seq in batch_sequences]
                    batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_sequences_window)
                    batch_lens = (batch_tokens != self.alphabet.padding_idx).sum(1)

                    # Extract per-residue representations
                    with torch.no_grad():
                        results = self.model(batch_tokens.to(device), repr_layers=[33], return_contacts=True)
                    token_representations = results["representations"][33]
                    if return_device is not None:
                        token_representations = token_representations.to(return_device)

                    # Generate per-sequence representations via averaging
                    local_chunk_representations = []
                    for i, tokens_len in enumerate(batch_lens):
                        if tokens_len > 0:
                            seq_representations = token_representations[i, 1: tokens_len - 1]
                        else:
                            seq_representations = torch.zeros([])
                        local_chunk_representations.append(seq_representations)
                    sequence_chunk_representations.append(local_chunk_representations)

                for j in range(len(batch_sequences)):
                    sequence_concat_representation = \
                        [sequence_chunk_representations[i][j] for i in range(len(sequence_chunk_representations)) \
                         if len(sequence_chunk_representations[i][j])]
                    seq_representations = torch.concat(sequence_concat_representation, dim=0)
                    sequence_representations.append(seq_representations)

            else:
                batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_sequences)
                batch_lens = (batch_tokens != self.alphabet.padding_idx).sum(1)

                # Extract per-residue representations
                with torch.no_grad():
                    results = self.model(batch_tokens.to(device), repr_layers=[33], return_contacts=True)
                token_representations = results["representations"][33]
                if return_device is not None:
                    token_representations = token_representations.to(return_device)

                # Generate per-sequence representations via averaging
                for i, tokens_len in enumerate(batch_lens):
                    seq_representations = token_representations[i, 1: tokens_len - 1]
                    sequence_representations.append(seq_representations)

        if save_name:
            with h5py.File(self.save_dir / f'{save_name}.h5', "w") as h5file:
                for i in tqdm(range(len(sequence_representations))):
                    h5file.create_dataset(sequence_ids[i],
                                          data=sequence_representations[i].cpu().numpy(),
                                          compression="gzip")
        return sequence_representations


# normalize
def dic_normalize(dic):
    # print(dic)
    max_value = dic[max(dic, key=dic.get)]
    min_value = dic[min(dic, key=dic.get)]
    # print(max_value)
    interval = float(max_value) - float(min_value)
    for key in dic.keys():
        dic[key] = (dic[key] - min_value) / interval
    dic['X'] = (max_value + min_value) / 2.0
    return dic


pro_res_table = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y',
                 'X']

pro_res_aliphatic_table = ['A', 'I', 'L', 'M', 'V']
pro_res_aromatic_table = ['F', 'W', 'Y']
pro_res_polar_neutral_table = ['C', 'N', 'Q', 'S', 'T']
pro_res_acidic_charged_table = ['D', 'E']
pro_res_basic_charged_table = ['H', 'K', 'R']

res_weight_table = {'A': 71.08, 'C': 103.15, 'D': 115.09, 'E': 129.12, 'F': 147.18, 'G': 57.05, 'H': 137.14,
                    'I': 113.16, 'K': 128.18, 'L': 113.16, 'M': 131.20, 'N': 114.11, 'P': 97.12, 'Q': 128.13,
                    'R': 156.19, 'S': 87.08, 'T': 101.11, 'V': 99.13, 'W': 186.22, 'Y': 163.18}

res_pka_table = {'A': 2.34, 'C': 1.96, 'D': 1.88, 'E': 2.19, 'F': 1.83, 'G': 2.34, 'H': 1.82, 'I': 2.36,
                 'K': 2.18, 'L': 2.36, 'M': 2.28, 'N': 2.02, 'P': 1.99, 'Q': 2.17, 'R': 2.17, 'S': 2.21,
                 'T': 2.09, 'V': 2.32, 'W': 2.83, 'Y': 2.32}

res_pkb_table = {'A': 9.69, 'C': 10.28, 'D': 9.60, 'E': 9.67, 'F': 9.13, 'G': 9.60, 'H': 9.17,
                 'I': 9.60, 'K': 8.95, 'L': 9.60, 'M': 9.21, 'N': 8.80, 'P': 10.60, 'Q': 9.13,
                 'R': 9.04, 'S': 9.15, 'T': 9.10, 'V': 9.62, 'W': 9.39, 'Y': 9.62}

res_pkx_table = {'A': 0.00, 'C': 8.18, 'D': 3.65, 'E': 4.25, 'F': 0.00, 'G': 0, 'H': 6.00,
                 'I': 0.00, 'K': 10.53, 'L': 0.00, 'M': 0.00, 'N': 0.00, 'P': 0.00, 'Q': 0.00,
                 'R': 12.48, 'S': 0.00, 'T': 0.00, 'V': 0.00, 'W': 0.00, 'Y': 0.00}

res_pl_table = {'A': 6.00, 'C': 5.07, 'D': 2.77, 'E': 3.22, 'F': 5.48, 'G': 5.97, 'H': 7.59,
                'I': 6.02, 'K': 9.74, 'L': 5.98, 'M': 5.74, 'N': 5.41, 'P': 6.30, 'Q': 5.65,
                'R': 10.76, 'S': 5.68, 'T': 5.60, 'V': 5.96, 'W': 5.89, 'Y': 5.96}

res_hydrophobic_ph2_table = {'A': 47, 'C': 52, 'D': -18, 'E': 8, 'F': 92, 'G': 0, 'H': -42, 'I': 100,
                             'K': -37, 'L': 100, 'M': 74, 'N': -41, 'P': -46, 'Q': -18, 'R': -26, 'S': -7,
                             'T': 13, 'V': 79, 'W': 84, 'Y': 49}

res_hydrophobic_ph7_table = {'A': 41, 'C': 49, 'D': -55, 'E': -31, 'F': 100, 'G': 0, 'H': 8, 'I': 99,
                             'K': -23, 'L': 97, 'M': 74, 'N': -28, 'P': -46, 'Q': -10, 'R': -14, 'S': -5,
                             'T': 13, 'V': 76, 'W': 97, 'Y': 63}

res_weight_table = dic_normalize(res_weight_table)
res_pka_table = dic_normalize(res_pka_table)
res_pkb_table = dic_normalize(res_pkb_table)
res_pkx_table = dic_normalize(res_pkx_table)
res_pl_table = dic_normalize(res_pl_table)
res_hydrophobic_ph2_table = dic_normalize(res_hydrophobic_ph2_table)
res_hydrophobic_ph7_table = dic_normalize(res_hydrophobic_ph7_table)


def residue_features(residue):
    res_property1 = [1 if residue in pro_res_aliphatic_table else 0, 1 if residue in pro_res_aromatic_table else 0,
                     1 if residue in pro_res_polar_neutral_table else 0,
                     1 if residue in pro_res_acidic_charged_table else 0,
                     1 if residue in pro_res_basic_charged_table else 0]
    res_property2 = [res_weight_table[residue], res_pka_table[residue], res_pkb_table[residue], res_pkx_table[residue],
                     res_pl_table[residue], res_hydrophobic_ph2_table[residue], res_hydrophobic_ph7_table[residue]]
    # print(np.array(res_property1 + res_property2).shape)
    return np.array(res_property1 + res_property2)


# one ont encoding
def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        # print(x)
        raise Exception('input {0} not in allowable set{1}:'.format(x, allowable_set))
    return list(map(lambda s: x == s, allowable_set))


def one_of_k_encoding_unk(x, allowable_set):
    '''Maps inputs not in the allowable set to the last element.'''
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def seq_feature(pro_seq):
    # if 'U' in pro_seq or 'B' in pro_seq:
    #     print('U or B in Sequence')
    pro_seq = pro_seq.replace('U','X').replace('B','X')
    pro_hot = np.zeros((len(pro_seq), len(pro_res_table)))
    pro_property = np.zeros((len(pro_seq), 12))
    for i in range(len(pro_seq)):
        # if 'X' in pro_seq:
        #     print(pro_seq)
        pro_hot[i,] = one_of_k_encoding(pro_seq[i], pro_res_table)
        pro_property[i,] = residue_features(pro_seq[i])
    return np.concatenate((pro_hot, pro_property), axis=1)