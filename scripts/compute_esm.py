import os
import json
import argparse
from epibind.data.featurizer import ESM2Featurizer
from pathlib import Path


def main(args):
    data_dir = Path(args.data_dir)
    esm_dir = Path(args.esm_dir)

    # esm2 computation for peptide
    if not os.path.exists(esm_dir / "peptide.lmdb"):
        print("ESM2 computation for peptide...")
        dataset = []
        with open(data_dir / "eluted_ligand" / "train.json", "r") as f:
            dataset += json.load(f)
        with open(data_dir / "eluted_ligand" / "val.json", "r") as f:
            dataset += json.load(f)
        with open(data_dir / "eluted_ligand" / "test.json", "r") as f:
            dataset += json.load(f)

        with open(data_dir / "binding_affinity" / "train.json", "r") as f:
            dataset += json.load(f)
        with open(data_dir / "binding_affinity" / "val.json", "r") as f:
            dataset += json.load(f)
        with open(data_dir / "binding_affinity" / "test.json", "r") as f:
            dataset += json.load(f)

        unique_peptides = set()
        for annot in dataset:
            unique_peptides.add((annot['pseq'], annot['pseq']))
        unique_peptides = list(unique_peptides)

        featurizer = ESM2Featurizer(device=args.device, batch_size=32, save_dir=args.esm_dir, save_method="lmdb")
        _ = featurizer.featurize(unique_peptides, save_name="peptide.lmdb", verbose=True,
                                 return_device="cpu", save_per_nbatch=1000)

    # esm2 computation for peptide augmentation
    if not os.path.exists(esm_dir / "peptide_aug.lmdb"):
        print("ESM2 computation for peptide augmentation...")
        key2pos_aug = {}
        with open(data_dir / "eluted_ligand/augmentation/train_key2pos_aug.pk", "rb") as f:
            key2pos_aug.update(pickle.load(f))
        with open(data_dir / "eluted_ligand/augmentation/val_key2pos_aug.pk", "rb") as f:
            key2pos_aug.update(pickle.load(f))

        key2neg_aug = {}
        with open(data_dir / "eluted_ligand/augmentation/train_key2neg_aug.pk", "rb") as f:
            key2neg_aug.update(pickle.load(f))
        with open(data_dir / "eluted_ligand/augmentation/val_key2neg_aug.pk", "rb") as f:
            key2neg_aug.update(pickle.load(f))

        aug_pseqs = set()
        for key in key2pos_aug:
            for pseq in key2pos_aug[key]:
                aug_pseqs.add((pseq, pseq))
        for key in key2neg_aug:
            for pseq in key2neg_aug[key]:
                aug_pseqs.add((pseq, pseq))
        unique_peptides = list(aug_pseqs)

        featurizer = ESM2Featurizer(device=args.device, batch_size=32, save_dir=args.esm_dir, save_method="lmdb")
        _ = featurizer.featurize(unique_peptides, save_name="peptide_aug.lmdb", verbose=True,
                                 return_device="cpu", save_per_nbatch=1000)

    # esm2 computation for antigen
    if not os.path.exists(esm_dir / "antigen.lmdb"):
        print("ESM2 computation for antigen...")
        aid2aseq = {}
        aseq_length = []
        for record in SeqIO.parse(data_dir / "fasta/antigen.fasta", "fasta"):
            assert record.id not in aid2aseq
            aid2aseq[record.id] = str(record.seq)
            aseq_length.append(len(str(record.seq)))
        sequences = sorted(aid2aseq.items(), key=lambda x: -len(x[1]))

        featurizer = ESM2Featurizer(device=args.device, batch_size=8, save_dir=args.esm_dir, save_method="lmdb")
        _ = featurizer.featurize_single(sequences, save_name="antigen.lmdb", verbose=True, return_device="cpu")

    # esm2 computation for MHCII
    if not os.path.exists(esm_dir / "mhcii.lmdb"):
        print("ESM2 computation for mhcii...")
        with open(data_dir / "fasta/mhcii.fasta", "w") as f:
            for mid in selected_mid2mseq:
                f.write(f'>{mid}\n')
                f.write(f'{selected_mid2mseq[mid]}\n')

        sequences = list(selected_mid2mseq.items())
        featurizer = ESM2Featurizer(device=args.device, batch_size=16, save_dir=args.esm_dir, save_method="lmdb")
        _ = featurizer.featurize(sequences, save_name="mhcii.lmdb", verbose=True, return_device="cpu")

    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute ESM2 features for a list of sequences.")
    parser.add_argument("--data_dir", type=str, required=True, help="Main data directory.")
    parser.add_argument("--esm_dir", type=str, required=True, help="Directory to save ESM2 features.")
    parser.add_argument("--device", type=str, default='cuda:0', help="Device of ESM2 computation.")
    args = parser.parse_args()
    main(args)

