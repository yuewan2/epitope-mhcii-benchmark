##  Data

The dataset is hosted on https://huggingface.co/datasets/a1m0/epitope-mhcii, whose directory follows the below structure:
```
./data
├── ./binding_affinity               
│   ├── train.json                 # BA training set
│   ├── val.json                   # BA validation set
│   ├── test.json                  # BA test set      
├── ./eluted_ligand
│   ├── train.json                 # EL training set
│   ├── val.json                   # EL validation set      
│   ├── test.json                  # EL test set
│   ├── ./augmentation
│   │   ├── train_key2neg_aug.pk   # negative augmentation of training set
│   │   ├── train_key2pos_aug.pk   # positive augmentation of training set
│   │   ├── val_key2neg_aug.pk     # negative augmentation of validation set
│   │   ├── val_key2pos_aug.pk     # positive augmentation of validation set
├── ./fasta
│   ├── antigen.fasta              # antigen sequences covered by the dataset
│   ├── mhcii.fasta                # mhcii sequences covered by the dataset       
├── ./structure
│   ├── dpa10103-dpb10101.pdb      # generated structure via AlphaFold3
│   ├── dpa10103-dpb10101.npy      # computed structural token from ProSST
│   ├── ...
├── ./motif
│   ├── ./DPA10103-DPB10101_out    # raw estimated binding motifs from MoDec
│   ├── ...
```
Before training, one needs to precompute the ESM2 embeddings for both peptide, peptide augmentation, antigen, and mhcii via the command below. Execute from the root directory of this repository.
```bash
python ./scripts/compute_esm.py \
    --data_dir <main_data_dir_path> \
    --esm_dir <esm_dir_path> \
    --device 'cuda:0'
```
The embedding will be saved into <esm_dir_path>, which will take up approximatedly 207GB of memory.
