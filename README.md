## Environmental Setup

Follow the commands below for environmental setup. The current setup is tested using Python 3.10.

```bash
mamba env create -f environment.yaml --name epitope  # replace mamba with conda if mamba is not installed
conda activate epitope
pip install -e .  # for source code dependencies
```

## Data
See `./data/README.md` for data preparation details. Put the `./data` folder into the root directory of the repository.

## Training
Run the below command to train the model. The script will automatically load the configuration file in `./configs/train/[peptide|antigen].yaml`, depending on the `--task` argument. Make sure to change the `example.yaml` into your own training configuration (e.g., peptide-level or antigen-level training) before running the script. Three important arguments that need to be set are `save_dir`, `data_dir`, and `esm_dir`. 

The script will automatically generate a random `uid`, assigned to each training round, as the checkpoint_id. This is used for naming the checkpoint folder.
```bash
python ./scripts/train.py --task [peptide|antigen] 
```

## Evaluation
Run the below command for fast evaluation. The `mode` argument controls for the type of evaluation methods (0: peptide-level, 1: epitope-level, 2: antigen-level, -1: all). The results are saved into the corresponding checkpoint folder.
```bash
python ./scripts/evaluate.py \
    --checkpoint_id <checkpoint_id> \
    --checkpoint_dir <checkpoint_dir> \
    --task [ba,el] \
    --device cuda:0 \
    --mode [-1,0,1,2]
```




