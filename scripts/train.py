import os
import uuid
import yaml
import torch
import argparse
from datetime import timedelta
from torch.utils.data import Subset, DataLoader
import wandb
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary
from lightning.pytorch.strategies import DDPStrategy
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only

from epibind.data.dataset import EpitopeDataset, collate_fn
from epibind.models.model import EpitopeModel


def get_uid():
    """
    Generate a unique identifier (UID) for the current run. If running in a distributed environment,
    ensure that only rank 0 generates the UID and broadcast it to all ranks.
    :return: uid string
    """
    if torch.distributed.is_initialized():
        # Ensure only rank 0 generates the UID
        uid = str(uuid.uuid4()) if torch.distributed.get_rank() == 0 else None
        uid = torch.tensor([int(uid.replace("-", ""), 16)] if uid else [0], dtype=torch.int64).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        torch.distributed.broadcast(uid, src=0)
        uid = hex(uid.item())[2:]
    else:
        uid = str(uuid.uuid4())
    return uid


def main(config):
    uid = get_uid()
    torch.set_float32_matmul_precision('high')

    # save config file
    os.makedirs(f"{config['misc']['save_dir']}/ckpt/{uid}", exist_ok=True)
    if int(os.getenv('LOCAL_RANK', 0)) == 0:
        with open(f"{config['misc']['save_dir']}/ckpt/{uid}/config.yaml", 'w') as f:
            yaml.dump(config, f, sort_keys=False)

    # build dataset
    train_dataset = EpitopeDataset(
        splits='train',
        **config['data']
    )
    val_dataset = EpitopeDataset(
        splits='val',
        **config['data']
    )
    # create dataloader
    train_loader = DataLoader(train_dataset, batch_size=config['optim']['batch_size'],
                              shuffle=True, num_workers=config['optim']['num_workers'],
                              pin_memory=True, persistent_workers=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['optim']['val_batch_size'],
                            shuffle=False, num_workers=config['optim']['num_workers']//2,
                            pin_memory=True, persistent_workers=True, collate_fn=collate_fn)

    # build main model
    model = EpitopeModel(config, iters=config['optim']['epochs'])
    if config['misc']['checkpoint_id']:
        checkpoint_id = config['misc']['checkpoint_id']
        checkpoint_state_dict = torch.load(f"{config['misc']['save_dir']}/ckpt/{checkpoint_id}.ckpt")['state_dict']
        model.load_state_dict(checkpoint_state_dict)

    # setup checkpoint saver
    best_checkpoint_callback = ModelCheckpoint(
        dirpath=f"{config['misc']['save_dir']}/ckpt/{uid}",
        filename="model",
        monitor='val_auc',
        mode='max',
        every_n_epochs=1,
    )
    periodic_checkpoint_callback = ModelCheckpoint(
        dirpath=f"{config['misc']['save_dir']}/ckpt/{uid}",
        filename='model_{epoch:03d}',
        every_n_epochs=10,
        save_top_k=-1,
    )

    if int(os.getenv('LOCAL_RANK', 0)) == 0:
        print(f"Checkpoints will be saved at {best_checkpoint_callback.dirpath} with id={uid}")

    # setup wandb logging
    wandb_logger = None
    if config['misc']['wandb']:
        if config['misc']['run_name']:
            run_name = config['misc']['run_name']
        else:
            run_name = f"{config['data']['task'][0]}_{config['encoder']['sequence']['type']}"
        wandb_logger = WandbLogger(project=config['misc']['project_name'],
                                   name=run_name,
                                   save_dir=config['misc']['save_dir'])

    # setup trainer
    if len(config['misc']['gpus']):
        accelerator, devices = "gpu", config['misc']['gpus']
    else:
        accelerator, devices, strategy = None, None, None

    if config['misc']['fp16']:
        precision = 'bf16-mixed'
    else:
        precision = '32'

    trainer = L.Trainer(max_epochs=config['optim']['epochs'],
                        gradient_clip_val=config['optim']['gradient_clip'],
                        log_every_n_steps=1,
                        accelerator=accelerator,
                        devices=devices,
                        logger=wandb_logger,
                        callbacks=[best_checkpoint_callback, periodic_checkpoint_callback],
                        precision=precision,
                        profiler="simple")

    if int(os.getenv('LOCAL_RANK', 0)) == 0 and config['misc']['wandb']:
        wandb_logger.experiment.config.update(config)
        wandb_logger.experiment.config['uid'] = uid

    # train model
    trainer.fit(model, train_loader, val_loader)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='peptide', choices=['peptide', 'antigen'])
    args = parser.parse_args()

    # Load config
    if args.task == 'peptide':
        with open("../configs/train/peptide.yaml", "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
    else:
        with open("../configs/train/antigen.yaml", "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

    if config['data']['load_structure']:
        assert config['encoder']['structure']['method'] is not None, "structure encoder type must be specified."
        config['data']['structure_input_type'] = config['encoder']['structure']['method']
    else:
        config['data']['structure_input_type'] = None
        config['encoder']['structure']['method'] = None

    if int(os.getenv('LOCAL_RANK', 0)) == 0:
        print(config)

    main(config)