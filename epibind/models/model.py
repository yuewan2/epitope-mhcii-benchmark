'''This is a wrapper for torch lightning model.'''
import wandb
import math
import copy
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import lightning as L
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

from torchmetrics.regression import R2Score, MeanSquaredError
from torchmetrics.classification import Accuracy, BinaryF1Score, AUROC
from sklearn.metrics import confusion_matrix

# from epibind.models.encoder import ConvolutionalEncoder, SelfAttentionEncoder, StructureTokenEncoder
from epibind.models.encoder import SequenceEncoder, StructureTokenEncoder
from epibind.models.interaction import BindInteraction
from epibind.models.pooling import MeanPooling, CLSPooling, AttentivePooling
from epibind.models.prediction import LinearPredictionHead, BilinearPredictionHead, CoreRegionPredictionHead
from epibind.models.prediction import PositionWisePredictionHead
from epibind.data.featurizer import ESM2Featurizer
from epibind.utils.misc import get_negative_pair_inds, normalize_ic50
from epibind.utils.loss import consistency_loss_with_margin


class EpitopeModel(L.LightningModule):
    def __init__(self, config: dict, iters: int = 10000):
        super(EpitopeModel, self).__init__()
        self.config = config
        self.scope = config['data']['scope']

        # build sequence encoder
        if len(config['encoder']['sequence']['methods']) > 1:  # separate encoder
            if isinstance(config['encoder']['sequence']['num_layers'], list):
                assert len(config['encoder']['sequence']['num_layers']) == 2
                num_layer, num_layer_m = config['encoder']['sequence']['num_layers']
            else:
                num_layer = num_layer_m = config['encoder']['sequence']['num_layers']

            config['encoder']['sequence']['method'] = config['encoder']['sequence']['methods'][0]
            config['encoder']['sequence']['num_layers'] = num_layer
            self.sequence_encoder = SequenceEncoder(
                **config['encoder']['sequence'],
                use_esm=config['data']['load_esm'],
            )
            config['encoder']['sequence']['method'] = config['encoder']['sequence']['methods'][1]
            config['encoder']['sequence']['num_layers'] = num_layer_m
            self.mhcii_sequence_encoder = SequenceEncoder(
                **config['encoder']['sequence'],
                use_esm=config['data']['load_esm']
            )
        else:  # unified encoder
            self.sequence_encoder = self.mhcii_sequence_encoder = SequenceEncoder(
                **config['encoder']['sequence'],
                use_esm=config['data']['load_esm'],
                method=config['encoder']['sequence']['methods'][0]
            )

        # build structure encoder (if structure `input_type` is not None)
        self.structure_encoder = None
        if config['data']['load_structure']:
            assert config['encoder']['structure']['method'] is not None, 'Structure encoder must be specified.'
            self.structure_encoder = StructureTokenEncoder(**config['encoder']['structure'])

        # build interaction module
        self.interaction = BindInteraction(
            **config['interaction'],
            structure_input_type=config['encoder']['structure']['method'],
            update_m_last=True if self.scope == 'peptide' else False
        )

        # build pooling module for peptide
        if self.scope == 'peptide':
            if config['pooling']['method'] == 'cls':
                self.pooling = CLSPooling(**config['pooling'])
            elif config['pooling']['method'] == 'mean':
                self.pooling = MeanPooling(**config['pooling'])
            elif config['pooling']['method'] == 'attn':
                self.pooling = AttentivePooling(**config['pooling'])
            else:
                raise ValueError(f"Unknown pooling method: {config['pooling']}")
        else:
            self.pooling = nn.Linear(config['pooling']['emb_dim'], config['pooling']['out_dim'])
            nn.init.xavier_uniform_(self.pooling.weight)

        # build main prediction head
        self.prediction_heads = nn.ModuleDict()
        self.val_metrics = nn.ModuleDict()

        if config['data']['scope'] == 'peptide':
            if config['data']['task'] in ['ba', 'joint']:
                if config['prediction']['ba']['method'] == 'linear':
                    self.prediction_heads['ba'] = LinearPredictionHead(**config['prediction']['ba'])
                elif config['prediction']['ba']['method'] == 'bilinear':
                    self.prediction_heads['ba'] = BilinearPredictionHead(**config['prediction']['ba'])
                else:
                    raise ValueError(f"Unknown binding affinity prediction method: {config['prediction']['ba']['method']}")
                self.val_metrics['ba'] = nn.ModuleDict({
                    'r2': R2Score(),
                    'auc': AUROC(task="binary")
                })

            if config['data']['task'] in ['el', 'joint']:
                if config['prediction']['el']['method'] == 'linear':
                    self.prediction_heads['el'] = LinearPredictionHead(**config['prediction']['el'])
                elif config['prediction']['el']['method'] == 'bilinear':
                    self.prediction_heads['el'] = BilinearPredictionHead(**config['prediction']['el'])
                else:
                    raise ValueError(f"Unknown eluted ligand prediction method: {config['prediction']['el']['method']}")
                self.val_metrics['el'] = nn.ModuleDict({
                    'accuracy': Accuracy(task="binary"),
                    'auc': AUROC(task="binary"),
                    'f1': BinaryF1Score(),
                    'confusion': None
                })

            # build auxiliary prediction head
            if config['data']['aux_task'] in ['core', 'joint']:
                if config['prediction']['core']['method'] == 'conv2d':
                    self.prediction_heads['core'] = CoreRegionPredictionHead(**config['prediction']['core'])
                else:
                    raise ValueError(f"Unknown core region prediction method: {config['prediction']['core']['method']}")
                self.val_metrics['core'] = nn.ModuleDict({
                    'accuracy': Accuracy(task="binary"),
                    'auc': AUROC(task="binary"),
                    'f1': BinaryF1Score()
                })
        else:
            self.prediction_heads['el'] = PositionWisePredictionHead(**config['prediction']['el'])
            self.val_metrics['el'] = nn.ModuleDict({
                'accuracy': Accuracy(task="binary"),
                'auc': AUROC(task="binary"),
                'f1': BinaryF1Score(),
                'confusion': None
            })

        self.iters = iters
        self.lr = self.config['optim']['lr']
        self.weight_decay = self.config['optim']['decay']
        self.temperature = self.config['optim']['temperature']
        self.test_outputs = defaultdict(list)
        self.val_outputs = defaultdict(list)

    def forward(self, batch):
        # self-attention encoding for sequence
        prev_x, prev_m_x = None, None
        for _ in range(self.config['optim']['recycling']):
            seq_x = self.sequence_encoder(batch['feat'], batch['esm'], batch['padding_mask'], prev_x=prev_x)
            m_seq_x = self.mhcii_sequence_encoder(batch['m_feat'], batch['m_esm'], batch['m_padding_mask'],
                                                  special_token=batch['m_special_token'], prev_x=prev_m_x)

            # self-attention/ geometric encoding for structure
            m_struct_x = None
            if self.structure_encoder is not None:
                m_struct_x = self.structure_encoder(batch['m_struct'], batch['m_padding_mask'],
                                                    special_token=batch['m_special_token'])

            # cross-attention interaction
            x, m_x, scores = self.interaction(
                seq_x, m_seq_x, batch['padding_mask'], batch['m_padding_mask'], m_struct_x=m_struct_x
            )
            prev_x, prev_m_x = x, m_x  # update previous embeddings for next iteration

        if self.scope == 'peptide':
            z = self.pooling(x, batch['padding_mask'])
            m_z = self.pooling(m_x, batch['m_padding_mask'])
        else:
            z = self.pooling(x)
            m_z = self.pooling(m_x)

        output = {
            'x': seq_x,
            'm_x': m_seq_x,
            'm_struct_x': m_struct_x,
            'z': z,
            'm_z': m_z,
            'padding_mask': batch['padding_mask'],
            'm_padding_mask': batch['m_padding_mask'],
            'scores': scores,
            'label': batch['label'] if 'label' in batch else None,
        }

        return output

    def compute_loss(self, output):
        z, m_z = output['z'], output['m_z']

        loss = {}
        if self.scope == 'peptide':
            # binary classification loss for eluted ligand
            if 'el' in self.prediction_heads:
                el_logits = self.prediction_heads['el'](z, m_z).view(-1)
                sub_loss = F.binary_cross_entropy_with_logits(el_logits, output['label']['el'].float(), reduction='none')
                if (output['label']['el'] > -1).sum() > 0:
                    sub_loss = sub_loss[output['label']['el'] > -1].mean()  # only consider valid labels
                else:
                    sub_loss = torch.tensor(0.0, device=el_logits.device)
                loss['el'] = sub_loss

            # regression loss for binding affinity
            if 'ba' in self.prediction_heads:
                ba_logits = self.prediction_heads['ba'](z, m_z).view(-1)
                sub_loss = F.mse_loss(ba_logits, output['label']['ba'].float(), reduction='none')
                if (output['label']['ba'] > -1).sum() > 0:
                    sub_loss = sub_loss[output['label']['ba'] > -1].mean()
                else:
                    sub_loss = torch.tensor(0.0, device=ba_logits.device)
                loss['ba'] = sub_loss

            # binary classification loss for core regions
            if 'core' in self.prediction_heads:
                logits = self.prediction_heads['core'](output['scores'])
                labels = output['label']['core']

                # only consider valid core labels
                is_valid = (labels > 0).sum(-1) > 0  # invalid if no core label is provided
                logits, labels = logits[is_valid], labels[is_valid]
                if (labels > -1).sum() > 0:
                    sub_loss = F.binary_cross_entropy_with_logits(logits[labels > -1], labels[labels > -1])
                else:
                    sub_loss = torch.tensor(0.0, device=logits.device)
                loss['core'] = 0.1 * sub_loss

            # consistency loss
            # if 'el' in self.prediction_heads and 'ba' in self.prediction_heads:
            #     consistency_loss = consistency_loss_with_margin(el_logits, ba_logits, margin=0)
            #     loss['consist'] = consistency_loss

        else:
            logits = self.prediction_heads['el'](z).squeeze(2)  # [batch_size, seq_len+1]
            logits = logits[:, 1:].reshape(-1)
            labels = output['label']['core'].view(-1)

            if (labels > -1).sum() > 0:
                sub_loss = F.binary_cross_entropy_with_logits(
                    logits[labels > -1], labels[labels > -1], pos_weight=(labels == 0).sum() / (labels == 1).sum()
                )
            else:
                sub_loss = torch.tensor(0.0, device=logits.device)

            loss['el'] = sub_loss

        return loss

    def on_after_backward(self):
        for name, param in self.named_parameters():
            if param.grad is None:
                print(name)

    def training_step(self, batch):
        output = self.forward(batch)
        loss = self.compute_loss(output)

        total_loss = torch.tensor(0.0, device=output['x'].device)
        for key, sub_loss in loss.items():
            if sub_loss > 0:
                total_loss += sub_loss
            self.log(f'train_loss_{key}', sub_loss)
        self.log('train_loss', total_loss, batch_size=output['x'].size(0), sync_dist=True)

        current_lr = self.optimizers().param_groups[0]['lr']
        self.log("train_lr", current_lr)

        return total_loss

    def validation_step(self, batch):
        output = self.forward(batch)
        loss = self.compute_loss(output)

        total_loss = 0
        val_loss_selected = 0
        for key, sub_loss in loss.items():
            if key in ['el', 'ba']:
                val_loss_selected += sub_loss
            total_loss += sub_loss
            self.log(f'val_loss_{key}', sub_loss, batch_size=output['x'].size(0), sync_dist=True)
        self.log('val_loss', total_loss, batch_size=output['x'].size(0), sync_dist=True)

        if self.scope == 'peptide':
            if 'el' in self.prediction_heads:
                logits = self.prediction_heads['el'](output['z'], output['m_z']).view(-1)
                probs = torch.sigmoid(logits)
                predicts = (probs > 0.5).long()
                labels = batch['label']['el']
                probs, predicts, labels = \
                        probs[labels > -1], predicts[labels > -1], labels[labels > -1]  # filter out invalid labels
                if predicts.size(0) > 0:
                    for metric_name, metric in self.val_metrics['el'].items():
                        if metric_name == 'auc':
                            metric.update(probs, labels)
                        elif metric_name != 'confusion':
                            metric.update(predicts, labels)

            if 'ba' in self.prediction_heads:
                predicts = self.prediction_heads['ba'](output['z'], output['m_z']).view(-1)
                labels = batch['label']['ba']
                predicts, labels = predicts[labels > -1], labels[labels > -1]  # filter out invalid labels
                if predicts.size(0) > 0:
                    for metric_name, metric in self.val_metrics['ba'].items():
                        if metric_name == 'r2':
                            metric.update(predicts, labels)
                        elif metric_name == 'auc':
                            metric.update(predicts, (labels > normalize_ic50(500)).long())
                        else:
                            raise NotImplementedError

            if 'core' in self.prediction_heads:
                logits = self.prediction_heads['core'](output['scores'])
                probs = torch.sigmoid(logits)
                predicts = (probs > 0.5).long()  # binary classification
                labels = batch['label']['core']

                is_valid = (labels > 0).sum(-1) > 0
                probs, predicts, labels = probs[is_valid], predicts[is_valid], labels[is_valid]  # consider only positive sequence
                probs, predicts, labels = probs[labels > -1], predicts[labels > -1], labels[labels > -1]  # consider only non-padded labels
                labels = (labels > 0).long()  # convert to binary labels (1 for core, 0 for non-core)
                if labels.size(0) > 0:
                    # print('in validation_step: updating core metrics')
                    for metric_name, metric in self.val_metrics['core'].items():
                        if metric_name == 'auc':
                            metric.update(probs, labels)
                        else:
                            metric.update(predicts, labels)
        else:
            logits = self.prediction_heads['el'](output['z']).squeeze(2)  # [batch_size, seq_len+1]
            logits = logits[:, 1:].reshape(-1)
            probs = torch.sigmoid(logits)
            predicts = (probs > 0.5).long()
            labels = batch['label']['core'].view(-1)
            probs, predicts, labels = probs[labels > -1], predicts[labels > -1], labels[labels > -1]  # filter out invalid labels
            if predicts.size(0) > 0:
                for metric_name, metric in self.val_metrics['el'].items():
                    if metric_name == 'auc':
                        metric.update(probs, labels)
                    elif metric_name == 'confusion':
                        # metric.update(probs, labels)
                        self.val_outputs['predicts'].append(predicts.cpu())
                        self.val_outputs['labels'].append(labels.cpu())
                    else:
                        metric.update(predicts, labels)

        return total_loss

    def test_step(self, batch):
        output = self.forward(batch)

        if self.scope == 'peptide':
            if 'el' in self.prediction_heads:
                with torch.no_grad():
                    logits = self.prediction_heads['el'](output['z'], output['m_z']).view(-1)
                    predicts = torch.sigmoid(logits)
                self.test_outputs['el'].append(predicts.cpu())

            if 'ba' in self.prediction_heads:
                with torch.no_grad():
                    predicts = self.prediction_heads['ba'](output['z'], output['m_z']).view(-1)
                self.test_outputs['ba'].append(predicts.cpu())

            self.test_outputs['key'] += list(zip(batch['aid'], batch['mid'], batch['pseq']))
        else:
            with torch.no_grad():
                logits = self.prediction_heads['el'](output['z']).squeeze(2)
                predicts = torch.sigmoid(logits[:, 1:])
                masks = batch['padding_mask'][:, 1:]
                for b_i in range(predicts.size(0)):
                    predict_i = predicts[b_i][~masks[b_i]]
                    self.test_outputs['el'].append(predict_i.cpu())
            self.test_outputs['key'] += list(zip(batch['aid'], batch['mid'], batch['pseq']))

        return

    def on_validation_epoch_end(self):
        auc_scores = []
        for key in self.val_metrics:
            for metric_name, metric in self.val_metrics[key].items():
                if hasattr(metric, "_update_called") and metric._update_called:
                    if metric_name == 'confusion':
                        continue
                    else:
                        value = metric.compute()
                        self.log(f'val_{key}_{metric_name}', value, sync_dist=True)
                        if key in ['el', 'ba'] and metric_name == 'auc':
                            auc_scores.append(value.item())

        self.log('val_auc', np.mean(auc_scores), sync_dist=True)

        # compute confusion matrix
        if len(self.val_outputs['predicts']):
            predicts = torch.cat(self.val_outputs['predicts'])
            labels = torch.cat(self.val_outputs['labels'])
            cm = confusion_matrix(labels, predicts)
            fig, ax = plt.subplots(figsize=(4, 3), dpi=200)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predict')
            ax.set_ylabel('Label')
            plt.tight_layout()
            # if wandb is available, log the confusion matrix:
            if wandb.run is not None:
                wandb.log({"confusion_matrix": wandb.Image(fig)})
            # plt.close()

        self.val_outputs.clear()

    def on_test_epoch_end(self):
        if self.scope == 'peptide':
            for key in self.test_outputs:
                if key in ['ba', 'el']:
                    self.test_outputs[key] = torch.cat(self.test_outputs[key], dim=0)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=float(self.weight_decay))
        scheduler = warmup_cosine_scheduler(optimizer, self.iters//10, self.iters, self.lr, end_lr=self.lr/10)
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.iters, eta_min=self.lr/10)
        return [optimizer], [scheduler]


def warmup_cosine_scheduler(optimizer, warmup_updates, tot_updates, base_lr, end_lr=0.0):
    def lr_lambda(update):
        if update < warmup_updates:
            return float(update) / float(max(1, warmup_updates))

        progress = float(update - warmup_updates) / float(max(1, tot_updates - warmup_updates))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return cosine * (1.0 - end_lr / base_lr) + end_lr / base_lr

    return LambdaLR(optimizer, lr_lambda)