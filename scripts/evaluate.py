import os
import yaml
import pickle
import json
import torch
import numpy as np
from tqdm.notebook import tqdm
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from pathlib import Path
from Bio import SeqIO
import lightning as L
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, roc_auc_score, confusion_matrix
from sklearn.metrics import auc as compute_auc

from epibind.data.eval_dataset import EvalEpitopeDataset, EvalAntigenDataset
from epibind.data.eval_dataset import collate_fn as eval_collate_fn
from epibind.data.dataset import EpitopeDataset, collate_fn
from epibind.models.model import EpitopeModel
from epibind.utils.misc import canonicalize_mid, normalize_ic50
from epibind.utils.eval import get_coverage_redundancy


def evaluate(dataset, model, trainer, mode, scope='peptide', batch_size=128):
    print(f"Evaluating {scope} {dataset.task} dataset with mode {mode}...")

    output = {}
    task = dataset.task

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=16, pin_memory=True, persistent_workers=True,
                            collate_fn=eval_collate_fn)

    # inference
    model.test_outputs.clear()
    trainer.test(model, dataloader)
    outputs = model.test_outputs

    if mode == 0:
        predicts, labels = [], []
        visited_keys = set()
        for i, (aid, mid, pseq) in enumerate(outputs['key']):
            if (pseq, mid) in dataset.label_mapping and (pseq, mid) not in visited_keys:
                labels.append(dataset.label_mapping[(pseq, mid)])
                predicts.append(outputs[task][i].item())
                visited_keys.add((pseq, mid))
        predicts = np.array(predicts)
        labels = np.array(labels)

        if task == 'el':
            acc = np.mean((np.array(predicts) > 0.5) == np.array(labels))
            output['el_acc'] = acc
        else:
            ba_r2 = r2_score(labels, predicts)
            ba_rmse = np.sqrt(np.mean((predicts - labels) ** 2))
            ba_auc = roc_auc_score(labels > normalize_ic50(500), predicts)
            output['ba_auc'] = ba_auc
            output['ba_r2'] = ba_r2
            output['ba_rmse'] = ba_rmse

    elif mode == 1:
        predict_mapping = {}
        for i, (aid, mid, pseq) in enumerate(outputs['key']):
            predict_mapping[(pseq, mid)] = outputs[task][i].item()

        output[f'{task}_predict_mapping'] = predict_mapping
        output[f'{task}_label_mapping'] = dataset.label_mapping

        frank_anchor_predicts, frank_remain_predicts = defaultdict(list), defaultdict(list)
        auc_predicts, auc_labels = defaultdict(list), defaultdict(list)
        for (pseq, mid, aid) in dataset.label_mapping:
            if dataset.label_mapping[(pseq, mid, aid)]:
                frank_anchor_predicts[(mid, aid)].append(predict_mapping[(pseq, mid)])
            else:
                frank_remain_predicts[(mid, aid)].append(predict_mapping[(pseq, mid)])

            auc_predicts[(mid, aid)].append(predict_mapping[(pseq, mid)])
            auc_labels[(mid, aid)].append(dataset.label_mapping[(pseq, mid, aid)])

        # FRANK score:
        frank_values = []
        for (mid, aid) in frank_anchor_predicts:
            # only valid for (mid, aid) that has positive entries
            for pred in frank_anchor_predicts[(mid, aid)]:
                frank_values.append((pred, np.array(frank_remain_predicts[(mid, aid)]) > pred))
        output[f'{task}_frank'] = frank_values

        # AUC:
        auc_values = []
        for key in auc_labels:
            # only valid for (mid, aid) that has positive entries
            if sum(auc_labels[key]) > 0:
                auc = roc_auc_score(auc_labels[key], np.array(auc_predicts[key]))
                auc_values.append(auc)
        output[f'{task}_auc'] = auc_values

    elif mode == 2:
        if scope == 'peptide':
            predict_mapping = defaultdict(list)
            for i, (aid, mid, pseq) in enumerate(outputs['key']):
                predict_mapping[(mid, aid)].append((pseq, outputs[task][i].item()))

            output[f'{task}_predict_mapping'] = predict_mapping
            output[f'{task}_label_mapping'] = dataset.label_mapping

            # aggregate label and predictions
            outputs = []
            for mid, aid in dataset.label_mapping:
                pos_label, pos_label_domain = dataset.label_mapping[(mid, aid)]

                # get aggregated residue-level scores
                aggregated_pseqs = [d[0] for d in predict_mapping[(mid, aid)]]
                aggregated_scores = [d[1] for d in predict_mapping[(mid, aid)]]

                aseq = dataset.aid2aseq[aid]
                residue_score_sum = np.zeros(len(aseq))
                residue_counts = np.zeros(len(aseq))
                pseq_cand_inds = range(0, len(aseq) - dataset.peptide_window_size + 1, dataset.peptide_stride)
                assert len(pseq_cand_inds) == len(aggregated_scores)

                for idx, i in enumerate(pseq_cand_inds):
                    assert aseq[i: i + dataset.peptide_window_size] == aggregated_pseqs[idx]
                    for j in range(i, i + dataset.peptide_window_size):
                        residue_score_sum[j] += aggregated_scores[idx]
                        residue_counts[j] += 1
                residue_counts[residue_counts == 0] = 1
                residue_level_scores = residue_score_sum / residue_counts
                outputs.append((residue_level_scores, pos_label, pos_label_domain))

            # compute global-view scores
            coverage_list_list, redundancy_list_list, auc_values = [], [], []
            for idx in range(len(outputs)):
                predicts, labels, labels_domain = outputs[idx]
                cleaned_labels = labels[labels_domain <= 1]  # compute only based on test domain)
                cleaned_predicts = predicts[labels_domain <= 1]   # compute only based on test domain)
                coverage_list, redundancy_list = get_coverage_redundancy(cleaned_labels, cleaned_predicts)
                redundancy_sorted, coverage_sorted = zip(*sorted(zip(redundancy_list, coverage_list)))
                auc_score = compute_auc(redundancy_sorted, coverage_sorted)

                coverage_list_list.append(coverage_list)
                redundancy_list_list.append(redundancy_list)
                auc_values.append(auc_score)

        else:
            model_outputs = outputs

            # aggregate label and predictions
            outputs = []
            predict_result = {}
            for i in range(len(dataset)):
                pos_label, pos_label_domain = dataset.dataset[i]['labels']
                residue_level_scores = model_outputs['el'][i].cpu().numpy()
                outputs.append((residue_level_scores, pos_label, pos_label_domain))
                predict_result[(dataset.dataset[i]['aid'], dataset.dataset[i]['mid'])] = \
                    (residue_level_scores, pos_label, pos_label_domain)

            # compute global-view scores
            coverage_list_list, redundancy_list_list, auc_values = [], [], []
            for idx in range(len(outputs)):
                predicts, labels, labels_domain = outputs[idx]
                cleaned_labels = labels[labels_domain <= 1]  # compute only based on test domain)
                cleaned_predicts = predicts[labels_domain <= 1]  # compute only based on test domain)
                coverage_list, redundancy_list = get_coverage_redundancy(cleaned_labels, cleaned_predicts)
                redundancy_sorted, coverage_sorted = zip(*sorted(zip(redundancy_list, coverage_list)))
                auc_score = compute_auc(redundancy_sorted, coverage_sorted)

                coverage_list_list.append(coverage_list)
                redundancy_list_list.append(redundancy_list)
                auc_values.append(auc_score)

            output[f'{task}_predict_result'] = predict_result

        output[f'{task}_coverage'] = coverage_list_list
        output[f'{task}_redundancy'] = redundancy_list_list
        output[f'{task}_auc'] = auc_values

    else:
        raise ValueError("Invalid mode. Choose from 0, 1, or 2.")

    return output


def main(args):
    torch.set_float32_matmul_precision('high')

    # load config
    checkpoint_path = os.path.join(args.checkpoint_dir, args.checkpoint_id, 'config.yaml')
    with open(checkpoint_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config['misc']['gpus'] = [args.device]
    if config['data']['load_structure']:
        assert config['encoder']['structure']['method'] is not None, "structure encoder type must be specified."
        config['data']['structure_input_type'] = config['encoder']['structure']['method']
    else:
        config['data']['structure_input_type'] = None

    if config['data']['scope'] == 'antigen':
        assert args.mode == 2, "Only mode 2 is supported for antigen-based model evaluation."
        batch_size = 1
    else:
        batch_size = 128

    # build model and trainer
    checkpoint_model_path = os.path.join(args.checkpoint_dir, args.checkpoint_id, 'model.ckpt')  # model / model_epoch=029.ckpt (best with core)
    model = EpitopeModel.load_from_checkpoint(checkpoint_model_path, config=config, strict=True)
    trainer = L.Trainer(accelerator="gpu", devices=[args.device])
    assert args.task in model.prediction_heads.keys(), f"The selected checkpoint is not trained for the task '{args.task}'"

    # begin evaluation
    if args.mode == -1:
        eval_mode_list = [0, 1, 2]  # evaluate all modes
    else:
        eval_mode_list = [args.mode]
        
    for eval_mode in eval_mode_list:
        if config['data']['scope'] == 'antigen':
            # test dataset
            dataset = EvalAntigenDataset(
                splits='test',
                data_dir=config['data']['data_dir'],
                esm_dir=config['data']['esm_dir'],
                load_seqfeat=config['data']['load_seqfeat'],
                load_esm=config['data']['load_esm'],
                load_structure=config['data']['load_structure'],
                structure_input_type=config['data']['structure_input_type'],
                diff_nontest_labels=eval_mode == 2,
            )
        else:
            dataset = EvalEpitopeDataset(
                splits='test',
                task=args.task,
                data_dir=config['data']['data_dir'],
                esm_dir=config['data']['esm_dir'],
                load_seqfeat=config['data']['load_seqfeat'],
                load_esm=config['data']['load_esm'],
                load_structure=config['data']['load_structure'],
                structure_input_type=config['data']['structure_input_type'],
                device=args.device,
                peptide_window_size=args.window_size,
                peptide_stride=args.stride,
                antigen_max_length=args.max_length,
                eval_mode=eval_mode,
                diff_nontest_labels=eval_mode == 2
            )

        # evaluate
        output = evaluate(dataset, model, trainer, eval_mode, batch_size=batch_size, scope=config['data']['scope'])

        # prepare save file
        save_file = os.path.join(args.checkpoint_dir, args.checkpoint_id, f'result{eval_mode}_{args.task}.pk')
        with open(save_file, 'wb') as f:
            pickle.dump(output, f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the Epitope Binding Model")
    parser.add_argument("--checkpoint_id", type=str, required=True, help="ID of the model checkpoint to evaluate")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--task", type=str, required=True, choices=['ba', 'el'])
    parser.add_argument("--window_size", type=int, default=9, help="Peptide window size")
    parser.add_argument("--stride", type=int, default=3, help="Peptide stride size")
    parser.add_argument("--max_length", type=int, default=5000, help="Maximum antigen length")
    parser.add_argument("--device", type=int, default=1, help="Device to run the evaluation on")
    parser.add_argument("--mode", type=int, default=-1, choices=[-1, 0, 1, 2], help="Evaluation mode")
    args = parser.parse_args()

    main(args)