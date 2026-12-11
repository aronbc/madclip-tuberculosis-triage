import os
import sys
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import transforms
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    f1_score, classification_report
)

# Añadir MadCLIP al path para importar arquitectura y utilidades
MADCLIP_ROOT = Path(__file__).resolve().parent.parent / "MadCLIP"
sys.path.insert(0, str(MADCLIP_ROOT))

from CLIP.clip import create_model
from CLIP.adapter_shared import CLIP_Inplanted
from Prompt.promptChooser import PromptChooser
from dataset.medical_few import MedDataset, CLASS_INDEX
from loss import Loss_detection

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def build_eval_args(obj_name, data_path="data/processed_cascade/", img_size=240,
                    shot=16, iterate=0, text_mood="learnable_all"):
    parser = argparse.ArgumentParser()
    args = parser.parse_args([])
    args.model_name = "ViT-L-14-336"
    args.pretrain = "openai"
    args.obj = obj_name
    args.data_path = data_path
    args.img_size = img_size
    args.shot = shot
    args.iterate = iterate
    args.text_mood = text_mood
    args.contrast_mood = "yes"
    args.dec_type = "mean"
    args.loss_type = "sigmoid"
    args.visionA = "MFCFC"
    args.features_list = [6, 12, 18, 24]
    args.learning_rate = 0.001
    return args


def load_madclip_checkpoint(ckpt_path, obj_name, text_mood="learnable_all", img_size=240, clip_model=None):
    args = build_eval_args(obj_name=obj_name, img_size=img_size, text_mood=text_mood)
    if clip_model is None:
        clip_model = create_model(
            model_name=args.model_name, img_size=args.img_size,
            device=DEVICE, pretrained=args.pretrain, require_pretrained=True
        )
        clip_model.to(DEVICE).eval()

    model = CLIP_Inplanted(args, clip_model=clip_model).to(DEVICE)
    text_chooser = PromptChooser(clip_model, args, DEVICE)
    loss_det = Loss_detection(args=args, device=DEVICE, loss_type=args.loss_type, dec_type=args.dec_type)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.normal_det_adapters.load_state_dict(ckpt["normal_det_adapters"])
    model.abnormal_det_adapters.load_state_dict(ckpt["abnormal_det_adapters"])

    if text_mood == "fix" and "text_features_fix" in ckpt:
        text_chooser.text_features_fix = ckpt["text_features_fix"].to(DEVICE)
    elif text_mood == "learnable_all":
        text_chooser.prompt_maker_normal.load_state_dict(ckpt["prompt_maker_normal"])
        text_chooser.prompt_maker_abnormal.load_state_dict(ckpt["prompt_maker_abnormal"])
    elif "prompt_maker_abnormal" in ckpt:
        text_chooser.prompt_maker_abnormal.load_state_dict(ckpt["prompt_maker_abnormal"])

    model.eval()
    text_chooser.eval()
    return clip_model, model, text_chooser, loss_det, args


@torch.no_grad()
def evaluate_single_filter(ckpt_path, obj_name, text_mood="learnable_all", batch_size=8):
    clip_model, model, text_chooser, loss_det, args = load_madclip_checkpoint(
        ckpt_path, obj_name, text_mood=text_mood
    )
    dataset = MedDataset(args.data_path, obj_name, args.img_size, args.shot, args.iterate)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    text_features = text_chooser()
    has_masks = CLASS_INDEX[obj_name] > 0

    y_true, det_scores, seg_max_scores = [], [], []
    pred_maps, gt_masks = [], []

    for img, y, mask in loader:
        img = img.to(DEVICE)
        with torch.cuda.amp.autocast():
            _, det_model, seg_model = model(img, text_features)

            det_batch = 0
            for layer_out in det_model:
                det_batch += loss_det.validation(layer_out)
            det_scores.extend(det_batch.cpu().numpy())

            if has_masks:
                layer_maps = []
                for seg_out in seg_model:
                    seg_sync = loss_det.sync_AS(seg_out)
                    amap = 0.5 * (1.0 - seg_sync[:, 0, :, :]) + 0.5 * seg_sync[:, 1, :, :]
                    layer_maps.append(amap.cpu().numpy())
                score_map = np.mean(np.stack(layer_maps), axis=0)
                pred_maps.extend(score_map)
                seg_max_scores.extend(score_map.reshape(score_map.shape[0], -1).max(axis=1))
                gt_masks.extend((mask.squeeze(1).numpy() > 0.5).astype(np.uint8))

        y_true.extend(y.numpy())

    y_true = np.array(y_true)
    raw_scores = np.array(seg_max_scores if has_masks else det_scores)
    probs = (raw_scores - raw_scores.min()) / (1e-8 + raw_scores.max() - raw_scores.min())

    # Umbral óptimo por índice de Youden (maximiza Sensibilidad + Especificidad - 1)
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    best_idx = np.argmax(tpr - fpr)
    best_thresh = float(thresholds[best_idx])
    y_pred = (probs >= best_thresh).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        "Filtro": obj_name,
        "AUC_ROC": round(float(roc_auc_score(y_true, probs)), 4),
        "Sensibilidad": round(float(tp / (tp + fn + 1e-8)), 4),
        "Especificidad": round(float(tn / (tn + fp + 1e-8)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred)), 4),
        "Umbral_Optimo": round(best_thresh, 4),
    }

    if has_masks:
        pred_maps = np.array(pred_maps)
        pred_maps_norm = (pred_maps - pred_maps.min()) / (1e-8 + pred_maps.max() - pred_maps.min())
        gt_masks = np.array(gt_masks)

        metrics["pAUC"] = round(float(roc_auc_score(gt_masks.flatten(), pred_maps_norm.flatten())), 4)

        # Métricas espaciales sobre los casos positivos con máscara anotada
        pos_idx = np.where(y_true == 1)[0]
        dices, ious, hotspots = [], [], []
        for idx in pos_idx:
            gt_m = gt_masks[idx]
            if gt_m.sum() == 0:
                continue
            pmap = pred_maps_norm[idx]
            # Hot-spot / Pointing Game: ¿el punto más caliente cae dentro de la caja?
            max_yx = np.unravel_index(np.argmax(pmap), pmap.shape)
            hotspots.append(int(gt_m[max_yx] == 1))

            # Binarización adaptativa en percentil 90 del mapa de calor
            bin_p = (pmap >= np.percentile(pmap, 90)).astype(np.uint8)
            inter = np.logical_and(bin_p, gt_m).sum()
            union = np.logical_or(bin_p, gt_m).sum()
            dices.append((2.0 * inter) / (bin_p.sum() + gt_m.sum() + 1e-8))
            ious.append(inter / (union + 1e-8))

        metrics["Hotspot_Acc"] = round(float(np.mean(hotspots)), 4)
        metrics["Dice"] = round(float(np.mean(dices)), 4)
        metrics["IoU"] = round(float(np.mean(ious)), 4)

    return metrics, probs, pred_maps_norm if has_masks else None, y_true