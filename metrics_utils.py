import os
import torch
import matplotlib.pyplot as plt
import shap
import csv
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score


def save_training_curves(train_losses_dkt=None, val_losses_dkt=None, save_path="Results/training_loss_comparison.png"):
    plt.figure(figsize=(10, 6))
    epochs = np.arange(1, len(train_losses_dkt) + 1)

    if train_losses_dkt is not None:
        plt.plot(epochs, train_losses_dkt, marker='s', linestyle='--', linewidth=2, markersize=6, label='Train Loss')

    if val_losses_dkt is not None:
        plt.plot(epochs, val_losses_dkt, marker='s', linestyle='--', linewidth=2, markersize=6, label='Validation Loss')

    plt.title("Training Loss Over Epochs", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"[Plot] Training curves saved to {save_path}")


def run_shap_analysis_dkt(model, skill_seqs, symbolic_seqs, device, save_path="Results/shap_beeswarm_symbolic_dkt.png"):
    model.eval()
    max_len = 50
    N = min(100, len(skill_seqs))

    flattened = []
    for i in range(N):
        skills = skill_seqs[i][:max_len]
        symbols = symbolic_seqs[i][:max_len]

        padded_skills = torch.nn.functional.pad(skills, (0, max_len - len(skills)), value=0)
        padded_syms = torch.nn.functional.pad(symbols, (0, max_len - len(symbols)), value=0.0)

        flat = []
        for t in range(max_len):
            flat.append(float(padded_skills[t]))
            flat.append(float(padded_syms[t]))
        flattened.append(flat)

    X_np = np.array(flattened)

    feature_names = []
    for t in range(max_len):
        feature_names.append(f"skill_t={t}")
        feature_names.append(f"symbolic_t={t}")

    def model_forward(flat_X):
        flat_X = torch.tensor(flat_X, dtype=torch.float32).to(device)
        skills = flat_X[:, 0::2].long()
        symbols = flat_X[:, 1::2]
        with torch.no_grad():
            out = model(skills, symbols)
        return out[:, -1].cpu().numpy()

    masker = shap.maskers.Independent(X_np)
    explainer = shap.Explainer(model_forward, masker, feature_names=feature_names)
    shap_values = explainer(X_np)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 12))
    shap.plots.beeswarm(shap_values, max_display=40, show=False)
    plt.title("SHAP Feature Importance (Symbolic-DKT)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[SHAP] Beeswarm plot saved to {save_path}")


def evaluate_symbolic_dkt(model, test_loader, device, save_path="Results/symbolic_dkt_eval_results.csv"):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for skills, symbols, labels in test_loader:
            skills, symbols, labels = skills.to(device), symbols.to(device), labels.to(device)
            output = model(skills, symbols)
            mask = labels != -1
            all_labels.extend(labels[mask].cpu().numpy())
            all_preds.extend(output[mask].cpu().numpy())

    all_labels = np.array(all_labels).astype(int)
    all_preds = np.array(all_preds)
    binary_preds = (all_preds > 0.5).astype(int)

    acc = accuracy_score(all_labels, binary_preds)
    auc = roc_auc_score(all_labels, all_preds)
    prec = precision_score(all_labels, binary_preds)
    rec = recall_score(all_labels, binary_preds)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Accuracy", acc])
        writer.writerow(["AUC", auc])
        writer.writerow(["Precision", prec])
        writer.writerow(["Recall", rec])
    print(f"[Metrics] Symbolic-DKT metrics saved to {save_path}")

    return acc, auc, prec, rec


def evaluate_symbolic_bkt(symbolic_scores, true_labels, save_path="Results/symbolic_bkt_eval_results.csv"):
    preds = (np.array(symbolic_scores) > 0.5).astype(int)
    labels = np.array(true_labels).astype(int)

    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, symbolic_scores)
    prec = precision_score(labels, preds)
    rec = recall_score(labels, preds)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Accuracy", acc])
        writer.writerow(["AUC", auc])
        writer.writerow(["Precision", prec])
        writer.writerow(["Recall", rec])
    print(f"[Metrics] Symbolic-BKT metrics saved to {save_path}")

    return acc, auc, prec, rec