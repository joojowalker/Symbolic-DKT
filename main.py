import os
import json
import torch
from glob import glob
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from data_preprocessing import *
from models import SymbolicDKT
from train import train_symbolic_dkt_with_early_stopping
from metrics_utils import *

# Supported datasets and paths
datasets = {
    "assistments": "datasets/assistments_2009_2010.csv",
    "skill_builders": "datasets/2015_100_skill_builders_main_problems.csv"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for dataset_name, csv_path in datasets.items():
    print(f"\nPreprocessing dataset: {dataset_name}")
    df, skill_id_map, prerequisites, prerequisite_counts = load_and_prepare_data(csv_path)
    df = compute_symbolic_scores(df, prerequisites, prerequisite_counts)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    train_data = prepare_symbolic_dkt_sequences(train_df, skill_id_map)
    test_data = prepare_symbolic_dkt_sequences(test_df, skill_id_map)

    # Match all config files for this dataset
    config_files = glob(f"config/{dataset_name}_*.json")

    for cfg_path in config_files:
        config_name = os.path.basename(cfg_path).replace(".json", "")
        print(f"\nRunning config: {config_name}")

        with open(cfg_path) as f:
            config = json.load(f)

        # Dataloaders
        train_loader = DataLoader(
            SymbolicDKTDataset(*train_data),
            batch_size=config["batch_size"],
            shuffle=True,
            collate_fn=collate_fn_symbolic
        )
        test_loader = DataLoader(
            SymbolicDKTDataset(*test_data),
            batch_size=config["batch_size"],
            collate_fn=collate_fn_symbolic
        )

        # Build model
        rnn_type = config.get("rnn_type", "LSTM")
        bidirectional = rnn_type.lower().startswith("bi")
        rnn_type_clean = rnn_type.replace("Bi", "")

        model = SymbolicDKT(
            num_skills=len(skill_id_map),
            embed_dim=config.get("embed_dim", 32),
            hidden_dim=config.get("hidden_dim", 64),
            rnn_type=rnn_type_clean,
            bidirectional=bidirectional
        ).to(device)

        # Train + early stopping
        train_losses, val_losses = train_symbolic_dkt_with_early_stopping(
            model, train_loader, test_loader, config, device
        )

        os.makedirs(f"results/{dataset_name}", exist_ok=True)
        save_training_curves(
            train_losses, val_losses,
            save_path=f"results/{dataset_name}/training_{config_name}.png"
        )

        # Evaluation
        eval_path_dkt = f"results/{dataset_name}/{config_name}_eval_results.csv"
        evaluate_symbolic_dkt(model, test_loader, device, save_path=eval_path_dkt)

    # Evaluate Symbolic-BKT baseline once per dataset
    evaluate_symbolic_bkt(
        df["symbolic_score"], df["correct"],
        save_path=f"results/{dataset_name}/symbolic_bkt_eval_results.csv"
    )

    # SHAP analysis (from full df)
    print(f"SHAP analysis on {dataset_name}")
    skill_seqs, symbolic_seqs, _ = prepare_symbolic_dkt_sequences(df, skill_id_map)
    run_shap_analysis_dkt(
        model, skill_seqs, symbolic_seqs, device,
        save_path=f"results/{dataset_name}/shap_beeswarm.png"
    )

print("\nAll models across all datasets have been processed.")