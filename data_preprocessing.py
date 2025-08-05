import pandas as pd
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict


def load_and_prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    dataset_name = csv_path.lower()

    # 1. Adapt schema based on dataset
    if "assistments" in dataset_name:
        df = df.rename(columns={
            "order_id": "timestamp",
            "user_id": "student_id",
            "list_skill_ids": "skill",
            "correct": "correct"
        })
        required_cols = ["student_id", "timestamp", "skill", "correct"]

    elif "skill_builder" in dataset_name or "2015" in dataset_name:
        df = df.rename(columns={
            "user_id": "student_id",
            "log_id": "timestamp",
            "sequence_id": "skill",
            "correct": "correct"
        })
        required_cols = ["student_id", "timestamp", "skill", "correct"]

    else:
        raise ValueError(f"Unknown dataset schema: {csv_path}")

    # 2. Clean and preprocess
    df = df[required_cols].dropna()
    df.drop_duplicates(inplace=True)
    df['timestamp'] = df['timestamp'].astype(int)
    df = df[df['skill'].apply(lambda x: ';' not in str(x))]
    df['skill'] = df['skill'].astype(int)
    df['correct'] = df['correct'].astype(int)

    # 3. Normalize skill IDs
    skill_id_map = {k: i for i, k in enumerate(df['skill'].unique())}
    df['list_skill_ids'] = df['skill'].map(skill_id_map)

    # 4. Infer prerequisite graph from transitions
    prerequisite_counts = defaultdict(int)
    for student_id, group in df.groupby("student_id"):
        skills_seq = group.sort_values("timestamp")['list_skill_ids'].tolist()
        for i in range(len(skills_seq) - 1):
            pre, post = skills_seq[i], skills_seq[i + 1]
            if pre != post:
                prerequisite_counts[(pre, post)] += 1

    threshold = 5
    prerequisites = defaultdict(list)
    for (pre, post), count in prerequisite_counts.items():
        if count >= threshold:
            prerequisites[post].append(pre)

    return df, skill_id_map, prerequisites, prerequisite_counts


def compute_symbolic_scores(df, prerequisites, prerequisite_counts):
    # Mean correctness per student-skill
    mastery_matrix = df.groupby(['student_id', 'list_skill_ids'])['correct'].mean().unstack(fill_value=np.nan)

    symbolic_scores = []
    for _, row in df.iterrows():
        student = row['student_id']
        skill = row['list_skill_ids']
        prereqs = prerequisites.get(skill, [])

        if not prereqs:
            symbolic_scores.append(1.0)
            continue

        scores = []
        for prereq in prereqs:
            try:
                score = mastery_matrix.at[student, prereq]
                scores.append(score if not np.isnan(score) else 0.5)
            except KeyError:
                scores.append(0.5)

        symbolic_scores.append(np.mean(scores) if scores else 0.5)

    df['symbolic_score'] = symbolic_scores
    return df


def prepare_symbolic_dkt_sequences(df, skill_id_map):
    skill_sequences = []
    symbolic_sequences = []
    label_sequences = []

    for _, group in df.groupby('student_id'):
        sorted_group = group.sort_values("timestamp")
        skill_seq = torch.tensor(sorted_group["list_skill_ids"].tolist(), dtype=torch.long)
        symb_seq = torch.tensor(sorted_group["symbolic_score"].tolist(), dtype=torch.float32)
        label_seq = torch.tensor(sorted_group["correct"].tolist(), dtype=torch.float32)

        skill_sequences.append(skill_seq)
        symbolic_sequences.append(symb_seq)
        label_sequences.append(label_seq)

    return skill_sequences, symbolic_sequences, label_sequences


def collate_fn_symbolic(batch):
    skill_seqs, symb_seqs, label_seqs = zip(*batch)
    return (
        pad_sequence(skill_seqs, batch_first=True),
        pad_sequence(symb_seqs, batch_first=True),
        pad_sequence(label_seqs, batch_first=True)
    )


class SymbolicDKTDataset(torch.utils.data.Dataset):
    def __init__(self, skill_seqs, symb_seqs, label_seqs):
        self.skill_seqs = skill_seqs
        self.symb_seqs = symb_seqs
        self.label_seqs = label_seqs

    def __len__(self):
        return len(self.skill_seqs)

    def __getitem__(self, idx):
        return self.skill_seqs[idx], self.symb_seqs[idx], self.label_seqs[idx]
