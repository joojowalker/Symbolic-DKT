import torch
import torch.nn as nn

# SymbolicDKT Model with support for LSTM, GRU, BiLSTM, etc.
class SymbolicDKT(nn.Module):
    def __init__(self, num_skills, embed_dim=32, hidden_dim=64, rnn_type="LSTM", bidirectional=False):
        super(SymbolicDKT, self).__init__()
        self.skill_embed = nn.Embedding(num_skills, embed_dim)
        self.rnn_type = rnn_type.upper()
        self.bidirectional = bidirectional

        rnn_input_dim = embed_dim + 1
        rnn_output_dim = hidden_dim * (2 if bidirectional else 1)

        # Choose RNN variant
        if self.rnn_type == "LSTM":
            self.rnn = nn.LSTM(rnn_input_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        elif self.rnn_type == "GRU":
            self.rnn = nn.GRU(rnn_input_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        elif self.rnn_type == "RNN":
            self.rnn = nn.RNN(rnn_input_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        else:
            raise ValueError(f"Unsupported RNN type: {self.rnn_type}")

        self.fc = nn.Linear(rnn_output_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, skill_seq, symbolic_seq):
        embed = self.skill_embed(skill_seq)
        symbolic_seq = symbolic_seq.unsqueeze(2)
        x = torch.cat([embed, symbolic_seq], dim=2)
        h, _ = self.rnn(x)
        out = self.fc(h)
        return self.sigmoid(out.squeeze(-1))


# Symbolic-BKT Initialization Helper (optional use)
def initialize_bkt_states(symbolic_scores, base_p_init=0.2):
    return [min(0.95, base_p_init + 0.5 * s) for s in symbolic_scores]