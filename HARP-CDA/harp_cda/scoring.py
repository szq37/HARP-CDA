import torch
import torch.nn as nn


class EndpointScorer(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout):
        super(EndpointScorer, self).__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Linear(hidden_dim // 2, 1))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _multiple_operator(self, a, b):
        return a * b

    def _rotate_operator(self, a, b):
        a_re, a_im = a.chunk(2, dim=-1)
        b_re, b_im = b.chunk(2, dim=-1)
        message_re = a_re * b_re - a_im * b_im
        message_im = a_re * b_im + a_im * b_re
        message = torch.cat([message_re, message_im], dim=-1)
        return message

    def forward(self, circRNA_embeds, disease_embeds):
        m_result = self._multiple_operator(circRNA_embeds, disease_embeds)
        r_result = self._rotate_operator(circRNA_embeds, disease_embeds)
        combined = torch.cat([circRNA_embeds, disease_embeds, m_result, r_result], dim=1)

        scores = self.mlp(combined).squeeze(-1)

        return scores
