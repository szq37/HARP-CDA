import torch
from torch import nn


def masked_pool(values, mask, logits):
    weights = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
    return (weights.unsqueeze(-1) * values).sum(dim=-2)


class EvidenceChannel(nn.Module):
    def __init__(self, width, uses_anchor):
        super().__init__()
        self.uses_anchor = uses_anchor
        self.value = nn.Linear(width * (2 if uses_anchor else 1), width)
        self.readout = nn.Linear(width, 1, bias=False)
        self.mirna_query = nn.Linear(width, width, bias=False)
        self.record_query = nn.Linear(width, width, bias=False)
        self.scale = width ** -0.5

    def forward(self, query, mirna, anchors, cases):
        batch = len(cases)
        n_records = max(map(len, cases))
        if not n_records:
            return query.new_zeros(batch)

        records = [record for case in cases for record in case]
        n_mirnas = max(len(record.mirnas) for record in records)
        ids = [list(record.mirnas) + [0] * (n_mirnas - len(record.mirnas))
               for record in records]
        mask = [[j < len(record.mirnas) for j in range(n_mirnas)] for record in records]
        device = query.device
        mirna_ids = torch.tensor(ids, device=device, dtype=torch.long)
        valid = torch.tensor(mask, device=device, dtype=torch.bool)
        values = mirna[mirna_ids]
        if self.uses_anchor:
            other = anchors[torch.tensor([rec.anchor for rec in records], device=device)]
            values = torch.cat((values, other.unsqueeze(1).expand(-1, n_mirnas, -1)), dim=-1)
        values = torch.tanh(self.value(values))
        owners = torch.tensor([i for i, case in enumerate(cases) for _ in case], device=device)
        keys = self.mirna_query(query)[owners].unsqueeze(1)
        mirna_logits = (keys * values).sum(-1) * self.scale
        encoded = masked_pool(values, valid, mirna_logits)

        indices, record_masks, offset = [], [], 0
        for case in cases:
            size = len(case)
            indices.append(list(range(offset + 1, offset + size + 1)) + [0] * (n_records - size + 1))
            record_masks.append([True] * size + [False] * (n_records - size) + [True])
            offset += size

        lookup = torch.cat((encoded.new_zeros((1, encoded.shape[-1])), encoded), dim=0)
        values = lookup[torch.tensor(indices, device=device, dtype=torch.long)]
        valid = torch.tensor(record_masks, device=device, dtype=torch.bool)
        record_logits = (self.record_query(query).unsqueeze(1) * values).sum(-1) * self.scale
        return self.readout(masked_pool(values, valid, record_logits)).squeeze(-1)


class CPER(nn.Module):
    def __init__(self, endpoint_width, mirna_width, width, chunk_size):
        super().__init__()
        self.chunk_size = chunk_size
        self.mirna_project = nn.Linear(mirna_width, width)
        self.disease_project = nn.Linear(endpoint_width, width)
        self.circ_project = nn.Linear(endpoint_width, width)
        self.query = nn.Linear(endpoint_width * 2, width)
        self.channels = nn.ModuleList(
            EvidenceChannel(width, uses_anchor)
            for uses_anchor in (False, True, True))

    def forward(self, features, ci, di, mirna_feat, routes):
        circ, dis = features["circRNA"], features["disease"]
        mirna = self.mirna_project(mirna_feat)
        anchors = (None, self.disease_project(dis), self.circ_project(circ))
        query = torch.tanh(self.query(torch.cat((circ[ci], dis[di]), dim=-1)))
        scores = []
        for start in range(0, len(ci), self.chunk_size):
            end = start + self.chunk_size
            channels = [channel(query[start:end], mirna, anchor, cases[start:end])
                        for channel, anchor, cases in zip(self.channels, anchors, routes)]
            scores.append(channels[0] + channels[1] + channels[2])
        return torch.cat(scores)
