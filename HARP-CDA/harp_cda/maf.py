import torch
from torch import nn


def mean_aggregate(values, source, target, size):
    messages = values[source]
    total = values.new_zeros((size, values.shape[1])).index_add_(0, target, messages)
    count = values.new_zeros(size).index_add_(0, target, values.new_ones(target.numel()))
    return total / count.clamp_min(1)[:, None]


class MAF(nn.Module):
    def __init__(self, width, circ_aux, disease_aux):
        super().__init__()
        self.nc, self.nm = circ_aux.shape
        self.nd = disease_aux.shape[0]
        self.to_circ = nn.Linear(width, width, bias=False)
        self.to_disease = nn.Linear(width, width, bias=False)
        self.register_buffer("cm_edges", circ_aux.nonzero(), persistent=False)
        self.register_buffer("dm_edges", disease_aux.nonzero(), persistent=False)
        self.circ_to_mirna = nn.Linear(width, width, bias=False)
        self.disease_to_mirna = nn.Linear(width, width, bias=False)
        self.mirna_to_circ = nn.Linear(width, width, bias=False)
        self.mirna_to_disease = nn.Linear(width, width, bias=False)

    def forward(self, features, visible_pairs):
        circ, disease = features["circRNA"], features["disease"]
        ci, di = visible_pairs.T
        delta_c = mean_aggregate(self.to_circ(disease), di, ci, self.nc)
        delta_d = mean_aggregate(self.to_disease(circ), ci, di, self.nd)
        update_c, update_d = circ + delta_c, disease + delta_d
        c, mc = self.cm_edges.T
        d, md = self.dm_edges.T
        delta_m = (
            mean_aggregate(self.circ_to_mirna(delta_c), c, mc, self.nm)
            + mean_aggregate(self.disease_to_mirna(delta_d), d, md, self.nm)
        )
        update_c = update_c + mean_aggregate(self.mirna_to_circ(delta_m), mc, c, self.nc)
        update_d = update_d + mean_aggregate(self.mirna_to_disease(delta_m), md, d, self.nd)
        return {"circRNA": update_c, "disease": update_d}
