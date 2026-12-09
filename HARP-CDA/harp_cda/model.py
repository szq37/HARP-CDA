import dgl
import torch
from torch import nn

from .cper import CPER
from .maf import MAF
from .paths import FoldGraph
from .scoring import EndpointScorer
from .tahe import TAHE


def advance_initializer(before_scorer):
    if before_scorer:
        for in_width, out_width in ((64, 64), (64, 128)):
            layer = nn.Linear(in_width, out_width)
            nn.init.xavier_uniform_(layer.weight)
    else:
        tokens = [torch.randn(1, width) for width in (128, 128, 64, 64)]
        for token in tokens:
            nn.init.xavier_normal_(token)


class HARPCDA(nn.Module):
    def __init__(self, train_positive, circ_aux, disease_aux, embeddings, device):
        super().__init__()
        self.paths = FoldGraph(train_positive, circ_aux, disease_aux)
        cm = torch.as_tensor(circ_aux, device=device)
        dm = torch.as_tensor(disease_aux, device=device)
        c, mc = cm.nonzero().T
        d, md = dm.nonzero().T
        self.graph = dgl.heterograph({
            ("circRNA", "circRNA-miRNA", "miRNA"): (c, mc),
            ("miRNA", "miRNA-circRNA", "circRNA"): (mc, c),
            ("disease", "disease-miRNA", "miRNA"): (d, md),
            ("miRNA", "miRNA-disease", "disease"): (md, d),
        }, num_nodes_dict={kind: len(values) for kind, values in embeddings.items()})
        for kind, values in embeddings.items():
            self.register_buffer(f"{kind}_embeddings", torch.as_tensor(values, device=device))
        self.tahe = TAHE(device, 128, 64, 64, 4, 3, 0.2)
        advance_initializer(before_scorer=True)
        self.scorer = EndpointScorer(64, 64, 0.2)
        advance_initializer(before_scorer=False)
        with torch.random.fork_rng(devices=[]):
            self.maf = MAF(64, cm, dm)
            self.cper = CPER(64, 128, 32, 8)

    def forward(self, candidates):
        pairs = self.paths.validate_pairs(candidates.detach().cpu().numpy())
        visible = self.paths.visible(pairs, self.training)
        edges = torch.as_tensor(visible.pairs, device=candidates.device, dtype=torch.long).reshape(-1, 2)
        routes = self.paths.paths(pairs, visible)
        with self.graph.local_scope():
            for kind in self.graph.ntypes:
                self.graph.nodes[kind].data["feat"] = getattr(self, f"{kind}_embeddings")
            features = self.maf(self.tahe(self.graph), edges)
        ci, di = candidates.T
        base = self.scorer(features["circRNA"][ci], features["disease"][di])
        evidence = self.cper(features, ci, di, self.miRNA_embeddings, routes)
        return torch.sigmoid(base + evidence)
