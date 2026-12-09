import dgl
import dgl.function as fn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttentionFusion(nn.Module):
    def __init__(self, hidden_dim):
        super(BahdanauAttentionFusion, self).__init__()

        self.W_1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.v = nn.Linear(hidden_dim, 1, bias=True)

        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.W_1.weight)
        nn.init.xavier_uniform_(self.W_2.weight)
        nn.init.xavier_uniform_(self.v.weight)
        nn.init.zeros_(self.W_1.bias)
        nn.init.zeros_(self.W_2.bias)
        nn.init.zeros_(self.v.bias)

    def forward(self, message1, message2):
        proj_msg1 = self.W_1(message1)
        proj_msg2 = self.W_2(message2)

        energy1 = self.v(torch.tanh(proj_msg1)).squeeze(-1)
        energy2 = self.v(torch.tanh(proj_msg2)).squeeze(-1)

        energies = torch.stack([energy1, energy2], dim=1)
        attention_weights = F.softmax(energies, dim=1)

        fused_message = (attention_weights[:, 0:1] * message1 +
                        attention_weights[:, 1:2] * message2)

        return fused_message

class NodeToHyperedgeLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads):
        super(NodeToHyperedgeLayer, self).__init__()

        self.num_heads = num_heads
        self.out_dim = out_dim

        self.W_Q = nn.Linear(in_dim, out_dim)
        self.W_K = nn.Linear(in_dim, out_dim)
        self.W_V = nn.Linear(in_dim, out_dim)

        self._init_parameters()

    def _init_parameters(self):
        for linear in [self.W_Q, self.W_K, self.W_V]:
            nn.init.xavier_uniform_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    def forward(self, g, feat):
        with g.local_scope():
            if isinstance(feat, tuple):
                h_src, h_dst = feat
            else:
                h_src = feat
                h_dst = feat

            Q = self.W_Q(h_dst).view(-1, self.num_heads, self.out_dim // self.num_heads)
            K = self.W_K(h_src).view(-1, self.num_heads, self.out_dim // self.num_heads)
            V = self.W_V(h_src).view(-1, self.num_heads, self.out_dim // self.num_heads)

            g.dstdata['Q'] = Q
            g.srcdata['K'] = K
            g.srcdata['V'] = V

            g.apply_edges(fn.u_dot_v('K', 'Q', 'score'))
            g.edata['score'] = g.edata['score'] / np.sqrt(self.out_dim // self.num_heads)

            g.edata['a'] = dgl.ops.edge_softmax(g, g.edata['score'])

            g.update_all(
                fn.u_mul_e('V', 'a', 'm'),
                fn.sum('m', 'h'))

            h_out = g.dstdata['h'].view(-1, self.out_dim)

            return h_out

class HyperedgeToNodeLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads):
        super(HyperedgeToNodeLayer, self).__init__()

        self.num_heads = num_heads
        self.out_dim = out_dim

        self.W_Q = nn.Linear(in_dim, out_dim)
        self.W_K = nn.Linear(in_dim, out_dim)
        self.W_V = nn.Linear(in_dim, out_dim)
        self._init_parameters()

    def _init_parameters(self):
        for linear in [self.W_Q, self.W_K, self.W_V]:
            nn.init.xavier_uniform_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    def forward(self, g, feat):
        with g.local_scope():
            if isinstance(feat, tuple):
                h_src, h_dst = feat
            else:
                h_src = feat
                h_dst = feat

            Q = self.W_Q(h_dst).view(-1, self.num_heads, self.out_dim // self.num_heads)
            K = self.W_K(h_src).view(-1, self.num_heads, self.out_dim // self.num_heads)
            V = self.W_V(h_src).view(-1, self.num_heads, self.out_dim // self.num_heads)

            g.dstdata['Q'] = Q
            g.srcdata['K'] = K
            g.srcdata['V'] = V

            g.apply_edges(fn.u_dot_v('K', 'Q', 'score'))
            g.edata['score'] = g.edata['score'] / np.sqrt(self.out_dim // self.num_heads)
            g.edata['a'] = dgl.ops.edge_softmax(g, g.edata['score'])

            g.update_all(
                fn.u_mul_e('V', 'a', 'm'),
                fn.sum('m', 'h'))

            h_out = g.dstdata['h'].view(-1, self.out_dim)

            return h_out

class TypeAwareHypergraphLayer(nn.Module):
    def __init__(self, device, in_dim, out_dim, num_heads, dropout):
        super(TypeAwareHypergraphLayer, self).__init__()
        self.device = device
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads

        self.node_to_edge_layers = nn.ModuleDict({
            'circRNA-miRNA': NodeToHyperedgeLayer(in_dim, out_dim, num_heads),
            'disease-miRNA': NodeToHyperedgeLayer(in_dim, out_dim, num_heads),
        })

        self.edge_to_node_layers = nn.ModuleDict({
            'miRNA-circRNA': HyperedgeToNodeLayer(out_dim, out_dim, num_heads),
            'miRNA-disease': HyperedgeToNodeLayer(out_dim, out_dim, num_heads),
        })

        self.bahdanau_fusion_miRNA = BahdanauAttentionFusion(out_dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm1 = nn.LayerNorm(out_dim)
        self.layer_norm2 = nn.LayerNorm(out_dim)

    def forward(self, g, node_feats):
        edge_feats = {}

        if 'miRNA' in node_feats:
            num_mirnas = node_feats['miRNA'].shape[0]
            miRNA_messages_from_circRNA = node_feats['miRNA'].new_zeros((num_mirnas, self.out_dim))
            miRNA_messages_from_disease = node_feats['miRNA'].new_zeros((num_mirnas, self.out_dim))

            has_circRNA_connection = torch.zeros(num_mirnas, dtype=torch.bool).to(self.device)
            has_disease_connection = torch.zeros(num_mirnas, dtype=torch.bool).to(self.device)

            if 'circRNA-miRNA' in g.etypes and g.num_edges('circRNA-miRNA') > 0:
                subg = g['circRNA-miRNA']
                _, miRNA_indices = subg.edges()
                unique_miRNA_indices = torch.unique(miRNA_indices)
                has_circRNA_connection.index_fill_(0, unique_miRNA_indices.long(), True)

                miRNA_msg = self.node_to_edge_layers['circRNA-miRNA'](
                    subg, (node_feats['circRNA'], node_feats['miRNA']))

                if miRNA_msg is not None:
                    miRNA_messages_from_circRNA = miRNA_msg

            if 'disease-miRNA' in g.etypes and g.num_edges('disease-miRNA') > 0:
                subg = g['disease-miRNA']
                _, miRNA_indices = subg.edges()
                unique_miRNA_indices = torch.unique(miRNA_indices)
                has_disease_connection.index_fill_(0, unique_miRNA_indices.long(), True)

                miRNA_msg = self.node_to_edge_layers['disease-miRNA'](
                    subg, (node_feats['disease'], node_feats['miRNA']))

                if miRNA_msg is not None:
                    miRNA_messages_from_disease = miRNA_msg

            miRNA_final_messages = node_feats['miRNA'].new_zeros((num_mirnas, self.out_dim))

            both_connected = has_circRNA_connection & has_disease_connection
            if both_connected.any():
                miRNA_final_messages[both_connected] = self.bahdanau_fusion_miRNA(
                    miRNA_messages_from_circRNA[both_connected],
                    miRNA_messages_from_disease[both_connected])

            only_circRNA = has_circRNA_connection & ~has_disease_connection
            if only_circRNA.any():
                miRNA_final_messages[only_circRNA] = miRNA_messages_from_circRNA[only_circRNA]

            only_disease = ~has_circRNA_connection & has_disease_connection
            if only_disease.any():
                miRNA_final_messages[only_disease] = miRNA_messages_from_disease[only_disease]

            edge_feats['miRNA'] = miRNA_final_messages

        if 'miRNA' in edge_feats and 'miRNA' in node_feats:
            edge_feats['miRNA'] = self.layer_norm1(
                node_feats['miRNA'] + self.dropout(F.gelu(edge_feats['miRNA'])))

        edge_feats['circRNA'] = node_feats['circRNA']
        edge_feats['disease'] = node_feats['disease']

        new_node_feats = {}

        if 'circRNA' in node_feats:
            num_circrnas = node_feats['circRNA'].shape[0]
            circRNA_messages = torch.zeros(num_circrnas, self.out_dim).to(self.device)

            if 'miRNA-circRNA' in g.etypes and g.num_edges('miRNA-circRNA') > 0:
                subg = g['miRNA-circRNA']
                circRNA_msg = self.edge_to_node_layers['miRNA-circRNA'](
                    subg, (edge_feats['miRNA'], edge_feats['circRNA']))

                if circRNA_msg is not None:
                    circRNA_messages = circRNA_msg

            new_node_feats['circRNA'] = circRNA_messages

        if 'disease' in node_feats:
            num_diseases = node_feats['disease'].shape[0]
            disease_messages = torch.zeros(num_diseases, self.out_dim).to(self.device)

            if 'miRNA-disease' in g.etypes and g.num_edges('miRNA-disease') > 0:
                subg = g['miRNA-disease']
                disease_msg = self.edge_to_node_layers['miRNA-disease'](
                    subg, (edge_feats['miRNA'], edge_feats['disease']))

                if disease_msg is not None:
                    disease_messages = disease_msg

            new_node_feats['disease'] = disease_messages

        if 'circRNA' in new_node_feats and 'circRNA' in node_feats:
            new_node_feats['circRNA'] = self.layer_norm2(
                node_feats['circRNA'] + self.dropout(F.gelu(new_node_feats['circRNA'])))

        if 'disease' in new_node_feats and 'disease' in node_feats:
            new_node_feats['disease'] = self.layer_norm2(
                node_feats['disease'] + self.dropout(F.gelu(new_node_feats['disease'])))

        new_node_feats['miRNA'] = edge_feats.get('miRNA', node_feats.get('miRNA'))

        return new_node_feats

class TAHE(nn.Module):

    def __init__(self, device, in_dim, hidden_dim, out_dim, num_heads, num_layers, dropout):
        super(TAHE, self).__init__()

        self.input_projs = nn.ModuleDict({
            'circRNA': nn.Linear(in_dim, hidden_dim),
            'disease': nn.Linear(in_dim, hidden_dim),
            'miRNA': nn.Linear(in_dim, hidden_dim),
        })

        self.layers = nn.ModuleList([
            TypeAwareHypergraphLayer(device, hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.output_projs = nn.ModuleDict({
            'circRNA': nn.Linear(hidden_dim, out_dim),
            'disease': nn.Linear(hidden_dim, out_dim),
        })

        self._init_parameters()

    def _init_parameters(self):
        for proj_dict in [self.input_projs, self.output_projs]:
            for proj in proj_dict.values():
                nn.init.xavier_uniform_(proj.weight)
                nn.init.zeros_(proj.bias)

    def forward(self, g):
        h = {kind: self.input_projs[kind](g.nodes[kind].data['feat'])
             for kind in self.input_projs}

        for layer in self.layers:
            h = layer(g, h)

        out_feats = {
            'circRNA': self.output_projs['circRNA'](h['circRNA']),
            'disease': self.output_projs['disease'](h['disease'])
        }

        return out_feats
