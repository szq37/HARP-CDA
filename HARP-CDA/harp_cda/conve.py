import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


RELATIONS = (("circRNA", "miRNA"), ("disease", "miRNA"))


class ConvE(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim, input_dropout, hidden_dropout, feature_map_dropout, channels, kernel_size, use_bias=True):
        super(ConvE, self).__init__()

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim

        self.embedding_height = 16
        self.embedding_width = embedding_dim // self.embedding_height
        assert self.embedding_height * self.embedding_width == embedding_dim

        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)

        self.input_dropout = nn.Dropout(input_dropout)
        self.hidden_dropout = nn.Dropout(hidden_dropout)
        self.feature_map_dropout = nn.Dropout2d(feature_map_dropout)

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=channels,
            kernel_size=(kernel_size, kernel_size),
            stride=1,
            padding=1,
            bias=use_bias
        )

        self.bn0 = nn.BatchNorm2d(1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm1d(embedding_dim)

        input_height = 2 * self.embedding_height
        input_width = self.embedding_width

        padding = 1
        stride = 1

        conv_height = ((input_height + 2 * padding - kernel_size) // stride) + 1
        conv_width = ((input_width + 2 * padding - kernel_size) // stride) + 1

        self.flattened_size = channels * conv_height * conv_width

        self.fc = nn.Linear(self.flattened_size, embedding_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.entity_embeddings.weight)
        nn.init.xavier_uniform_(self.relation_embeddings.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.xavier_uniform_(self.conv1.weight)

    def forward(self, head_idx, relation_idx, tail_idx=None):
        batch_size = head_idx.shape[0]

        head_emb = self.entity_embeddings(head_idx)
        relation_emb = self.relation_embeddings(relation_idx)

        head_emb = head_emb.view(batch_size, 1, self.embedding_height, self.embedding_width)
        relation_emb = relation_emb.view(batch_size, 1, self.embedding_height, self.embedding_width)

        stacked = torch.cat([head_emb, relation_emb], dim=2)
        stacked = self.bn0(stacked)
        stacked = self.input_dropout(stacked)

        x = self.conv1(stacked)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_dropout(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        x = self.hidden_dropout(x)
        x = self.bn2(x)
        x = F.relu(x)

        if tail_idx is not None:
            tail_emb = self.entity_embeddings(tail_idx)
            scores = torch.sum(x * tail_emb, dim=1)
        else:
            scores = torch.mm(x, self.entity_embeddings.weight.t())

        return scores

    def get_embeddings(self):
        return self.entity_embeddings.weight.detach()


def batches(length, limit):
    order = np.random.permutation(length)
    chunks = [order[i:i + limit] for i in range(0, length, limit)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate(chunks[-2:])
        chunks.pop()
    return chunks


def pretrain(masks, edges, device, epochs, output, fingerprint, seed):

    compact = {}
    offset = 0
    for kind, mask in masks.items():
        indices = np.full(len(mask), -1, dtype=np.int64)
        indices[mask] = np.arange(offset, offset + int(mask.sum()))
        compact[kind] = indices
        offset += int(mask.sum())

    tasks = []
    for (head, tail), links in zip(RELATIONS, edges):
        for h_type, t_type, pairs in ((head, tail, links), (tail, head, links[:, ::-1])):
            h_ids, h_row = np.unique(compact[h_type][pairs[:, 0]], return_inverse=True)
            t_ids = compact[t_type][masks[t_type]]
            t_col = np.searchsorted(t_ids, compact[t_type][pairs[:, 1]])
            labels = np.zeros((len(h_ids), len(t_ids)), dtype=np.float32)
            labels[h_row, t_col] = 1.0
            tasks.append((torch.as_tensor(h_ids, device=device),
                          torch.as_tensor(t_ids, device=device),
                          torch.as_tensor(labels, device=device)))

    model = ConvE(offset, len(tasks), 128, 0.2, 0.3, 0.2, 32, 3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    print(f'ConvE: {offset} observed entities, 4 relation directions, '
          f'{sum(len(e) for e in edges) * 2} triples including inverses')
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for relation, (heads, tails, labels) in enumerate(tasks):
            for batch in batches(len(heads), 64):
                batch = torch.as_tensor(batch, device=device)
                h = heads[batch]
                r = torch.full_like(h, relation)
                logits = model(h, r).index_select(1, tails)
                loss = loss_fn(logits, labels[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
        mean = float(np.mean(losses))
        if not np.isfinite(mean):
            raise ValueError(f'ConvE loss is not finite at epoch {epoch}')
        if epoch == 1 or epoch == epochs or epoch % 10 == 0:
            print(f'ConvE epoch {epoch}/{epochs}: BCE={mean:.6f}')

    learned = model.get_embeddings().cpu().numpy()
    arrays = {}
    for kind, mask in masks.items():
        values = np.zeros((len(mask), 128), dtype=np.float32)
        values[mask] = learned[compact[kind][mask]]
        arrays[kind] = values
        arrays[f'{kind}_has_aux'] = mask
        print(f'{kind} embeddings: {values.shape}, zero-filled {len(mask) - mask.sum()}')
    np.savez_compressed(output / 'initial_embeddings.npz', **arrays, kg_fingerprint=fingerprint,
                        kge_epochs=epochs, seed=seed)
