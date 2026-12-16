import numpy as np
import torch
from ripser import ripser
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


MODES = ("ph", "knn", "merge", "h0", "sham", "single")
SCALES = (4, 8, 16)
ANCHORS = 12
POOL_SIZE = 32
HIDDEN = 24


def _anchor_pools(distances, size, rng):
    n = len(distances)
    anchor = int(rng.integers(n))
    nearest = np.full(n, np.inf)
    selected = np.zeros(n, dtype=bool)
    for _ in range(ANCHORS):
        order = np.argsort(distances[anchor], kind="stable")
        yield np.r_[anchor, order[order != anchor][:size - 1]]
        selected[anchor] = True
        nearest = np.minimum(nearest, distances[anchor])
        anchor = np.argmax(np.where(selected, -1.0, nearest))


def merge_order(distances):
    threshold = distances[0].copy()
    visited = np.zeros(len(distances), dtype=bool)
    for _ in range(len(distances)):
        j = np.argmin(np.where(visited, np.inf, threshold))
        visited[j] = True
        threshold = np.minimum(threshold, np.maximum(threshold[j], distances[j]))
    return np.r_[0, 1 + np.lexsort((distances[0, 1:], threshold[1:]))]


def _diagrams(distances):
    diagrams = ripser(distances, distance_matrix=True, maxdim=1, coeff=2)["dgms"]
    return [pairs[np.isfinite(pairs[:, 1])] for pairs in diagrams]


def persistence_descriptors(distances):
    components, loops = [pairs[:, 1] - pairs[:, 0] for pairs in _diagrams(distances)]
    count = len(distances) - 1
    mean = components.sum() / count
    scale = max(mean, 1e-6)
    return np.array([
        mean,
        components.max(initial=0),
        components.std() if len(components) else 0.0,
        len(loops) / count,
        np.log1p(loops.sum() / scale),
        np.log1p(loops.max(initial=0) / scale),
    ])


def _geometry(distances):
    radial = distances[0, 1:]
    pairs = distances[np.triu_indices(len(distances), 1)]
    return np.array([
        radial.mean(), radial.max(), pairs.mean(), pairs.std(),
        np.quantile(pairs, 0.25), np.quantile(pairs, 0.75),
    ])


def _single_weight(distances):
    centers = (np.arange(8) + 0.5) / 4
    image = np.zeros((2, 8, 8))
    for degree, pairs in enumerate(_diagrams(distances)):
        birth = pairs[:, 0, None, None]
        lifetime = pairs[:, 1, None, None] - birth
        squared = (centers[None, :, None] - birth) ** 2 + (centers - lifetime) ** 2
        kernels = np.exp(-squared / (2 * 0.16 ** 2))
        kernels /= kernels.sum(axis=(1, 2), keepdims=True)
        image[degree] = (lifetime * kernels).sum(axis=0)
    score = (image * centers).sum() / (len(distances) - 1)
    return 1 + score / (1 + score)


def _spaces(X, mask, single):
    local = []
    if single:
        joint_gram = np.zeros((len(mask), len(mask)))
    for m, x in enumerate(X):
        rows = np.flatnonzero(mask[:, m])
        unit = x[rows].astype(np.float64)
        unit /= np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
        if single:
            gram = unit @ unit.T
            joint_gram[np.ix_(rows, rows)] += gram
            yield rows, _gram_distances(gram)
        else:
            block = np.zeros(x.shape, dtype=np.float64)
            block[rows] = unit
            local.append(block)
            yield rows, cdist(unit, unit)
    divisor = np.sqrt(mask.sum(axis=1))
    if single:
        joint_gram /= divisor[:, None] * divisor[None, :]
        yield np.arange(len(mask)), _gram_distances(joint_gram)
    else:
        joint = np.concatenate(local, axis=1) / divisor[:, None]
        yield np.arange(len(mask)), cdist(joint, joint)


def _gram_distances(gram):
    norm = np.diag(gram)
    distances = np.sqrt(np.clip(norm[:, None] + norm[None, :] - 2 * gram, 0, 4))
    np.fill_diagonal(distances, 0.0)
    return distances


def _reference(X, mask, seed, mode):
    rng = np.random.default_rng(seed)
    shuffle = np.random.default_rng(seed + 46721)
    single = mode == "single"
    scales = (8,) if single else SCALES
    size = 8 if single else POOL_SIZE
    if np.any(mask.sum(axis=0) < max(ANCHORS, size)):
        raise ValueError(f"Each training modality needs at least {max(ANCHORS, size)} observations.")
    shape = (4, len(scales), ANCHORS)
    members = np.full((*shape, max(scales)), -1, dtype=np.int64)
    features = np.empty((*shape, 1 if single else 6))
    for space, (indices, distances) in enumerate(_spaces(X, mask, single)):
        for anchor, pool in enumerate(_anchor_pools(distances, size, rng)):
            local = distances[np.ix_(pool, pool)]
            order = np.arange(size) if mode in ("knn", "single") else merge_order(local)
            assignment = order
            if mode == "sham":
                assignment = np.r_[0, 1 + shuffle.permutation(size - 1)][order]
            for s, k in enumerate(scales):
                members[space, s, anchor, :k] = indices[pool[assignment[:k]]]
                edge = local[np.ix_(order[:k], order[:k])]
                if single:
                    values = _single_weight(edge)
                elif mode in ("knn", "merge"):
                    values = _geometry(edge)
                elif mode == "h0":
                    values = np.r_[persistence_descriptors(edge)[:3], _geometry(edge)[3:]]
                else:
                    values = persistence_descriptors(edge)
                features[space, s, anchor] = values
        if mode == "sham":
            shift = int(shuffle.integers(1, ANCHORS))
            features[space] = np.roll(features[space], shift, axis=1)
    if not single:
        mean = features.mean(axis=2, keepdims=True)
        sd = features.std(axis=2, keepdims=True)
        features = np.clip((features - mean) / np.maximum(sd, 1e-7), -3, 3)
    return members, features


class _Hypergraph(nn.Module):
    def __init__(self, members, features, mask):
        super().__init__()
        self.single = features.shape[-1] == 1
        self.register_buffer("members", torch.as_tensor(members))
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float32))
        incidence = torch.zeros((*members.shape[:3], len(mask)))
        for s, k in enumerate((8,) if self.single else SCALES):
            incidence[:, s].scatter_(2, self.members[:, s, :, :k], 1.0)
        incidence = incidence.reshape(-1, len(mask))
        counts = (incidence @ torch.as_tensor(mask, dtype=torch.float32)).reshape(*members.shape[:3], 3)
        self.register_buffer("incidence", incidence)
        self.register_buffer("counts", counts)
        self.register_buffer("present", counts > 0)
        self.register_buffer("prototypes", torch.zeros((*counts.shape, HIDDEN)))
        if not self.single:
            self.edge = nn.Sequential(nn.Linear(6, 12), nn.GELU(), nn.Linear(12, HIDDEN + 1))
            self.scale = nn.Sequential(nn.Linear(2 * HIDDEN + 1, 12), nn.GELU(), nn.Linear(12, 1))
        width = (2 if self.single else 4) * HIDDEN
        self.project = nn.ModuleList(nn.Linear(width, HIDDEN, bias=False) for _ in range(3))
        self.norm = nn.ModuleList(nn.LayerNorm(HIDDEN) for _ in range(3))

    @torch.no_grad()
    def refresh(self, encoded):
        if not self.training:
            raise RuntimeError("The reference bank is frozen.")
        if self.single:
            for m in range(3):
                members = self.members[m, 0]
                self.prototypes[m, 0, :, m] = encoded[members, m].sum(dim=1) / members.size(1)
            sums = encoded[self.members[3, 0]].sum(dim=1)
            self.prototypes[3, 0] = sums / self.counts[3, 0, :, :, None].clamp_min(1)
        else:
            sums = self.incidence @ encoded.flatten(1)
            self.prototypes.copy_(sums.view_as(self.prototypes) / self.counts[..., None].clamp_min(1))

    def _aggregate(self, query, similarity, compatible, values, descriptors):
        scores = 4 * similarity + descriptors[None, :, :, 0]
        top, indices = scores.masked_fill(~compatible, -1e4).topk(3, dim=-1)
        mass = top.softmax(dim=-1) * (top > -9999)
        if self.single:
            return (mass[:, 0, :, None] * values[0, indices[:, 0]]).sum(dim=1)
        coefficients = torch.zeros_like(scores).scatter(2, indices, mass)
        modulated = values * (1 + 0.35 * descriptors[:, :, 1:].tanh())
        messages = torch.bmm(coefficients.transpose(0, 1), modulated).transpose(0, 1)
        features = torch.cat([
            messages, query[:, None, :].expand_as(messages), top[:, :, :1].clamp(-8, 8)
        ], dim=-1)
        weights = self.scale(features).softmax(dim=1)
        context = (weights * messages).sum(dim=1)
        return torch.cat([context, messages[:, -1] - messages[:, 0]], dim=1)

    def forward(self, encoded, mask):
        unit = F.normalize(encoded, dim=-1)
        descriptors = self.features.log() if self.single else self.edge(self.features)
        joint = self.prototypes[3]
        shared = mask[:, None, None, :] & self.present[3][None]
        cosine = torch.einsum("bmh,samh->bsam", unit, F.normalize(joint, dim=-1))
        similarity = (cosine * shared).sum(-1) / shared.sum(-1).clamp_min(1)
        values = joint.sum(2) / self.present[3].sum(-1, keepdim=True).clamp_min(1)
        query = encoded.sum(1) / mask.sum(1, keepdim=True)
        cross = self._aggregate(query, similarity, shared.any(-1), values, descriptors[3])
        refined = []
        for m in range(3):
            bank = self.prototypes[m, :, :, m]
            scores = torch.einsum("bh,sah->bsa", unit[:, m], F.normalize(bank, dim=-1))
            local = self._aggregate(encoded[:, m], scores, mask[:, m, None, None], bank, descriptors[m])
            update = self.project[m](torch.cat([local, cross], dim=1))
            refined.append(self.norm[m](encoded[:, m] + update) * mask[:, m:m + 1])
        return torch.stack(refined, dim=1)


class _Network(nn.Module):
    def __init__(self, dims, classes, members, features, mask):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN))
            for dim in dims
        )
        self.graph = _Hypergraph(members, features, mask)
        self.decoders = nn.ModuleList(
            nn.Sequential(nn.Linear(HIDDEN + 3, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN))
            for _ in range(3)
        )
        self.reliability = nn.ModuleList(nn.Linear(HIDDEN + 3, 1) for _ in range(3))
        self.classifier = nn.Linear(HIDDEN, classes)

    def encode(self, X, mask):
        encoded = []
        for m, (encoder, x) in enumerate(zip(self.encoders, X)):
            rows = torch.where(mask[:, m])[0]
            block = x.new_zeros(len(x), HIDDEN)
            if rows.numel():
                block = block.index_copy(0, rows, encoder(x.index_select(0, rows)))
            encoded.append(block)
        return torch.stack(encoded, dim=1)

    def _reconstruct(self, encoded, mask):
        total = encoded.sum(dim=1)
        estimates = []
        loss = encoded.new_zeros(())
        count = encoded.new_zeros(())
        for m, decoder in enumerate(self.decoders):
            others = mask.clone()
            others[:, m] = False
            n_other = others.sum(dim=1, keepdim=True)
            mean = (total - encoded[:, m]) / n_other.clamp_min(1)
            estimate = decoder(torch.cat([mean, others.float()], dim=1))
            estimates.append(estimate)
            if self.training:
                target = mask[:, m] & (n_other[:, 0] > 0)
                error = (estimate[target] - encoded[target, m].detach()).square().mean(dim=-1)
                loss = loss + error.sum()
                count = count + target.sum()
        return torch.stack(estimates, dim=1), loss / count.clamp_min(1)

    def forward(self, X, mask):
        encoded = self.encode(X, mask)
        if self.training:
            self.graph.refresh(encoded)
        refined = self.graph(encoded, mask)
        estimates, loss = self._reconstruct(encoded, mask)
        candidates = torch.where(mask.unsqueeze(-1), refined, estimates)
        observed = mask.sum(dim=1, keepdim=True)
        center = refined.sum(dim=1) / observed
        agreement = F.cosine_similarity(candidates, center.unsqueeze(1), dim=-1)
        scores = []
        for m, head in enumerate(self.reliability):
            features = torch.cat([
                candidates[:, m], mask[:, m:m + 1].float(), agreement[:, m:m + 1], observed.float() / 3
            ], dim=1)
            scores.append(head(features))
        gates = torch.cat(scores, dim=1).softmax(dim=1)
        fused = (candidates * gates.unsqueeze(-1)).sum(dim=1)
        return self.classifier(fused), loss, gates, encoded, refined, fused


def _inputs(X, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != 3 or len(X) != 3:
        raise ValueError("Expected three modalities and an n-by-3 mask.")
    arrays = []
    for m, matrix in enumerate(X):
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or len(matrix) != len(mask) or not matrix.shape[1]:
            raise ValueError("Each assay must have one row per patient and at least one feature.")
        block = np.zeros(matrix.shape, dtype=np.float32)
        block[mask[:, m]] = matrix[mask[:, m]]
        if not np.isfinite(block).all():
            raise ValueError("Observed assay values must be finite after preprocessing.")
        arrays.append(block)
    return arrays, mask


class GraphBranch:
    def __init__(self, seed=0, mode="ph", device="cpu"):
        if mode not in MODES:
            raise ValueError(f"Expected one of {MODES}.")
        self.seed = int(seed)
        self.mode = mode
        self.device = torch.device(device)

    def fit(self, X, mask, y):
        X, mask = _inputs(X, mask)
        y = np.asarray(y)
        if not mask.any(axis=1).all():
            raise ValueError("Every training patient needs at least one observed modality.")
        labels = np.unique(y)
        if y.shape != (len(mask),) or len(labels) < 2 or not np.array_equal(labels, np.arange(len(labels))):
            raise ValueError("Expected consecutive training labels starting at zero.")
        self.prior = np.bincount(y.astype(np.int64)) / len(y)
        self.dims = tuple(x.shape[1] for x in X)
        members, features = _reference(X, mask, self.seed, self.mode)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.seed)
            model = _Network(self.dims, len(labels), members, features, mask).to(self.device)
        train = [torch.as_tensor(x, device=self.device) for x in X]
        observed = torch.as_tensor(mask, device=self.device)
        targets = torch.as_tensor(y, dtype=torch.long, device=self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            logits, reconstruction, *_ = model(train, observed)
            loss = F.cross_entropy(logits, targets) + 0.05 * reconstruction
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite hypergraph loss.")
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            model.graph.refresh(model.encode(train, observed))
        self.model = model.eval().requires_grad_(False)
        return self

    @torch.inference_mode()
    def _infer(self, X, mask, diagnostics):
        if not hasattr(self, "model"):
            raise RuntimeError("Fit the hypergraph branch before inference.")
        X, mask = _inputs(X, mask)
        if tuple(x.shape[1] for x in X) != self.dims:
            raise ValueError("Query features must match the training features.")
        valid = mask.any(axis=1)
        n = len(mask)
        output = {"probabilities": np.broadcast_to(self.prior, (n, len(self.prior))).copy()}
        if diagnostics:
            output["gates"] = np.zeros((n, 3), dtype=np.float32)
            output["encoded"] = np.zeros((n, 3, HIDDEN), dtype=np.float32)
            output["refined"] = np.zeros((n, 3, HIDDEN), dtype=np.float32)
            output["fused"] = np.zeros((n, HIDDEN), dtype=np.float32)
        if valid.any():
            views = [torch.as_tensor(x[valid], device=self.device) for x in X]
            observed = torch.as_tensor(mask[valid], device=self.device)
            logits, _, gates, encoded, refined, fused = self.model(views, observed)
            output["probabilities"][valid] = logits.softmax(dim=-1).cpu().numpy()
            if diagnostics:
                output["gates"][valid] = gates.cpu().numpy()
                output["encoded"][valid] = encoded.cpu().numpy()
                output["refined"][valid] = refined.cpu().numpy()
                output["fused"][valid] = fused.cpu().numpy()
        return output

    def predict(self, X, mask):
        return self._infer(X, mask, False)["probabilities"]

    def explain(self, X, mask):
        return self._infer(X, mask, True)
