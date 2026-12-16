from hashlib import sha256
from itertools import product
from math import ceil

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F


def baseline_grid(method):
    if method in ("hemis", "embracenet"):
        grid = product((24, 64, 128), (0.0007, 0.002, 0.006), ("none", "balanced"), (0.001, 0.01))
        return [
            dict(width=w, lr=lr, class_weight=cw, decay=decay)
            for w, lr, cw, decay in grid
        ]
    if method == "bwm":
        strengths = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
        return [
            dict(strength=s, penalty=p, ball=b)
            for s, p, b in product(strengths, ("ridge", "lasso"), ("l2", "l1"))
        ]
    if method in ("lr", "magnet", "deepimv"):
        return [{}]
    raise ValueError(f"Unknown baseline {method!r}")


def _observed(X, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != 3 or len(X) != 3:
        raise ValueError("Expected three modality matrices and a three-column availability mask.")
    views = []
    for raw, seen in zip(X, mask.T):
        x = np.asarray(raw)
        if x.ndim != 2 or len(x) != len(mask) or not np.isfinite(x[seen]).all():
            raise ValueError("Expected a finite feature vector for each observed modality.")
        views.append(np.where(seen[:, None], x, 0))
    return views, mask


class Baseline:
    def __init__(self, method, params, seed=0, device="cpu"):
        self.method = method
        self.params = dict(params)
        self.seed = int(seed)
        self.device = torch.device(device)

    def fit(self, X, mask, y):
        X, mask = _observed(X, mask)
        y = np.asarray(y)
        if y.shape != (len(mask),) or not np.issubdtype(y.dtype, np.integer):
            raise ValueError("Expected one integer label per training row.")
        if not mask.any(1).all():
            raise ValueError("Training requires at least one observed assay per row.")
        classes = np.unique(y)
        if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("Classes must be consecutive integers starting at zero.")
        self.prior = np.bincount(y) / len(y)
        self.dims = [v.shape[1] for v in X]
        if self.method == "lr":
            self._predict = _fit_lr(X, mask, y, self.seed)
        elif self.method == "bwm":
            self._predict = _fit_bwm(X, mask, y, **self.params)
        elif self.method in ("hemis", "embracenet", "magnet", "deepimv"):
            torch.manual_seed(self.seed)
            x, seen = _tensors(X, mask, self.device)
            labels = torch.as_tensor(y, dtype=torch.long, device=self.device)
            if self.method == "magnet":
                self._predict = _fit_magnet(x, seen, labels)
            elif self.method == "deepimv":
                self._predict = _fit_deepimv(x, seen, labels, self.seed)
            else:
                self._predict = _fit_tabular(x, seen, labels, self.method, **self.params)
        else:
            raise ValueError(f"Unknown baseline {self.method!r}")
        return self

    def predict(self, X, mask, ids=None):
        X, mask = _observed(X, mask)
        if [v.shape[1] for v in X] != self.dims:
            raise ValueError("Feature dimensions differ from the training data.")
        ids = np.arange(len(mask)) if ids is None else np.asarray(ids)
        if ids.shape != (len(mask),):
            raise ValueError("Expected one identifier per query row.")
        p = np.tile(self.prior, (len(mask), 1))
        rows = mask.any(1)
        if rows.any():
            x, seen = [v[rows] for v in X], mask[rows]
            if self.method not in ("lr", "bwm"):
                x, seen = _tensors(x, seen, self.device)
            p[rows] = self._predict(x, seen, ids[rows])
        return p


def _fit_lr(X, mask, y, seed):
    prior = np.bincount(y) / len(y)
    models = []
    for view, seen in zip(X, mask.T):
        labels = np.unique(y[seen])
        model = None
        if len(labels) > 1:
            model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)
            model.fit(view[seen], y[seen])
        models.append((labels, model))

    def predict(query, observed, ids):
        total = np.zeros((len(observed), len(prior)))
        count = np.zeros(len(observed), dtype=int)
        for view, seen, (labels, model) in zip(query, observed.T, models):
            if not len(labels) or not seen.any():
                continue
            values = model.predict_proba(view[seen]) if model is not None else 1.0
            total[np.ix_(seen, labels)] += values
            count[seen] += 1
        valid = count > 0
        total[valid] /= count[valid, None]
        total[~valid] = prior
        return total

    return predict


def _tensors(X, mask, device):
    values = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in X]
    return values, torch.as_tensor(mask, dtype=torch.bool, device=device)


def _encode(encoders, xs, mask, width):
    out = []
    for m, encoder in enumerate(encoders):
        rows = torch.where(mask[:, m])[0]
        z = xs[m].new_zeros((len(mask), width))
        if rows.numel():
            z = z.index_copy(0, rows, encoder(xs[m][rows]))
        out.append(z)
    return torch.stack(out, dim=1)


class _Tabular(nn.Module):
    def __init__(self, dims, width, classes, method):
        super().__init__()
        self.method = method
        self.width = width
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
            for d in dims
        )
        if method == "hemis":
            self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, classes))
        else:
            self.head = nn.Linear(width, classes)

    def forward(self, values, seen, draws=None):
        z = _encode(self.encoders, values, seen, self.width)
        count = seen.sum(1, keepdim=True)
        if self.method == "hemis":
            mean = z.sum(1) / count
            deviation = (z - mean[:, None, :]).square() * seen.unsqueeze(-1)
            variance = deviation.sum(1) / (count - 1).clamp_min(1)
            return self.head(torch.cat((mean, variance), dim=1))
        if draws is None:
            draws = torch.rand(1, len(seen), self.width, device=z.device)
        cumulative = seen.float().cumsum(-1) / count
        indices = (draws[..., None] >= cumulative[None, :, None, :]).sum(-1).clamp_max(2)
        values = z.transpose(1, 2).expand(len(draws), -1, -1, -1)
        scores = self.head(values.gather(-1, indices[..., None]).squeeze(-1))
        return scores[0] if self.training else scores


def _fit_tabular(x, mask, y, method, width, lr, decay, class_weight):
    counts = torch.bincount(y).float()
    weight = len(y) / (len(counts) * counts) if class_weight == "balanced" else None
    model = _Tabular([v.size(1) for v in x], width, len(counts), method).to(y.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x, mask), y, weight=weight)
        loss.backward()
        opt.step()
    model.eval()
    draws = None
    if method == "embracenet":
        draws = torch.rand(64, 1, width, generator=torch.Generator().manual_seed(9417)).to(y.device)

    @torch.inference_mode()
    def predict(query, observed, ids):
        if method == "hemis":
            return model(query, observed).softmax(1).cpu().numpy()
        parts = []
        for start in range(0, len(observed), 64):
            index = slice(start, start + 64)
            scores = model([v[index] for v in query], observed[index], draws)
            parts.append(scores.softmax(-1).mean(0).cpu().numpy())
        return np.concatenate(parts)

    return predict


def _shared_cosine(x, mask, bank, bank_mask):
    dot = x[0].new_zeros(len(mask), len(bank_mask))
    norm_x = torch.zeros_like(dot)
    norm_bank = torch.zeros_like(dot)
    for j, (left, right) in enumerate(zip(x, bank)):
        dot += left @ right.T
        norm_x += left.square().sum(1, keepdim=True) * bank_mask[:, j]
        norm_bank += mask[:, j:j + 1] * right.square().sum(1)
    return dot.abs() / (norm_x.sqrt() * norm_bank.sqrt() + 1e-8)


def _edges(sim, threshold, symmetric=False):
    keep = (sim >= threshold) & (sim > 0)
    isolated = torch.where(~keep.any(dim=1))[0]
    if isolated.numel():
        strongest, neighbor = sim[isolated].max(1)
        usable = strongest > 0
        u, v = isolated[usable], neighbor[usable]
        keep[u, v] = True
        if symmetric:
            keep[v, u] = True
    target, source = torch.where(keep)
    return target, source, sim[target, source], keep.sum(1).clamp_min(1).unsqueeze(1)


class _SAGE(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.source = nn.Linear(width, width)
        self.message = nn.Linear(width + 1, width)
        self.aggregate = nn.Linear(width, width)
        self.root = nn.Linear(width, width, bias=False)

    def forward(self, query, bank, edges):
        targets, sources, similarity, degree = edges
        transformed = self.source(bank).relu()
        base = F.linear(transformed, self.message.weight[:, :-1], self.message.bias)
        msg = (base[sources] + similarity[:, None] * self.message.weight[:, -1]).relu()
        pooled = query.new_zeros(query.shape).index_add(0, targets, msg) / degree
        output = (self.root(query) + self.aggregate(pooled)).relu()
        return F.dropout(output, p=0.1, training=self.training)


class _Magnet(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 128), nn.LeakyReLU(0.2), nn.Dropout(0.1),
                          nn.Linear(128, 128)) for d in dims)
        self.project = nn.Linear(128, 128, bias=False)
        self.head_scores = nn.Parameter(torch.empty(2, 64))
        self.combine = nn.Linear(128, 128, bias=False)
        self.layers = nn.ModuleList([_SAGE(128), _SAGE(128)])
        self.classifier = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 2))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.uniform_(self.head_scores, -(6 / 65)**0.5, (6 / 65)**0.5)

    def embed(self, x, mask):
        z = _encode(self.encoders, x, mask, 128)
        projected = self.project(z).reshape(len(mask), len(x), 2, 64)
        score = (projected * self.head_scores).sum(-1)
        weight = score.masked_fill(~mask.unsqueeze(-1), -torch.inf).softmax(dim=1)
        return self.combine((weight.unsqueeze(-1) * projected).sum(1).reshape(len(mask), 128))

    def reference(self, x, mask, edges):
        layers = [self.embed(x, mask)]
        for layer in self.layers:
            layers.append(layer(layers[-1], layers[-1], edges))
        return layers

    def query(self, x, mask, bank_layers, edges):
        z = self.embed(x, mask)
        for layer, bank in zip(self.layers, bank_layers):
            z = layer(z, bank, edges)
        return self.classifier(z)


def _kl_structure(embeddings, edges):
    target, source, similarity, _ = edges
    if not target.numel():
        return embeddings.new_zeros(())
    norm = embeddings.square().sum(1)
    dist2 = (norm[:, None] + norm - 2 * (embeddings @ embeddings.T)).clamp_min(0)
    q = (1 + dist2[target, source]).reciprocal()
    q = (q / q.sum().clamp_min(1e-12)).clamp_min(1e-12)
    p = (similarity / similarity.sum().clamp_min(1e-12)).clamp_min(1e-12)
    return (p * (p.log() - q.log())).sum()


def _linear_init(layer):
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


def _fit_magnet(x, seen, y):
    classes = len(torch.bincount(y))
    model = _Magnet([v.shape[1] for v in x])
    if classes != 2:
        model.classifier[-1] = nn.Linear(128, classes)
        _linear_init(model.classifier[-1])
    model.to(y.device)
    sim = _shared_cosine(x, seen, x, seen)
    sim.fill_diagonal_(0)
    cutoff = sim.flatten().sort().values[int(0.6 * sim.numel())]
    edges = _edges(sim, cutoff, symmetric=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00032, weight_decay=0.001)
    decay = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        bank = model.reference(x, seen, edges)
        loss = F.cross_entropy(model.classifier(bank[-1]), y) + 0.1 * _kl_structure(bank[0], edges)
        loss.backward()
        optimizer.step()
        decay.step()
    model.eval()
    with torch.no_grad():
        bank = model.reference(x, seen, edges)

    @torch.inference_mode()
    def predict(query, observed, ids):
        parts = []
        for start in range(0, len(observed), 48):
            index = slice(start, start + 48)
            q = [v[index] for v in query]
            neighbors = _edges(_shared_cosine(q, observed[index], x, seen), cutoff)
            parts.append(model.query(q, observed[index], bank, neighbors).softmax(1).cpu().numpy())
        return np.concatenate(parts)

    return predict


def _mlp(dim, out, hidden_layers):
    layers = []
    for _ in range(hidden_layers):
        layers.extend([nn.Linear(dim, 100), nn.ReLU(), nn.Dropout(0.3)])
        dim = 100
    return nn.Sequential(*layers, nn.Linear(dim, out))


class DeepIMV(nn.Module):
    def __init__(self, dims, classes):
        super().__init__()
        self.classes = classes
        self.encoders = nn.ModuleList(_mlp(d, 100, 2) for d in dims)
        self.marginal = nn.ModuleList(_mlp(50, classes, 1) for _ in dims)
        self.joint = _mlp(50, classes, 1)
        self.apply(_linear_init)

    def posterior(self, x, seen):
        encoded = torch.stack([encoder(v) for encoder, v in zip(self.encoders, x)], dim=1)
        means, logvars = encoded.chunk(2, dim=-1)
        precision = seen.unsqueeze(-1) / (logvars.exp() + 1e-8)
        var = (1. + precision.sum(1) + 1e-8).reciprocal()
        mu = var * (precision * means).sum(1)
        return mu, (var + 1e-8).log(), means, logvars

    def nll(self, logits, y):
        if self.classes == 2:
            target = F.one_hot(y, 2).to(logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(-1)
        return F.cross_entropy(logits, y, reduction="none")

    @staticmethod
    def kl(mu, logvar):
        return 0.5 * (mu.square() + logvar.exp() - 1. - logvar).sum(-1)

    def objective(self, x, seen, y):
        mu, logvar, means, logvars = self.posterior(x, seen)
        joint_z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        loss = (self.nll(self.joint(joint_z), y) + 0.01 * self.kl(mu, logvar)).mean()
        latent = means + torch.randn_like(means) * (0.5 * logvars).exp()
        penalty = self.kl(means, logvars)
        for j, head in enumerate(self.marginal):
            row_loss = self.nll(head(latent[:, j]), y) + 0.01 * penalty[:, j]
            loss = loss + (row_loss * seen[:, j]).sum() / seen[:, j].sum().clamp_min(1)
        return loss


def _draws(ids, seed):
    noise = []
    for item in ids:
        key = (str(seed) + "/" + str(item)).encode()
        value = int.from_bytes(sha256(key).digest()[:16], "little")
        noise.append(np.random.default_rng(value).standard_normal((10, 50), dtype=np.float32))
    return np.stack(noise, axis=1)


def _fit_deepimv(x, seen, y, seed):
    rng = np.random.default_rng(seed)
    classes = len(torch.bincount(y))
    model = DeepIMV([v.shape[1] for v in x], classes).to(y.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.5, 0.999))
    batch = min(len(y), 32)
    decay_at = 2 * max(1, len(y) // batch)
    updates = ceil(200 * len(y) / batch)
    for step in range(updates):
        if step and step % decay_at == 0:
            for group in opt.param_groups:
                group["lr"] *= 0.97
        idx = torch.as_tensor(rng.choice(len(y), batch, replace=False), device=y.device)
        opt.zero_grad(set_to_none=True)
        loss = model.objective([v[idx] for v in x], seen[idx], y[idx])
        loss.backward()
        opt.step()
    model.eval()

    @torch.inference_mode()
    def predict(query, observed, ids):
        mu, logvar, _, _ = model.posterior(query, observed)
        noise = torch.from_numpy(_draws(ids, seed)).to(y.device)
        logits = model.joint(mu + (0.5 * logvar).exp() * noise)
        if classes == 2:
            p = logits.sigmoid().mean(0)
            p = p / p.sum(-1, keepdim=True)
        else:
            p = logits.softmax(-1).mean(0)
        return p.cpu().numpy()

    return predict


_PANELS = (np.arange(1, 8)[:, None] & np.array([1, 2, 4])) != 0


def _project(alpha, ball):
    v = np.where(_PANELS, alpha, 0.0)
    if ball == "l2":
        return v / np.maximum(1.0, np.linalg.norm(v, axis=1, keepdims=True))
    magnitudes = np.abs(v)
    ordered = np.sort(magnitudes, axis=1)[:, ::-1]
    thresholds = (np.cumsum(ordered, axis=1) - 1.0) / np.arange(1, 4)
    rho = np.maximum(0, (ordered > thresholds).sum(1) - 1)
    threshold = np.maximum(0, thresholds[np.arange(7), rho])
    return np.sign(v) * np.maximum(0, magnitudes - threshold[:, None])


class _PanelObjective:
    def __init__(self, x, mask, y):
        self.x = [np.ascontiguousarray(z, dtype=float) for z in x]
        self.y = y
        self.k = len(np.unique(y))
        self.onehot = np.eye(self.k)[y]
        self.bounds = np.cumsum([0, *(z.shape[1] for z in x)])
        support = (~_PANELS[:, None, :] | mask[None, :, :]).all(2)
        if not support.any(axis=1).all():
            raise ValueError("BWM requires training examples covering each assay panel.")
        self.weights = support / (7.0 * support.sum(1, keepdims=True))
        initials = []
        for z, seen in zip(self.x, mask.T):
            a = z[seen]
            initials.append(np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ self.onehot[seen]))
        self.initial = np.vstack(initials)

    def view_scores(self, beta):
        return np.stack([
            v @ beta[self.bounds[j]:self.bounds[j + 1]] for j, v in enumerate(self.x)
        ])

    def ce(self, alpha, u):
        logits = (alpha @ u.reshape(3, -1)).reshape(7, len(self.y), self.k)
        logits -= logits.max(axis=2, keepdims=True)
        ex = np.exp(logits)
        sums = ex.sum(axis=2)
        value = np.sum(self.weights * (np.log(sums) - logits[:, np.arange(len(self.y)), self.y]))
        delta = (ex / sums[:, :, None] - self.onehot[None, :, :]) * self.weights[:, :, None]
        return value, delta.reshape(7, -1)

    def derivative_alpha(self, alpha, u):
        value, delta = self.ce(alpha, u)
        return value, delta @ u.reshape(3, -1).T

    def derivative_beta(self, beta, alpha):
        value, delta = self.ce(alpha, self.view_scores(beta))
        by_view = (alpha.T @ delta).reshape(3, len(self.y), self.k)
        return value, np.vstack([z.T @ by_view[j] for j, z in enumerate(self.x)])


def _descent(x, objective, prox, penalty, budget, step):
    value, grad = objective(x)
    old_total = value + penalty(x)
    for i in range(budget):
        for _ in range(50):
            candidate = prox(x - step * grad, step)
            diff = candidate - x
            norm_sq = np.vdot(diff, diff)
            if norm_sq < 1e-24:
                return x
            new_value, new_grad = objective(candidate)
            upper = value + np.vdot(grad, diff) + norm_sq / (2 * step)
            if new_value <= upper + 1e-14:
                break
            step *= 0.5
        else:
            raise ArithmeticError("BWM line search did not find a descent step.")
        total = new_value + penalty(candidate)
        if total > old_total + 1e-10:
            raise ArithmeticError("Nonmonotone BWM objective.")
        decrease = old_total - total
        curvature = np.vdot(diff, new_grad - grad)
        step = float(np.clip(norm_sq / curvature if curvature > 1e-20 else 2 * step, 1e-7, 1e5))
        x, value, grad, old_total = candidate, new_value, new_grad, total
        if i >= 2 and decrease <= 1e-8 * max(abs(total), 1e-9):
            break
    return x


def _fit_bwm(x, mask, y, strength, penalty, ball):
    if penalty not in ("ridge", "lasso") or ball not in ("l1", "l2"):
        raise ValueError("Invalid BWM regularizer or panel constraint.")

    def regularizer(z):
        if penalty == "ridge":
            return 0.5 * strength * np.vdot(z, z)
        return strength * np.abs(z).sum()

    def prox(z, t):
        if penalty == "ridge":
            return z / (1.0 + strength * t)
        return np.sign(z) * np.maximum(np.abs(z) - strength * t, 0.0)

    obj = _PanelObjective(x, mask, y)
    beta = obj.initial.copy()
    alpha = _PANELS / _PANELS.sum(1, keepdims=True)
    previous = obj.ce(alpha, obj.view_scores(beta))[0] + regularizer(beta)
    for _ in range(40):
        u = obj.view_scores(beta)
        alpha = _descent(
            alpha, lambda a: obj.derivative_alpha(a, u), lambda a, t: _project(a, ball),
            lambda a: 0.0, 30, 10.0
        )
        beta = _descent(beta, lambda b: obj.derivative_beta(b, alpha), prox, regularizer, 60, 1.0)
        current = obj.ce(alpha, obj.view_scores(beta))[0] + regularizer(beta)
        relative = (previous - current) / max(abs(previous), 1e-12)
        if relative < -1e-8 or not np.isfinite(current):
            raise ArithmeticError("BWM failed to decrease its objective.")
        if relative <= 1e-6:
            break
        previous = current

    bounds = obj.bounds

    def predict(query, observed, ids):
        panel = observed.astype(int) @ np.array([1, 2, 4]) - 1
        scores = np.zeros((len(observed), beta.shape[1]))
        for j, block in enumerate(query):
            ix = np.flatnonzero(observed[:, j])
            logits = block[ix] @ beta[bounds[j]:bounds[j + 1]]
            scores[ix] += alpha[panel[ix], j, None] * logits
        return softmax(scores, axis=1)

    return predict
