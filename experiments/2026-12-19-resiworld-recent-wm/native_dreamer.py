"""medDreamer world-model-only retraining on the shared ICU titration panel.

Uses the authors' FMEmbedding, categorical RSSM, MultiDecoder, masked symlog
feature loss and balanced KL directly. No policy, reward or continuation task.
For the clinical forecast, supervise the decoder on the open-loop prior for
eight specified actions as well as reconstructing history. No future vital
sign enters filtering. Width, batch and time grid are task/CPU adaptations.
"""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import ast
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _load(name, **bindings):
    # Isolate the upstream flat 'tools' namespace. Omit only optional imports
    # for logging/plots and bind the matching upstream tools in networks.py.
    p = Path(__file__).resolve().parent / "vendor" / "medDreamer" / (name + ".py")
    tree = ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
    tree.body = [s for s in tree.body if not (
        isinstance(s, ast.ImportFrom) and s.module in {"scipy.stats", "torch.utils.tensorboard"}
        or isinstance(s, ast.Import) and s.names[0].name in {"matplotlib.pyplot", "tools"}
    )]
    module = ModuleType("medDreamer_" + name)
    module.__file__ = str(p)
    module.__dict__.update(bindings)
    exec(compile(tree, str(p), "exec"), module.__dict__)
    return module


tools = _load("tools")
networks = _load("networks", tools=tools)
# MultiDecoder does not forward a device to the upstream MLP. Its unused
# Gaussian std constant otherwise allocates on CUDA even in CPU-only builds.
_defaults = networks.MLP.__init__.__defaults__
networks.MLP.__init__.__defaults__ = tuple("cpu" if x == "cuda" else x for x in _defaults)
fm = _load("fm")
VITALS = [0, 1, 6, 7, 8]
PRESENT = [13, 17, 21, 25, 29]
AGES = [14, 18, 22, 26, 30]


class _RSSM(networks.RSSM):
    def get_dist(self, state, dtype=None):
        if self.training:
            return super().get_dist(state, dtype)
        # Categorical mode, including the implicit prior sample in obs_step.
        # Uniform smoothing preserves the argmax. No RNG use at inference.
        logits = state["logit"]
        mode = F.one_hot(logits.argmax(-1), logits.size(-1)).to(logits.dtype)
        return SimpleNamespace(mode=lambda: mode, sample=lambda: mode)

    def get_stoch(self, deter):
        # Independent.mode is a property on some PyTorch versions. Access
        # the original straight-through categorical mode on the base dist.
        stats = self._suff_stats_layer("ims", self._img_out_layers(deter))
        if self.training:
            return super().get_dist(stats).base_dist.mode()
        return self.get_dist(stats).mode()


def _stack(states):
    return {k: torch.stack([s[k] for s in states], 1) for k in states[0]}


def _inputs(x, a, dev):
    x = torch.as_tensor(x, dtype=torch.float32, device=dev)
    a = torch.as_tensor(a, dtype=torch.float32, device=dev)
    if x.shape[1:] != (48, 34) or a.shape != (len(x), 8, 2):
        raise ValueError(f"Bad shapes {x.shape}, {a.shape}")
    if not x.isfinite().all() or not a.isfinite().all():
        raise ValueError("Nonfinite history or action")
    # Same 16-token historical grid as the Health-WM comparison.
    x = torch.cat((x[:, :40].reshape(len(x), 8, 5, 34).mean(2), x[:, 40:]), 1)
    return x.clamp(-15, 15), a


def _masked_loss(dist, target, mask):
    terms = -dist.log_prob(target)
    return ((terms * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


class _Dynamics(nn.Module):
    def __init__(self, dev):
        super().__init__()
        self.encoder = fm.FMEmbedding(34, 16)
        self.rssm = _RSSM(stoch=8, deter=64, hidden=64, rec_depth=2, discrete=8,
                          act="SiLU", norm=True, mean_act="none", std_act="sigmoid2",
                          min_std=0.3, unimix_ratio=0.05, initial="learned",
                          num_actions=2, embed=self.encoder.outdim, device=str(dev))
        self.decoder = networks.MultiDecoder(
            64 + 8 * 8, {"features": (34,)}, act="SiLU", norm=True, mlp_layers=3,
            mlp_units=32, feature_dist="mse", vector_dist="symlog_mse", outscale=1.0)

    def _decode(self, states):
        return self.decoder(self.rssm.get_feat(states))["features"]

    def forward(self, x, a, y=None):
        b, t, d = x.shape
        delta = torch.zeros_like(x)
        delta[:, :, VITALS] = x[:, :, AGES]
        emb = self.encoder(x.reshape(-1, d), delta.reshape(-1, d)).reshape(b, t, -1)
        # obs_step consumes the action preceding each observed state and
        # internally initializes on state=None. No mid-history patient reset.
        no_reset = torch.zeros(b, dtype=torch.bool, device="cpu")
        state, posts, priors, future = None, [], [], []
        for i in range(t):
            state, prior = self.rssm.obs_step(state, x[:, max(i-1, 0), 9:11],
                                               emb[:, i], no_reset, sample=self.training)
            if y is not None:
                posts.append(state)
                priors.append(prior)
        for step in a.unbind(1):
            state = self.rssm.img_step(state, step, sample=self.training)
            future.append(state)
        pred = self._decode(_stack(future))
        if y is None:
            return pred.mode()[..., :2]
        mask = torch.ones_like(x)
        mask[:, :, VITALS] = (x[:, :, PRESENT] > 0).to(x.dtype)
        post, prior = _stack(posts), _stack(priors)
        hist_loss = _masked_loss(self._decode(post), x, mask)
        kl = self.rssm.kl_loss(post, prior, free=3.0, dyn_scale=0.5, rep_scale=0.1)[0].mean()
        future_loss = _masked_loss(pred, F.pad(y.nan_to_num(), (0, d - 2)),
                                  F.pad(y.isfinite().to(x.dtype), (0, d - 2)))
        return hist_loss + kl + future_loss


def fit(train, valid, seed, out, device):
    smoke = os.environ.get("WM_SMOKE") == "1"
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = "dreamer_smoke" if smoke else "dreamer"
    checkpoint = out / (prefix + "_best.pt")
    log = out / (prefix + "_train.jsonl")
    batch = 16 if smoke else int(os.getenv("WM_DREAMER_BATCH", "384"))
    epochs = 1 if smoke else int(os.getenv("WM_DREAMER_EPOCHS", "12"))
    net = _Dynamics(dev).to(dev)

    def data(panel):
        part = slice(0, 32) if smoke else slice(None)
        x, a = _inputs(panel["x"][part], panel["a"][part], dev)
        y = torch.as_tensor(panel["y"][part], dtype=torch.float32, device=dev)
        if y.shape != a.shape or len(y) == 0 or not y.isfinite().any():
            raise ValueError("Expected observed HR/MAP outcomes")
        return x, a, y

    tr = data(train)
    vx, va, vy = data(valid)
    n = len(tr[0])
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3, eps=1e-8)
    log.write_text(json.dumps(dict(seed=int(seed), train=n, valid=len(vx), smoke=smoke,
                                  params=sum(p.numel() for p in params), batch=batch,
                                  objective="medDreamer feature reconstruction + balanced KL + open-loop feature loss")) + "\n")
    best, patience, start = float("inf"), 0, time.monotonic()
    for ep in range(1, epochs + 1):
        net.train()
        total = torch.zeros((), device=dev)
        for idx in torch.randperm(n, device=dev).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = net(*(v[idx] for v in tr))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 100., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(idx)
        net.eval()
        with torch.no_grad():
            yp = torch.cat([net(x, a) for x, a in zip(vx.split(batch), va.split(batch))])
            valid_mask = vy.isfinite()
            val = float((yp - vy).abs()[valid_mask].mean())
        if not np.isfinite(val):
            raise ArithmeticError("Nonfinite validation error")
        if val < best - 1e-5:
            best, patience = val, 0
            torch.save(net.state_dict(), checkpoint)
        else:
            patience += 1
        result = dict(epoch=ep, train_loss=float(total / n), val=val, best=best,
                      patience=patience, seconds=round(time.monotonic() - start, 2))
        with log.open("a") as f:
            f.write(json.dumps(result) + "\n")
        print("medDreamer", seed, result, flush=True)
        if patience >= 3:
            break
    net.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
    net.eval()

    @torch.no_grad()
    def predict(x, a):
        dest = np.empty((len(x), 8, 2), np.float32)
        for i in range(0, len(x), batch):
            sl = slice(i, i + batch)
            dest[sl] = net(*_inputs(x[sl], a[sl], dev)).cpu().numpy()
        return dest

    return predict
