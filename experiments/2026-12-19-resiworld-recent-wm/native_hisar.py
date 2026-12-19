"""HiSAR structured world model, refit on half-hourly ICU sequences.

Source jameszhou-gl/HiSAR 2d5b092bab83f5c50e17739b2f67ec69837b7f1b.
Retains hierarchical attention, action-conditioned AdaLN, latent MSE +
SIGReg, the authors' frozen-state observation probe and rolling inference.
The compact run reduces widths, depth and the number of SIGReg directions.
No future vital signs are available at inference. No ResiWorld components.
"""
import ast
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parent / "vendor" / "HiSAR"
sys.path.insert(0, str(SOURCE))
from ehrwm.models.structured_ehr import (StructuredEncoderConfig, StructuredFeatureEncoder,
                                        StructuredDemographicsEncoder, StructuredEHRLeWM)
from ehrwm.models.predictor import AdaLNPredictorConfig, AdaLNActionConditionedPredictor
from ehrwm.models.heads import ProjectionHead
from ehrwm.models.sigreg import SIGReg


def _native(file, name):
    """Import the original probe definitions without the MIMIC parquet/CLI stack."""
    path = SOURCE / "ehrwm" / "training" / (file + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    defs = [f for f in tree.body if isinstance(f, (ast.FunctionDef, ast.ClassDef))
            and f.name == name]
    if len(defs) != 1:
        raise RuntimeError("Unexpected HiSAR source: " + name)
    env = {"nn": nn, "torch": torch, "__name__": __name__}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), env)
    return env[name]


MLPDecoder = _native("observation_transition_probe", "MLPDecoder")
autoregressive_rollout = _native("rollout_probe", "autoregressive_rollout")

# Entry order: five vital signs, their trends/delays and the medication history.
# Map carried values, age, log count and delay from the 34-field common schema
# into HiSAR's value, observed, count, delta and numeric metadata channels.
COL = [0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 20, 24, 28, 32, 9, 10, 11, 12, 33]
CONCEPT = [0, 1, 0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 5, 5, 5]
CATEGORY = [0, 0, 1, 1, 2, 3, 3]  # circulation, respiratory, temperature, medication
UNIT = [0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 8, 9, 8, 7, 9]


def _build(cfg):
    dim = cfg["dim"]
    ec = StructuredEncoderConfig(latent_dim=dim, metadata_dim=cfg["meta"],
                                 max_category_value_id=1, concept_pooling="attention",
                                 category_pooling="attention")

    def variables(is_action):
        ix = [14, 15] if is_action else list(range(len(COL)))
        concepts = [CONCEPT[i] for i in ix]
        return StructuredFeatureEncoder(
            feature_ids=torch.tensor([COL[i] for i in ix]),
            concept_ids=torch.tensor(concepts),
            category_ids=torch.tensor([CATEGORY[c] for c in concepts]),
            type_ids=torch.tensor([int(COL[i] in (10, 33)) for i in ix]),
            role_ids=torch.full((len(ix),), int(is_action), dtype=torch.long),
            unit_ids=torch.tensor([UNIT[i] for i in ix]),
            num_total_features=34, num_concepts=7, num_categories=4,
            num_types=2, num_roles=2, num_units=10, config=ec)

    pc = AdaLNPredictorConfig(latent_dim=dim, hidden_dim=dim, depth=cfg["depth"],
                              num_heads=4, max_seq_len=73)
    net = StructuredEHRLeWM(
        state_encoder=variables(False), action_encoder=variables(True),
        demo_encoder=StructuredDemographicsEncoder(dim, hidden_dim=dim//2, race_buckets=1),
        predictor=AdaLNActionConditionedPredictor(pc),
        sigreg=SIGReg(knots=17, num_proj=cfg["projections"]),
        projector=ProjectionHead(dim, 4*dim, dim), pred_proj=ProjectionHead(dim, 4*dim, dim))
    return net, MLPDecoder(dim, 2, 2*dim, 2, 0.1)


def _batch(x, future=None):
    b = len(x)
    val = x[..., COL]
    known = x[..., 13:33:4] > 0.5
    age = x[..., 14:33:4] * 24.
    nobs = x[..., 15:33:4].clamp(0, 4).expm1()
    obs = torch.ones_like(val, dtype=torch.bool)
    count = torch.ones_like(val)
    delta = torch.zeros_like(val)
    vit = CONCEPT[:14]
    obs[..., :14] = known[..., vit]
    count[..., :14] = nobs[..., vit]
    delta[..., :14] = age[..., vit]
    obs[..., 14] = x[..., 33] < 0.5
    active = x.abs().sum(-1) > 0
    obs &= active.unsqueeze(-1)
    # For the transition t -> t+1 use the dose at t. At the final observed
    # state the first specified half-hour action replaces the historical one.
    a = x[..., 9:11]
    available = obs[..., 14:16]
    if future is not None:
        a = torch.cat([a[:, :-1], future], 1)
        available = torch.cat([available[:, :-1], torch.ones_like(future, dtype=torch.bool)], 1)
    return dict(state_value=val, state_observed=obs, state_count=count, state_delta=delta,
                state_category_value_id=torch.zeros_like(val, dtype=torch.long),
                action_value=a, action_observed=available, action_count=available.float(),
                action_delta=torch.zeros_like(a), action_category_value_id=torch.zeros_like(a, dtype=torch.long),
                # No demographics on the common input panel.
                demo_numeric=x.new_zeros((b, 2)), demo_categorical=x.new_zeros((b, 2), dtype=torch.long))


def _tensor(v, dev):
    return torch.as_tensor(v, device=dev, dtype=torch.float32)


def _predict(net, head, cfg, dev):
    net.eval()
    head.eval()
    w, bs = cfg["history"], cfg["batch"]

    @torch.no_grad()
    def predict(x, a):
        if x.shape[1:] != (48, 34) or a.shape != (len(x), 8, 2):
            raise ValueError("HiSAR needs [N,48,34] observations and [N,8,2] actions")
        output = np.empty((len(x), 8, 2), np.float32)
        for start in range(0, len(x), bs):
            k = slice(start, start+bs)
            data = _batch(_tensor(x[k, -w:], dev), _tensor(a[k], dev))
            z = net.projector(net.encode_state(data)[0])
            act = net.encode_action(data)[0]
            demo = net.demo_encoder(data["demo_numeric"], data["demo_categorical"])
            # Official rollout function expects a target suffix for diagnostics.
            # Supply only zeros and discard that suffix on return.
            dummy = z.new_zeros(len(z), 8, z.size(-1))
            pred, _ = autoregressive_rollout(
                net, demo_emb=demo, state_space=torch.cat([z, dummy], 1), action_emb=act,
                context_hours=w, horizon_hours=8, context_window=w)
            output[k] = head(pred).cpu().numpy()
        return output

    return predict


def load(out, device):
    key = "hisar_smoke" if os.getenv("WM_SMOKE") == "1" else "hisar"
    saved = torch.load(Path(out)/(key + "_best.pt"), map_location=device, weights_only=True)
    net, head = _build(saved["cfg"])
    net.load_state_dict(saved["net"])
    head.load_state_dict(saved["head"])
    return _predict(net.to(device), head.to(device), saved["cfg"], device)


def fit(train, valid, seed, out, device):
    smoke = os.getenv("WM_SMOKE") == "1"
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    cfg = dict(dim=64, meta=32, depth=2, projections=32, history=12,
               batch=16 if smoke else 128, epochs=1 if smoke else 10,
               probe_epochs=1 if smoke else 40)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    key = "hisar_smoke" if smoke else "hisar"
    target = out / (key + "_best.pt")
    log = out / (key + "_train.jsonl")
    start = time.monotonic()
    net, head = _build(cfg)
    net.to(dev)
    head.to(dev)
    bs, w = cfg["batch"], cfg["history"]

    # All 34 columns exist only before titration. Fit JEPA on genuine adjacent
    # history states; fit the probe on encoded observations, as in HiSAR.
    # Do not pad unavailable post-action covariates or fine-tune on forecasts.
    def inputs(panel):
        part = slice(0, 32) if smoke else slice(None)
        x = _tensor(panel["x"][part], dev)
        if x.shape[1:] != (48, 34) or not len(x) or not x.isfinite().all():
            raise ValueError("Check HiSAR history and missingness indicators")
        return x

    tr, va = inputs(train), inputs(valid)
    log.write_text(json.dumps(dict(seed=int(seed), train=len(tr), valid=len(va), config=cfg,
                                   params=sum(p.numel() for p in net.parameters()),
                                   probe_params=sum(p.numel() for p in head.parameters()))) + "\n")

    def status(**row):
        row["seconds"] = round(time.monotonic() - start, 2)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("HiSAR", seed, row, flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=1.e-4, weight_decay=1.e-3)
    steps = math.ceil(len(tr)/bs) * cfg["epochs"]
    warm = max(1, round(steps * 0.01))

    def factor(i):
        if i < warm:
            return (i + 1) / warm
        return 0.55 + 0.45 * math.cos(math.pi*(i-warm)/max(steps-warm, 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    best, stale = math.inf, 0
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        total = tr.new_zeros(())
        for j, ix in enumerate(torch.randperm(len(tr), device=dev).split(bs)):
            opt.zero_grad(set_to_none=True)
            loss = net(_batch(tr[ix, -(w+1):]))["loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            total += loss.detach() * len(ix)
            if epoch == 1 and j == 9:
                status(stage="latent", batches=10, total_batches=math.ceil(len(tr)/bs))
        net.eval()
        with torch.no_grad():
            val = sum(net(_batch(x[:, -(w+1):]))["loss"] * len(x) for x in va.split(bs))/len(va)
            val = float(val)
        if not np.isfinite(val):
            raise ArithmeticError("Nonfinite HiSAR validation loss")
        if val < best:
            best, stale = val, 0
            torch.save(dict(cfg=cfg, net=net.state_dict()), target)
        else:
            stale += 1
        status(stage="latent", epoch=epoch, train_loss=float(total/len(tr)), val=val, best=best)
        if stale >= 3:
            break

    net.load_state_dict(torch.load(target, map_location=dev, weights_only=True)["net"])
    net.requires_grad_(False).eval()

    @torch.no_grad()
    def collect(x):
        rows = []
        for xx in x.split(bs):
            b = _batch(xx[:, -(w+1):])
            z = net.projector(net.encode_state(b)[0])
            rows.append(torch.cat([z, b["state_value"][..., :2], b["state_observed"][..., :2]], -1)
                        .flatten(0, 1))
        pool = torch.cat(rows)
        return pool[pool[:, -2:].any(-1)]

    ztr, zva = collect(tr), collect(va)
    if not len(ztr) or not len(zva):
        raise ValueError("No observed history HR/MAP for the frozen-state probe")

    def squared(data):
        err = (head(data[:, :-4]) - data[:, -4:-2]).square()
        return (err * data[:, -2:]).sum()

    opt = torch.optim.AdamW(head.parameters(), lr=1.e-3, weight_decay=1.e-4)
    best, stale = math.inf, 0
    for epoch in range(1, cfg["probe_epochs"] + 1):
        head.train()
        for ix in torch.randperm(len(ztr), device=dev).split(4096):
            data = ztr[ix]
            opt.zero_grad(set_to_none=True)
            loss = squared(data)/data[:, -2:].sum().clamp_min(1)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val = float(sum(squared(v) for v in zva.split(4096))/zva[:, -2:].sum())
        if not np.isfinite(val):
            raise ArithmeticError("Nonfinite HiSAR probe loss")
        if val < best:
            best, stale = val, 0
            torch.save(dict(cfg=cfg, net=net.state_dict(), head=head.state_dict()), target)
        else:
            stale += 1
        status(stage="probe", epoch=epoch, val=val, best=best)
        if stale >= 4:
            break

    predict = load(out, dev)
    x, a = valid["x"][:8], valid["a"][:8]
    perturbed = np.array(a, copy=True)
    perturbed[:, 4:, 0] += 1.0
    pred1, pred2 = predict(x, a), predict(x, perturbed)
    np.testing.assert_allclose(pred1[:, :4], pred2[:, :4], rtol=0, atol=1.e-6)
    if not np.isfinite(pred1).all():
        raise ArithmeticError("Nonfinite HiSAR prediction")
    status(stage="prefix_check", drift=float(np.abs(pred1[:, :4]-pred2[:, :4]).max()))
    return predict
