"""Task-matched HiSAR sensitivity run. Use the published MLP architecture on
frozen *forecast* latents. Only training rows contribute targets or scaling."""
import json, os, math
from pathlib import Path
import torch
from torch import nn
from native_hisar import _build, _predict, _batch, _tensor, autoregressive_rollout

def fit(train, valid, seed, out, device):
    smoke = os.environ.get("WM_SMOKE") == "1"
    base = Path(__file__).parent/"private"/f"hisar_{seed}"/"hisar_best.pt"
    init = torch.load(base, weights_only=True, map_location=device)
    torch.manual_seed(seed)
    cfg = init["cfg"]
    net, head = _build(cfg)
    net.load_state_dict(init["net"])
    net = net.to(device).requires_grad_(False).eval()
    head = head.to(device)
    _, orig = _build(cfg)
    orig.load_state_dict(init["head"])
    orig = orig.to(device).requires_grad_(False).eval()
    w = cfg["history"]
    report = {}

    def mae(pred,y):
        return float((pred[...,1]-y[...,1]).abs().nanmean()*15.)

    @torch.no_grad()
    def collect(panel,diagnose=False):
        s = slice(0,32) if smoke else slice(None)
        x, a, y = (_tensor(panel[k][s],device) for k in ("x","a","y"))
        zz, pp = [], []
        for xx,aa in zip(x.split(128),a.split(128)):
            data = _batch(xx[:, -w:],aa)
            z = net.projector(net.encode_state(data)[0])
            act = net.condition_action_embeddings(net.encode_action(data)[0])
            demo = net.demo_encoder(data["demo_numeric"],data["demo_categorical"])
            p,_ = autoregressive_rollout(net,demo_emb=demo,
                    state_space=torch.cat((z,z.new_zeros(len(z),8,z.size(-1))),1),
                    action_emb=act,context_hours=w,horizon_hours=8,context_window=w)
            zz.append(z[:,-1])
            pp.append(p)
        z, p = torch.cat(zz), torch.cat(pp)
        assert p.shape == (len(x),8,cfg["dim"]) and p.isfinite().all()
        if diagnose:
            ix = x[:,-1,17] > 0
            report.update(origin_readout_mae=mae(orig(z[ix]),x[ix,-1,:2]),
                          original_rollout_mae=mae(orig(p),y),
                          origin_map_mean=float(x[ix,-1,1].mean()*15+75),
                          original_step1_map_mean=float(orig(p)[:,0,1].mean()*15+75),
                          origin_z_sd=float(z.std(0).mean()),
                          step1_z_sd=float(p[:,0].std(0).mean()),
                          step1_z_shift=float((p[:,0].mean(0)-z.mean(0)).abs().mean()))
            print("Original readout, validation only",report,flush=True)
        return p.reshape(-1,cfg["dim"]),y.reshape(-1,2)

    vx,vy = collect(valid,True)
    tx,ty = collect(train)
    mean,sd = tx.mean(0),tx.std(0).clamp_min(1.e-5)
    tx, vx = (tx-mean)/sd,(vx-mean)/sd
    good = ty.isfinite().any(1)
    tx,ty=tx[good],ty[good]
    opt = torch.optim.AdamW(head.parameters(),lr=1.e-3,weight_decay=1.e-4)
    best,stale = math.inf,0
    target = out/"readout.pt"
    for epoch in range(1,2 if smoke else 41):
        head.train()
        for ix in torch.randperm(len(tx),device=device).split(2048):
            pred = head(tx[ix])
            mask = ty[ix].isfinite()
            loss = ((pred-ty[ix].nan_to_num()).square())[mask].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val = float((head(vx)-vy).square().nanmean())
            assert math.isfinite(val)
        if val < best:
            best,stale = val,0
            torch.save(dict(epoch=epoch,mean=mean,sd=sd,head=head.state_dict()),target)
        else:
            stale += 1
        if stale>=4: break
    chosen=torch.load(target,weights_only=True,map_location=device)
    head.load_state_dict(chosen["head"])
    with torch.no_grad():
        report.update(task_rollout_mae=mae(head(vx),vy), selected_epoch=chosen["epoch"])
    print("Validation",report,flush=True)
    (out/"diagnostics.json").write_text(json.dumps(report,indent=2)+"\n")

    class Readout(nn.Module):
        def forward(self,z):
            return head((z-mean)/sd)
    return _predict(net,Readout(),cfg,device)
