"""Frozen-clinical evaluation only. No clinical outcomes, scores or fitted weights."""
import numpy as np
import torch


NAMES = ("linear", "feedback", "feedback_half", "feedback_double", "feedback_clean")
PLAN_NAMES = ("hold", "taper", "stop")


def plans(a):
    """(N,8,C) -> (N,3,8,C). Only the first two bins are used."""
    assert a.ndim == 3 and a.size(1) == 8 and a.size(2) >= 2
    b = a[:, None, 1:2].expand(-1, 3, 8, -1).clone()
    b[:, :, :2] = a[:, None, :2]
    schedule = a.new_tensor([[1.] * 6, [2/3, 2/3, 1/3, 1/3, 0., 0.], [0.] * 6])
    b[:, :, 2:, 0] = a[:, None, 1:2, 0] * schedule
    return b


def _run(u, params, ticks, sub=1):
    """RK4 in double precision. Parallel linear and feedback twins in dimension 1."""
    rho, tau, gain, k, delay = (z[:, None, None] for z in params.T)
    k = k * k.new_tensor([0., 1.])[None, :, None]
    dt = 1. / sub
    d = y = c = torch.zeros_like(k)
    obs = torch.zeros_like(k).expand(-1, -1, 2).clone()
    tt = ticks.nan_to_num().clamp(0., 60.)[:, None]
    late = []

    def f(d, y, c):
        return (current - d) / rho, (gain*d - y + c) / tau, (k*(-y).relu() - c) / delay

    for minute in range(240):
        # Propagate the common prefix once, then branch the complete dynamical state.
        current = u[:, None, :1 if minute < 60 else 3, minute // 30]
        before = y
        for _ in range(sub):
            a1,b1,c1 = f(d, y, c)
            a2,b2,c2 = f(d + dt/2*a1, y + dt/2*b1, c + dt/2*c1)
            a3,b3,c3 = f(d + dt/2*a2, y + dt/2*b2, c + dt/2*c2)
            a4,b4,c4 = f(d + dt*a3, y + dt*b3, c + dt*c3)
            d = d + dt/6*(a1 + 2*a2 + 2*a3 + a4)
            y = y + dt/6*(b1 + 2*b2 + 2*b3 + b4)
            c = c + dt/6*(c1 + 2*c2 + 2*c3 + c4)
        if minute < 60:
            # Linear interpolation between integer endpoints as in the earlier bridge.
            frac = tt - minute
            obs = torch.where((frac > 0) & (frac <= 1), before + frac*(y - before), obs)
        if minute + 1 >= 120 and (minute + 1) % 30 == 0:
            late.append(y)
    return obs, torch.stack(late, -1)


def generate(x, a, chart60, noise_scale, seed=121889):
    """Yield (scenario, noisy prefix N x 2, clean MAP N x 3 x 5).

    Time in minutes, MAP standardized as (mmHg - 75)/15. Supply the complete
    eligible cohort once per evaluation, in the same order for every model.
    """
    n = len(x)
    assert n > 0 and x.ndim == 3 and x.size(-1) in (9, 34) and len(a) == n
    tick = torch.as_tensor(chart60, device=x.device, dtype=torch.float64)
    sd = torch.as_tensor(noise_scale, device=x.device, dtype=torch.float64).reshape(n, 1)
    assert tick.shape == (n, 2) and (sd.isfinite() & (sd >= 0)).all()
    mask = tick.isfinite()
    assert ((tick[mask] > 0) & (tick[mask] <= 60.001)).all()
    level, rate = (x[:, -1, j].double() for j in ((0, 1) if x.size(2) == 9 else (1, 9)))
    rate = rate.clamp(0, 15).log1p()
    u = plans(a)[:, :, :, 0].double().clamp(0, 15).log1p() - rate[:, None, None]
    u *= 5.207179 / 15.
    assert u.isfinite().all() and level.isfinite().all()
    rng = np.random.default_rng(seed)
    scales = np.array([[10,45], [45,10], [90,15], [15,90]])[rng.integers(4, size=n)]
    pars = np.column_stack([scales, rng.choice([.65,.85,1.15,1.35], n),
                            rng.choice([3.4,4.6], n), rng.choice([76.5,103.5], n)])
    p = torch.as_tensor(pars, device=x.device, dtype=torch.float64)
    eps = torch.as_tensor(rng.normal(size=(n, 2)), device=x.device) * sd
    early, late = _run(u, p, tick)
    assert early.isfinite().all() and late.isfinite().all()
    # The system is positively homogeneous in drug gain, including the ReLU term.
    # Holding random draws fixed makes half/double gain exact paired stress tests.
    for name, j, gain, noise in zip(NAMES, [0,1,1,1,1], [1.,1.,.5,2.,1.], [1.,1.,1.,1.,0.]):
        observed = (level[:, None] + gain*early[:, j] + noise*eps).masked_fill(~mask, torch.nan)
        target = level[:, None, None] + gain*late[:, j]
        yield name, observed.to(x.dtype), target.to(x.dtype)


def _check():
    torch.set_num_threads(2)
    n = 24
    rng = np.random.default_rng(23)
    a = torch.tensor(rng.uniform(0, 4, (n, 8, 2)), dtype=torch.float32)
    x = torch.zeros(n, 48, 9)
    x[:, -1, 1] = 3.25
    ticks = torch.tensor([[20.3, 54.8], [30., 60.], [float('nan'), 48.]] * (n // 3))
    sd = torch.full((n,1), 0.5)
    b = plans(a)
    assert torch.equal(b[:, :, :2], a[:, None, :2].expand(-1,3,-1,-1))
    assert (b[:,2,2:,0] == 0).all() and (b[:,:,2:,1] == a[:,None,1:2,1]).all()
    u = b[:,:,:,0].double().log1p() - np.log1p(3.25)
    p = torch.tensor([[10.,45.,1.,4.6,76.5], [90.,15.,.65,3.4,103.5]] * (n//2), dtype=torch.float64)
    obs, late = _run(u, p, ticks.double())
    fine_obs, fine = _run(u, p, ticks.double(), 2)
    err = max((late-fine).abs().max().item(), (obs-fine_obs).abs().max().item())
    assert err < 2.e-4, err
    sw_obs, sw = _run(u, p[:,[1,0,2,3,4]], ticks.double())
    torch.testing.assert_close(late[:,0], sw[:,0], atol=1.e-10, rtol=0.)
    torch.testing.assert_close(obs[:,0], sw_obs[:,0], atol=1.e-10, rtol=0.)
    assert (late[:,1]-sw[:,1]).abs().max() > .01
    p[:,2] *= 2
    dbl_obs, dbl = _run(u, p, ticks.double())
    torch.testing.assert_close(2*late, dbl)
    torch.testing.assert_close(2*obs, dbl_obs)
    alt = a.clone()
    alt[:,2:] = torch.nan
    for (name,e,y),(m,r,q) in zip(generate(x,a,ticks,sd), generate(x,alt,ticks,sd)):
        assert name == m and torch.equal(e.isfinite(),ticks.isfinite())
        torch.testing.assert_close(e,r,equal_nan=True)
        torch.testing.assert_close(y,q)
        assert y.shape == (n,3,5)
    print("OK: exchange symmetry, positive scaling, prefix invariance, interpolation and masks. RK4 max error", err)


if __name__ == "__main__":
    _check()
