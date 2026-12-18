# self-check for ResSARL variants: run from crowd_nav/ with PYTHONPATH=.. python test_res.py <policy.config>
import sys, configparser, torch
from crowd_nav.policy.res_sarl import ResSARL, VARIANTS

pc = configparser.RawConfigParser(); pc.read(sys.argv[1]); pc.add_section('res')
torch.manual_seed(0)
B, k = 81, 4


def humans(n, seen):
    x = torch.rand(B, n, 7); x[:, :, 4] = 0.3; x[:, :, 6] = 0.6
    if seen:
        x[:, :, :2] = x[:, :, :2] * 4 - 2; x[:, :, 5] = x[:, :, :2].norm(dim=2)  # da < 3 m
    else:
        x[:, :, 0] = -6 + 0.25 * (x[:, :, 0] - .5); x[:, :, 1] = 0.25 * (x[:, :, 1] - .5); x[:, :, 2:4] = 0
        x[:, :, 5] = x[:, :, :2].norm(dim=2)  # placeholder after one lookahead step, da in [5.75, 6.25]
    return x


s = torch.rand(B, 6); s[:, 3] = 0.3
real = humans(k, True)
st = lambda h: torch.cat([s.unsqueeze(1).expand(-1, h.shape[1], -1), h], dim=2)
for v in VARIANTS:  # bmask included
    pc.set('res', 'variant', v); p = ResSARL(); p.configure(pc); m = p.model
    q = [m(st(torch.cat([real, humans(n, False)], dim=1))) for n in (0, 3, 15)]
    assert all(torch.allclose(q[0], x, atol=1e-6, rtol=1e-5) for x in q[1:]), (v, 'placeholder count changes Q')
    q0 = m(st(humans(5, False)))  # nobody seen
    qa = m(st(humans(20, True)))  # everybody seen
    assert torch.isfinite(q0).all() and torch.isfinite(qa).all(), v
    moved = real.clone(); moved[:, 0, :2] *= 0.5; moved[:, 0, 5] = moved[:, 0, :2].norm(dim=1)
    assert (m(st(moved)) - q[0]).abs().max() > 1e-4, (v, 'output ignores real humans')
    (q[0].sum() + q0.sum() + qa.sum()).backward()
    # gw.bias shifts every score equally, so softmax and e_i - e0 cancel it: its gradient is analytically zero
    assert all(torch.isfinite(t.grad).all() and (n == 'gw.bias' or t.grad.abs().sum() > 0) for n, t in m.named_parameters()), (v, 'dead or nan grad')
    print(v, 'ok, params', sum(t.numel() for t in m.parameters()))

# z_R - z_S = (1 - G) h0 with shared weights
pc.set('res', 'variant', 'res'); p = ResSARL(); p.configure(pc); r = p.model
pc.set('res', 'variant', 'sum'); p = ResSARL(); p.configure(pc); p.model.load_state_dict(r.state_dict()); sm = p.model
x = st(torch.cat([real, humans(3, False)], dim=1)); feats = {}
for name, net in (('r', r), ('s', sm)):
    net.mlp3.register_forward_hook(lambda mod, i, o, name=name: feats.__setitem__(name, i[0][:, 6:])); net(x)
g = torch.tensor(r.gate_values).sum()
h0 = r.mlp2(r.mlp1(torch.cat([s[:1], torch.tensor([[-6., 0, 0, 0, .3, 6, .6]])], dim=1)))[0]
assert torch.allclose(feats['r'][0] - feats['s'][0], (1 - g) * h0, atol=1e-5), 'centring identity'
print('identity ok')

# masked variants equal their unmasked parents when every slot is a real human, and build with the same init
from crowd_nav.policy.sarl import SARL
from crowd_nav.policy.var_sarl import VarSARL
ga = configparser.RawConfigParser(); ga.read(sys.argv[2])
for v, parent, cfg in (('amask', VarSARL, ga), ('bmask', SARL, pc), ('sent', VarSARL, ga)):
    torch.manual_seed(31415922); p = parent(); p.configure(cfg); a = p.model
    pc.set('res', 'variant', v); torch.manual_seed(31415922); p = ResSARL(); p.configure(pc); b = p.model
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) <= set(sa) and all(torch.equal(sa[k], sb[k]) for k in sb), (v, 'init differs from parent')
    x = st(humans(6, True))
    if v == 'sent':  # sentinel = exactly one x0 slot in unmasked A
        x0 = torch.tensor([-6., 0, 0, 0, .3, 6, .6]).expand(B, 1, 7); x = st(torch.cat([humans(6, True), x0], dim=1))
    assert torch.allclose(a(x), b(x), atol=1e-6), (v, 'all-seen output differs from parent')
    print(v, 'matches', parent.__name__, 'init and all-seen output; parent-only keys:', sorted(set(sa) - set(sb)))

# sentinel mass falls as more identical close humans appear (saturating count signal)
pc.set('res', 'variant', 'sent'); p = ResSARL(); p.configure(pc); sn = p.model; one = real[:, :1]; mass = []
for n in (1, 2, 4, 8):
    sn(st(one.expand(-1, n, -1))); mass.append(float(sn.gate_values[0]))
assert all(a > b for a, b in zip(mass, mass[1:])), mass
print('sentinel mass', [round(x, 3) for x in mass])
