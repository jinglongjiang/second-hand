# self-check for VarSARL variants: run from crowd_nav/ with PYTHONPATH=.. python test_var.py
import configparser
import torch
from crowd_nav.policy.policy_factory import policy_factory
from crowd_nav.policy.var_sarl import VARIANTS

pc = configparser.RawConfigParser(); pc.read('configs/policy.config'); pc.add_section('var')
for v in VARIANTS:
    pc.set('var', 'variant', v); torch.manual_seed(0); p = policy_factory['var_sarl'](); p.configure(pc); m = p.model
    x = torch.randn(4, 5, m.mlp1[0].in_features); x[:, :, :6] = x[:, :1, :6]; x[:, :, 11] = 1.0; x[:, 3:, 11] = 6.0  # humans 3,4 are placeholders
    with torch.no_grad():
        y = m(x); assert y.shape == (4, 1) and torch.isfinite(y).all(), v
        z = x.clone(); z[:, 3:, 6:11] += 3
        if v in ('mask', 'mask_t', 'mha', 'sa', 'pna', 'gated', 'pma', 'film', 'mean', 'pnaatt', 'gatedpna', 'mhgated'):  # every head masked: placeholders must not matter
            assert torch.allclose(m(z), y, atol=1e-5), v
        else:  # first head is plain SARL and still sees placeholders
            assert not torch.allclose(m(z), y, atol=1e-5), v
        assert torch.allclose(m(x[:, [2, 0, 1, 3, 4]]), y, atol=1e-5), v  # permutation invariant
        x[:, :, 11] = 6.0; assert torch.isfinite(m(x)).all(), v  # nobody seen
    print(v, 'ok', sum(q.numel() for q in m.parameters()))
for v in ('film_nm', 'pma_nm', 'gated_nm', 'pna_nm', 'mean_nm', 'mha_nm', 'sa_nm', 'pnaatt_nm', 'mask_t_nm', 'attmax_nm', 'twohead_nm', 'gatedpna_nm', 'mhgated_nm'):
    pc.set('var', 'variant', v); torch.manual_seed(0); p = policy_factory['var_sarl'](); p.configure(pc); m = p.model
    x = torch.randn(4, 5, m.mlp1[0].in_features); x[:, :, :6] = x[:, :1, :6]; x[:, :, 11] = 1.0; x[:, 3:, 11] = 6.0
    z = x.clone(); z[:, 3:, 6:11] += 3
    with torch.no_grad(): assert not torch.allclose(m(z), m(x), atol=1e-5) and torch.isfinite(m(x)).all(), v  # placeholders now count
    print(v, 'ok')
# size modifiers: sarl equals SARL on its own weights, +logn/+top5 are identity at N=5 and act at N=20
sp = policy_factory['sarl'](); sp.configure(pc); ref = sp.model
for v in ('sarl', 'sarl+logn', 'sarl+top5', 'gated_nm+logn', 'gated_nm+top5'):
    pc.set('var', 'variant', v); p = policy_factory['var_sarl'](); p.configure(pc); m = p.model
    base = ref if v.startswith('sarl') else None
    if base is None:
        pc.set('var', 'variant', 'gated_nm'); q = policy_factory['var_sarl'](); q.configure(pc); base = q.model
    m.load_state_dict(base.state_dict())
    with torch.no_grad():
        x5, x20 = (torch.randn(4, n, m.mlp1[0].in_features) for n in (5, 20))
        for x in (x5, x20): x[:, :, :6] = x[:, :1, :6]; x[:, :, 11] = 1.0
        assert torch.allclose(m(x5), base(x5), atol=1e-5), v
        m20, b20 = m.double()(x20.double()), base.double()(x20.double()); m.float(); base.float()
        assert torch.allclose(m20, b20, rtol=0, atol=1e-12) == (v == 'sarl'), v  # random-init logits are nearly flat, so float64
        assert torch.allclose(m(x20[:, torch.randperm(20)]), m(x20), atol=1e-5), v  # permutation invariant
    print(v, 'ok')
