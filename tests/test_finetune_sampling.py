"""37/QĐ-HL: fine-tune sampling (mix), E-run building blocks."""
import numpy as np
from tools.train_policy import frame_weights


def _meta():
    meta = {}
    k = 0
    for task, n, grp, cell in (('I2', 3, 'N1', None), ('I3', 3, 'N1', None), ('C1', 2, 'N1', None), ('I2', 2, 'CORR', 'i2_recover'), ('I3', 2, 'CORR', 'i3_s1_before')):
        for _ in range(n):
            meta[k] = dict(task_name=task, group=grp, corrective_cell=cell); k += 1
    return meta


def test_mix_mass_and_cell_balance():
    meta = _meta()
    ep = np.repeat(np.arange(len(meta)), [10, 10, 10, 20, 20, 20, 10, 10, 30, 30, 5, 5])      # unequal episode lengths
    w = frame_weights(ep, meta, 'mix', None, dict(new_group='CORR', new_fraction=0.2))
    grp = np.array([meta[int(e)]['group'] for e in ep]); cell = np.array([str(meta[int(e)]['corrective_cell']) for e in ep])
    assert abs(w.sum() - 1) < 1e-12 and abs(w[grp == 'CORR'].sum() - 0.2) < 1e-12
    assert abs(w[cell == 'i2_recover'].sum() - 0.1) < 1e-12 and abs(w[cell == 'i3_s1_before'].sum() - 0.1) < 1e-12
    task = np.array([meta[int(e)]['task_name'] for e in ep])
    orig = grp == 'N1'
    shares = [w[orig & (task == t)].sum() for t in ('I2', 'I3', 'C1')]
    assert np.allclose(shares, 0.8 / 3)                                                         # task balanced inside the original part


def test_mix_without_new_frames_is_task_balanced():
    meta = {k: v for k, v in _meta().items() if v['group'] == 'N1'}
    ep = np.repeat(np.arange(len(meta)), 4)
    a = frame_weights(ep, meta, 'mix', None, dict(new_group='CORR', new_fraction=0.2))
    b = frame_weights(ep, meta, 'task_balanced', None)
    assert np.allclose(a, b)


def test_e2m_is_proportional_and_deterministic():
    from tools.build_e_sets import CELLS, pick_e2m
    clean = {'i2_recover': range(40), 'i3_s1_before': range(59), 'i3_s1_after': range(59), 'i3_s2_before': range(45)}
    a = pick_e2m(clean, 93, 1000)
    assert sum(len(v) for v in a.values()) == 93 and a == pick_e2m(clean, 93, 1000)
    assert {c: len(v) for c, v in a.items()} == {'i2_recover': 18, 'i3_s1_before': 27, 'i3_s1_after': 27, 'i3_s2_before': 21}
    assert all(len(set(v)) == len(v) and max(v) < len(clean[c]) for c, v in a.items())
