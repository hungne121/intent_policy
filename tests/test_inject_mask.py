import numpy as np

from intent_policy.policies.inject_mask import chunk_mask, frame_mask, injected_windows


def ev(name, t, **k):
    return dict(event=name, t=t, **k)


def test_windows_pair_start_and_end():
    m = dict(
        events=[
            ev('x', 0.1),
            ev('injected_close_after_switch', 2.0),
            ev('inject_end', 2.5, kind='s1'),
            ev('phase', 3.0),
        ]
    )
    assert injected_windows(m) == [(2.0, 2.5)]


def test_no_event_no_mask_and_open_window_to_end():
    assert injected_windows(dict(events=[])) == []
    assert injected_windows(dict(events=[ev('injected_early_lift', 1.0)]), 9.0) == [(1.0, 9.0)]


def test_chunk_mask_exact_and_episode_boundary():
    fps = 10
    epi = np.r_[np.zeros(30, int), np.ones(30, int)]
    ts = np.r_[np.arange(30), np.arange(30)] / fps
    meta = {0: dict(events=[ev('injected_wrong_commit', 1.0), ev('inject_end', 1.5)]), 1: dict(events=[])}
    fm = frame_mask(epi, ts, meta)
    assert fm[:30].nonzero()[0].tolist() == list(range(10, 15)) and not fm[30:].any()
    cm = chunk_mask(fm, epi, np.array([8, 29, 33]), 8)
    assert cm[0].tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
    ]  # frames 8..15: 10..14 masked (end exclusive)
    assert not cm[1].any()  # frame 29 chunk runs into episode 1: other episode never masked
    assert not cm[2].any()  # episode without injection


def test_frame_before_window_keeps_its_unmasked_steps():
    epi = np.zeros(40, int)
    ts = np.arange(40) / 10
    fm = frame_mask(epi, ts, {0: dict(events=[ev('injected_early_lift', 2.0), ev('inject_end', 2.3)])})
    cm = chunk_mask(fm, epi, np.array([0, 25]), 10)
    assert not cm[0].any()  # window is beyond this chunk
    assert not cm[1].any()  # recovery frames after the window are trained


def test_fallback_end_is_return_above_phase():
    m = dict(
        events=[
            ev('injected_wrong_commit', 2.0),
            ev('phase', 3.0, phase='close'),
            ev('phase', 3.5, phase='return_above'),
        ]
    )
    assert injected_windows(m, 9.0) == [(2.0, 3.5)]
    m2 = dict(
        events=[ev('phase', 1.0, phase='return_above'), ev('injected_wrong_commit', 2.0)]
    )  # return_above BEFORE the start: ignored
    assert injected_windows(m2, 9.0) == [(2.0, 9.0)]
