import numpy as np
import pytest

from roboeval_policy_sdk.abi import openarm_v1 as abi
from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.fixtures.format import load_fixture, save_fixture
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture


def test_synthetic_fixture_is_abi_valid():
    fx = make_synthetic_fixture(n_episodes=2, n_steps=3, seed=0)
    assert fx.policy_api == abi.POLICY_API and len(fx.episodes) == 2
    for ep in fx.episodes:
        assert len(ep.steps) == 3
        for obs in ep.steps:
            abi.validate_observation(obs)


def test_synthetic_fixture_deterministic():
    a = make_synthetic_fixture(seed=7)
    b = make_synthetic_fixture(seed=7)
    assert np.array_equal(a.episodes[0].steps[0].images["front"],
                          b.episodes[0].steps[0].images["front"])


def test_save_load_roundtrip(tmp_path):
    fx = make_synthetic_fixture(n_episodes=2, n_steps=2, seed=1)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    loaded = load_fixture(path)
    assert loaded.name == fx.name and loaded.policy_api == fx.policy_api
    assert len(loaded.episodes) == len(fx.episodes) == 2
    for i in range(2):
        assert loaded.episodes[i].seed == fx.episodes[i].seed
        assert loaded.episodes[i].language == fx.episodes[i].language
        assert np.array_equal(loaded.episodes[i].steps[1].state, fx.episodes[i].steps[1].state)
        assert np.array_equal(loaded.episodes[i].steps[1].images["wrist_left"],
                              fx.episodes[i].steps[1].images["wrist_left"])


def _corrupt(tmp_path, kind: str):
    import zipfile

    path = tmp_path / f"{kind}.npz"
    if kind == "garbage":
        path.write_bytes(b"not an npz at all")
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "truncated":
        save_fixture(make_synthetic_fixture(n_episodes=1, n_steps=1, seed=0), path)
        raw = path.read_bytes()
        path.write_bytes(raw[: len(raw) // 2])
    elif kind == "zip_without_meta":
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("junk.txt", "hi")
    return path


@pytest.mark.parametrize("kind", ["garbage", "empty", "truncated", "zip_without_meta"])
def test_unreadable_fixture_is_a_typed_participant_error(tmp_path, kind):
    """Every corruption shape reads as one message, never a numpy traceback."""
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(_corrupt(tmp_path, kind))
    assert "unreadable fixture" in str(exc.value)


def test_unreadable_fixture_never_advises_allow_pickle(tmp_path):
    """numpy's fallback advice is to re-read the file as a pickle; fixtures are pickle-free."""
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(_corrupt(tmp_path, "garbage"))
    assert "allow_pickle" not in str(exc.value)
    assert "pickle" not in str(exc.value)


def test_load_reads_each_stack_once_and_returns_unpinned_arrays(tmp_path, monkeypatch):
    fx = make_synthetic_fixture(n_episodes=1, n_steps=4, seed=2)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)

    reads: dict[str, int] = {}
    real_load = np.load

    class _CountingNpz:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def __getitem__(self, key):
            reads[key] = reads.get(key, 0) + 1
            return self._inner[key]

    monkeypatch.setattr(np, "load", lambda *a, **kw: _CountingNpz(real_load(*a, **kw)))
    loaded = load_fixture(path)
    monkeypatch.undo()

    # Each stored array is decompressed exactly once, not once per step.
    assert max(reads.values()) == 1, reads
    # No returned array is a view pinning a whole (T, ...) stack.
    for obs in loaded.episodes[0].steps:
        assert obs.state.base is None
        assert all(img.base is None for img in obs.images.values())
