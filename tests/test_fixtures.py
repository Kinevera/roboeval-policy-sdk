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


# ---------------------------------------------------------------------------------------
# openarm-code-v1 fixture members (issue #4)
# ---------------------------------------------------------------------------------------
import json

from roboeval_policy_sdk.abi import openarm_code_v1 as code_abi
from roboeval_policy_sdk.fixtures.format import EpisodeFixture, Fixture
from roboeval_policy_sdk.observation import CodeObservation, Observation
from tests import _codev1

_CAMS = code_abi.CAMERA_KEYS


def _random_code_step(rng, language):
    depth = {}
    for c in _CAMS:
        d = rng.uniform(0.3, 3.0, code_abi.DEPTH_SHAPE).astype(np.float32)
        d[:8, :] = code_abi.DEPTH_INVALID
        depth[c] = d
    k = {}
    t = {}
    for c in _CAMS:
        kk = _codev1.intrinsics()
        kk[0, 0] = kk[1, 1] = rng.uniform(300.0, 600.0)
        k[c] = kk
        tt = _codev1.camera_to_base()
        tt[:3, 3] = rng.uniform(-1.0, 1.0, 3)
        t[c] = tt
    step = CodeObservation(
        images={c: rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for c in _CAMS},
        state=rng.uniform(-0.5, 0.5, 16).astype(np.float32),
        language=language, depth=depth, intrinsics=k, camera_to_base=t)
    code_abi.validate_observation(step)
    return step


def _random_code_fixture(n_episodes=2, n_steps=2, seed=0):
    rng = np.random.default_rng(seed)
    episodes = []
    for e in range(n_episodes):
        lang = f"episode {e} language"
        episodes.append(EpisodeFixture(
            seed=100 + e, language=lang,
            steps=[_random_code_step(rng, lang) for _ in range(n_steps)]))
    return Fixture(name="rt-code", policy_api="openarm-code-v1", episodes=episodes)


def _assert_same(a, b, dtype_expected):
    assert type(a) is np.ndarray
    assert a.dtype == b.dtype == dtype_expected
    assert np.array_equal(a, b)


def test_code_v1_round_trip_keeps_arrays_and_dtypes(tmp_path):
    fx = _random_code_fixture(2, 2)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    loaded = load_fixture(path)
    assert loaded.name == fx.name and loaded.policy_api == fx.policy_api
    assert len(loaded.episodes) == 2
    for want_ep, got_ep in zip(fx.episodes, loaded.episodes, strict=True):
        assert got_ep.seed == want_ep.seed and got_ep.language == want_ep.language
        assert len(got_ep.steps) == len(want_ep.steps) == 2
        for want, got in zip(want_ep.steps, got_ep.steps, strict=True):
            assert type(got) is CodeObservation
            assert got.language == want.language
            _assert_same(got.state, want.state, np.float32)
            for c in _CAMS:
                _assert_same(got.images[c], want.images[c], np.uint8)
                _assert_same(got.depth[c], want.depth[c], np.float32)
                _assert_same(got.intrinsics[c], want.intrinsics[c], np.float64)
                _assert_same(got.camera_to_base[c], want.camera_to_base[c], np.float64)
            code_abi.validate_observation(got)


def test_openarm_v1_round_trip_keeps_arrays_and_dtypes(tmp_path):
    fx = make_synthetic_fixture(2, 2, seed=1)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    loaded = load_fixture(path)
    assert loaded.policy_api == "openarm-v1"
    for want_ep, got_ep in zip(fx.episodes, loaded.episodes, strict=True):
        assert len(got_ep.steps) == 2
        for want, got in zip(want_ep.steps, got_ep.steps, strict=True):
            assert type(got) is Observation
            _assert_same(got.state, want.state, np.float32)
            for c in abi.CAMERA_KEYS:
                _assert_same(got.images[c], want.images[c], np.uint8)


def test_openarm_v1_save_writes_exactly_the_0_1_0_members(tmp_path):
    path = tmp_path / "fx.npz"
    save_fixture(make_synthetic_fixture(1, 1), path)
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == sorted(
            ["meta", "ep0_front", "ep0_high_opposite", "ep0_wrist_left", "ep0_wrist_right",
             "ep0_state"])


def test_a_0_1_0_fixture_still_loads_as_observations(tmp_path):
    path = tmp_path / "old.npz"
    rng = np.random.default_rng(5)
    lang = "Pack one required item into the carton and leave it stable."
    meta = {"name": "old", "policy_api": "openarm-v1",
            "episodes": [{"seed": 3, "language": lang, "n_steps": 2}]}
    imgs = {c: rng.integers(0, 256, (2, 360, 640, 3), dtype=np.uint8) for c in abi.CAMERA_KEYS}
    state = rng.uniform(-0.5, 0.5, (2, 16)).astype(np.float32)
    np.savez_compressed(
        path, meta=np.array(json.dumps(meta)),
        ep0_front=imgs["front"], ep0_high_opposite=imgs["high_opposite"],
        ep0_wrist_left=imgs["wrist_left"], ep0_wrist_right=imgs["wrist_right"],
        ep0_state=state)
    loaded = load_fixture(path)
    assert loaded.name == "old" and loaded.policy_api == "openarm-v1"
    assert loaded.episodes[0].seed == 3
    steps = loaded.episodes[0].steps
    assert len(steps) == 2
    for t, obs in enumerate(steps):
        assert type(obs) is Observation
        assert np.array_equal(obs.state, state[t])
        for c in abi.CAMERA_KEYS:
            assert np.array_equal(obs.images[c], imgs[c][t])
        abi.validate_observation(obs)


def test_code_v1_save_writes_exactly_eighteen_members_per_episode(tmp_path):
    path = tmp_path / "fx.npz"
    save_fixture(_random_code_fixture(1, 1), path)
    expected = {"meta", "ep0_state"}
    for c in _CAMS:
        expected |= {f"ep0_{c}", f"ep0_{c}_depth", f"ep0_{c}_K", f"ep0_{c}_T"}
    with np.load(path, allow_pickle=False) as data:
        assert len(data.files) == 18
        assert set(data.files) == expected


def test_code_v1_fixture_is_pickle_free(tmp_path):
    path = tmp_path / "fx.npz"
    save_fixture(_random_code_fixture(1, 1), path)
    with np.load(path, allow_pickle=False) as data:
        for name in data.files:
            assert data[name].dtype != object, name


def _rewrite(path, drop=(), meta=None, extra=None):
    with np.load(path, allow_pickle=False) as data:
        members = {k: data[k] for k in data.files}
    for key in drop:
        del members[key]
    if meta is not None:
        members["meta"] = np.array(json.dumps(meta))
    members.update(extra or {})
    np.savez_compressed(path, **members)


def _read_meta(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"][()]))


@pytest.mark.parametrize("suffix", ["_depth", "_K", "_T"])
def test_missing_code_v1_member_is_unreadable_fixture(tmp_path, suffix):
    path = tmp_path / "fx.npz"
    save_fixture(_random_code_fixture(1, 1), path)
    _rewrite(path, drop=[f"ep0_wrist_left{suffix}"])
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(path)
    msg = str(exc.value)
    assert msg.startswith("unreadable fixture:")
    assert f"ep0_wrist_left{suffix}" in msg
    assert "pickle" not in msg


def test_unknown_members_and_meta_keys_are_ignored(tmp_path):
    fx = _random_code_fixture(1, 1)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    meta = _read_meta(path)
    meta["layout_id"] = "x"
    meta["recorded_steps"] = 4
    meta["episodes"][0]["layout_id"] = "y"
    _rewrite(path, meta=meta, extra={"extra_member": np.arange(3)})
    loaded = load_fixture(path)
    got = loaded.episodes[0].steps[0]
    want = fx.episodes[0].steps[0]
    assert np.array_equal(got.state, want.state)
    for c in _CAMS:
        assert np.array_equal(got.depth[c], want.depth[c])


def test_code_v1_depth_is_returned_as_stored(tmp_path):
    fx = _random_code_fixture(1, 1)
    fx.episodes[0].steps[0].depth["front"][100, 100] = np.inf
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    got = load_fixture(path).episodes[0].steps[0]
    assert got.depth["front"][100, 100] == np.inf
    with pytest.raises(code_abi.ContractViolation) as exc:
        code_abi.validate_observation(got)
    assert exc.value.verdict.value == "non_finite"


def test_save_refuses_non_code_observations_for_a_code_v1_fixture(tmp_path):
    base = make_synthetic_fixture(1, 1)
    fx = Fixture("bad", "openarm-code-v1", base.episodes)
    path = tmp_path / "fx.npz"
    with pytest.raises(TypeError, match="CodeObservation"):
        save_fixture(fx, path)
    assert not path.exists()


def test_load_returns_unpinned_code_v1_arrays(tmp_path, monkeypatch):
    path = tmp_path / "fx.npz"
    save_fixture(_random_code_fixture(1, 2), path)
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
    assert max(reads.values()) == 1, reads
    assert len(reads) == 18
    for obs in loaded.episodes[0].steps:
        assert obs.state.base is None
        for c in _CAMS:
            for field in (obs.images, obs.depth, obs.intrinsics, obs.camera_to_base):
                assert type(field[c]) is np.ndarray and field[c].base is None


# ---------------------------------------------------------------------------------------
# synthetic openarm-code-v1 fixture
# ---------------------------------------------------------------------------------------
def _synthetic_code(**kw):
    return make_synthetic_fixture(policy_api="openarm-code-v1", **kw)


def test_synthetic_code_v1_fixture_is_valid_on_every_step():
    fx = _synthetic_code(n_episodes=2, n_steps=3, seed=0)
    assert fx.policy_api == "openarm-code-v1"
    assert len(fx.episodes) == 2
    for ep in fx.episodes:
        assert len(ep.steps) == 3
        for obs in ep.steps:
            assert type(obs) is CodeObservation
            code_abi.validate_observation(obs)


def test_synthetic_code_v1_content():
    fx = _synthetic_code(n_episodes=2, n_steps=2, seed=3)
    lang = "Pick up the red box and place it on the blue plate."
    for ep in fx.episodes:
        assert ep.language == lang
        for obs in ep.steps:
            assert obs.language == lang
            assert obs.state.dtype == np.float32 and obs.state.shape == (16,)
            for c in _CAMS:
                assert obs.images[c].dtype == np.uint8
                assert len(np.unique(obs.images[c])) > 1
                d = obs.depth[c]
                assert np.all(np.isfinite(d)) and np.all(d >= 0)
                zero = d == 0.0
                assert zero.any() and (d > 0).any()
                # the zero pixels form whole rows (a band)
                assert np.array_equal(zero.all(axis=1), zero.any(axis=1))
                k = obs.intrinsics[c]
                assert k.dtype == np.float64
                assert np.array_equal(
                    k, np.array([[457.0, 0, 320.0], [0, 457.0, 180.0], [0, 0, 1.0]]))
                t = obs.camera_to_base[c]
                assert t.dtype == np.float64
                assert np.array_equal(t[3], [0, 0, 0, 1])
                r = t[:3, :3]
                assert np.abs(r.T @ r - np.eye(3)).max() < 1e-12
                assert abs(np.linalg.det(r) - 1.0) < 1e-12


def _all_arrays(fx):
    for ep in fx.episodes:
        for obs in ep.steps:
            yield obs.state
            for c in _CAMS:
                yield obs.images[c]
                yield obs.depth[c]
                yield obs.intrinsics[c]
                yield obs.camera_to_base[c]


def test_synthetic_code_v1_is_deterministic():
    a = _synthetic_code(n_episodes=1, n_steps=2, seed=4)
    b = _synthetic_code(n_episodes=1, n_steps=2, seed=4)
    c = _synthetic_code(n_episodes=1, n_steps=2, seed=5)
    assert all(np.array_equal(x, y) for x, y in zip(_all_arrays(a), _all_arrays(b), strict=True))
    assert not np.array_equal(a.episodes[0].steps[0].images["front"],
                              c.episodes[0].steps[0].images["front"])
    assert a.name == "synthetic-code-v1-4"


def test_synthetic_default_is_still_openarm_v1():
    a = make_synthetic_fixture(seed=7)
    b = make_synthetic_fixture(seed=7, policy_api="openarm-v1")
    assert a.policy_api == b.policy_api == "openarm-v1" and a.name == b.name == "synthetic-7"
    for ea, eb in zip(a.episodes, b.episodes, strict=True):
        assert ea.seed == eb.seed and ea.language == eb.language
        assert ea.language == "Pack one required item into the carton and leave it stable."
        for oa, ob in zip(ea.steps, eb.steps, strict=True):
            assert type(oa) is Observation and type(ob) is Observation
            assert np.array_equal(oa.state, ob.state)
            for c in abi.CAMERA_KEYS:
                assert np.array_equal(oa.images[c], ob.images[c])


def test_synthetic_unknown_policy_api_raises_value_error():
    with pytest.raises(ValueError, match="openarm-v9"):
        make_synthetic_fixture(policy_api="openarm-v9")


def test_synthetic_code_v1_round_trips(tmp_path):
    fx = _synthetic_code(n_episodes=1, n_steps=2, seed=2)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    loaded = load_fixture(path)
    assert loaded.policy_api == "openarm-code-v1"
    for x, y in zip(_all_arrays(fx), _all_arrays(loaded), strict=True):
        assert x.dtype == y.dtype and np.array_equal(x, y)


# ---------------------------------------------------------------------------------------
# every member holds meta n_steps steps
# ---------------------------------------------------------------------------------------
def _fixture_for(api, tmp_path):
    path = tmp_path / "fx.npz"
    if api == "openarm-code-v1":
        save_fixture(_random_code_fixture(1, 2), path)
    else:
        save_fixture(make_synthetic_fixture(1, 2, seed=1), path)
    return path


_STEP_CASES = [("openarm-v1", "ep0_front"), ("openarm-v1", "ep0_state"),
               ("openarm-code-v1", "ep0_front"), ("openarm-code-v1", "ep0_state"),
               ("openarm-code-v1", "ep0_front_depth")]


@pytest.mark.parametrize("api", ["openarm-v1", "openarm-code-v1"])
def test_member_with_too_few_steps_is_unreadable_fixture(tmp_path, api):
    path = _fixture_for(api, tmp_path)
    meta = _read_meta(path)
    meta["episodes"][0]["n_steps"] = 3
    _rewrite(path, meta=meta)
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(path)
    msg = str(exc.value)
    assert msg.startswith("unreadable fixture:")
    assert "3" in msg and "2" in msg


@pytest.mark.parametrize("api, member", _STEP_CASES)
def test_a_single_short_member_is_named(tmp_path, api, member):
    path = _fixture_for(api, tmp_path)
    with np.load(path, allow_pickle=False) as data:
        short = data[member][:1].copy()
    _rewrite(path, extra={member: short})
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(path)
    msg = str(exc.value)
    assert msg.startswith("unreadable fixture:")
    assert member in msg and "1" in msg and "2" in msg


@pytest.mark.parametrize("api", ["openarm-v1", "openarm-code-v1"])
def test_member_with_too_many_steps_is_unreadable_fixture(tmp_path, api):
    path = _fixture_for(api, tmp_path)
    meta = _read_meta(path)
    meta["episodes"][0]["n_steps"] = 1
    _rewrite(path, meta=meta)
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(path)
    assert str(exc.value).startswith("unreadable fixture:")


@pytest.mark.parametrize("bad", ["2", 2.0, True, None, -1])
def test_non_integer_n_steps_is_unreadable_fixture(tmp_path, bad):
    path = _fixture_for("openarm-v1", tmp_path)
    meta = _read_meta(path)
    meta["episodes"][0]["n_steps"] = bad
    _rewrite(path, meta=meta)
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(path)
    assert str(exc.value).startswith("unreadable fixture:")


# --- The on-disk member names are the format's wire contract. ----------------------------
# These two tests spell the member names out as literals: nothing here goes through the
# package's own name table, so a swap of the suffixes on both sides cannot hide.

def test_load_puts_each_literal_member_into_its_field(tmp_path):
    """A code-v1 file written by hand: `_K` is intrinsics, `_T` is camera_to_base."""
    path = tmp_path / "hand.npz"
    lang = "hand written"
    meta = {"name": "hand", "policy_api": "openarm-code-v1",
            "episodes": [{"seed": 1, "language": lang, "n_steps": 2}]}
    members = {"meta": np.array(json.dumps(meta)),
               "ep0_state": np.full((2, 16), 0.25, np.float32)}
    expected = {}
    for ci, cam in enumerate(("front", "high_opposite", "wrist_left", "wrist_right")):
        base = 10.0 * (ci + 1)
        k = np.stack([np.full((3, 3), base + 1.0 + s) for s in range(2)])
        t = np.stack([np.full((4, 4), base + 5.0 + s) for s in range(2)])
        depth = np.stack([np.full((360, 640), base + 7.0 + s, np.float32) for s in range(2)])
        img = np.stack([np.full((360, 640, 3), ci * 2 + s, np.uint8) for s in range(2)])
        members[f"ep0_{cam}"] = img
        members[f"ep0_{cam}_depth"] = depth
        members[f"ep0_{cam}_K"] = k
        members[f"ep0_{cam}_T"] = t
        expected[cam] = (img, depth, k, t)
    np.savez_compressed(path, **members)

    loaded = load_fixture(path)
    assert loaded.policy_api == "openarm-code-v1"
    steps = loaded.episodes[0].steps
    assert len(steps) == 2
    for s, obs in enumerate(steps):
        assert type(obs) is CodeObservation
        assert np.array_equal(obs.state, members["ep0_state"][s])
        for cam, (img, depth, k, t) in expected.items():
            assert np.array_equal(obs.images[cam], img[s])
            assert np.array_equal(obs.depth[cam], depth[s])
            assert np.array_equal(obs.intrinsics[cam], k[s])
            assert obs.intrinsics[cam].shape == (3, 3)
            assert np.array_equal(obs.camera_to_base[cam], t[s])
            assert obs.camera_to_base[cam].shape == (4, 4)


def test_save_writes_each_field_under_its_literal_member_name(tmp_path):
    """Open a saved code-v1 file with plain numpy: `_K` holds the intrinsics, `_T` the pose."""
    path = tmp_path / "saved.npz"
    fx = _random_code_fixture(1, 3, seed=11)
    save_fixture(fx, path)
    steps = fx.episodes[0].steps
    with np.load(path, allow_pickle=False) as data:
        for cam in ("front", "high_opposite", "wrist_left", "wrist_right"):
            assert data[f"ep0_{cam}_K"].shape == (3, 3, 3)
            assert data[f"ep0_{cam}_T"].shape == (3, 4, 4)
            assert data[f"ep0_{cam}_depth"].shape == (3, 360, 640)
            assert np.array_equal(
                data[f"ep0_{cam}_K"], np.stack([o.intrinsics[cam] for o in steps]))
            assert np.array_equal(
                data[f"ep0_{cam}_T"], np.stack([o.camera_to_base[cam] for o in steps]))
            assert np.array_equal(
                data[f"ep0_{cam}_depth"], np.stack([o.depth[cam] for o in steps]))
            assert np.array_equal(
                data[f"ep0_{cam}"], np.stack([o.images[cam] for o in steps]))


# --- A member that cannot be decompressed is an unreadable fixture, not a traceback. -------

def _member_data_span(raw: bytes, path, member: str) -> tuple[int, int]:
    import zipfile

    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
    off = info.header_offset
    name_len = int.from_bytes(raw[off + 26:off + 28], "little")
    extra_len = int.from_bytes(raw[off + 28:off + 30], "little")
    start = off + 30 + name_len + extra_len
    return start, start + info.compress_size


def _corrupt_deflate_stream(path, member="ep0_front_depth.npy"):
    raw = bytearray(path.read_bytes())
    start, _ = _member_data_span(bytes(raw), path, member)
    raw[start + 20:start + 70] = b"\xff" * 50
    path.write_bytes(bytes(raw))


def _patch_member_headers(path, member, *, method=None, flag=None):
    """Rewrite the compression method and/or general-purpose flag of one member, in both its
    local header and its central-directory entry."""
    import struct

    raw = bytearray(path.read_bytes())
    name = member.encode()
    pos = 0
    while (pos := raw.find(b"PK\x03\x04", pos)) >= 0:
        n = struct.unpack("<H", raw[pos + 26:pos + 28])[0]
        if bytes(raw[pos + 30:pos + 30 + n]) == name:
            if flag is not None:
                raw[pos + 6:pos + 8] = struct.pack("<H", flag)
            if method is not None:
                raw[pos + 8:pos + 10] = struct.pack("<H", method)
        pos += 4
    pos = 0
    while (pos := raw.find(b"PK\x01\x02", pos)) >= 0:
        n = struct.unpack("<H", raw[pos + 28:pos + 30])[0]
        if bytes(raw[pos + 46:pos + 46 + n]) == name:
            if flag is not None:
                raw[pos + 8:pos + 10] = struct.pack("<H", flag)
            if method is not None:
                raw[pos + 10:pos + 12] = struct.pack("<H", method)
        pos += 4
    path.write_bytes(bytes(raw))


def _undecodable(tmp_path, kind):
    path = tmp_path / f"{kind}.npz"
    save_fixture(_random_code_fixture(1, 1), path)
    if kind == "corrupt_deflate":
        _corrupt_deflate_stream(path)
    elif kind == "unsupported_method":
        _patch_member_headers(path, "ep0_front_depth.npy", method=99)
    elif kind == "encrypted_member":
        _patch_member_headers(path, "ep0_front_depth.npy", flag=1)
    elif kind in ("lzma_bad_properties", "lzma_corrupt_body"):
        _recompress_lzma(path, "ep0_state.npy")
        raw = bytearray(path.read_bytes())
        start, _ = _member_data_span(bytes(raw), path, "ep0_state.npy")
        if kind == "lzma_bad_properties":
            raw[start + 4] = 0xFF  # a properties byte >= 225 is always refused
        else:
            raw[start + 12:start + 52] = b"\xff" * 40
        path.write_bytes(bytes(raw))
    return path


def _recompress_lzma(path, member):
    """Rewrite the archive with one member compressed by LZMA, all others as they were."""
    import zipfile

    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in parts.items():
            z.writestr(name, data, compress_type=(
                zipfile.ZIP_LZMA if name == member else zipfile.ZIP_STORED))


_UNDECODABLE = ["corrupt_deflate", "unsupported_method", "encrypted_member",
                "lzma_bad_properties", "lzma_corrupt_body"]


@pytest.mark.parametrize("kind", _UNDECODABLE)
def test_an_undecodable_member_is_an_unreadable_fixture(tmp_path, kind):
    path = _undecodable(tmp_path, kind)
    with pytest.raises(ParticipantVisibleError) as exc:
        load_fixture(path)
    assert str(exc.value).startswith("unreadable fixture:")
    assert "allow_pickle" not in str(exc.value)


def test_decompression_errors_include_the_optional_libraries_that_exist():
    import importlib
    import types

    from roboeval_policy_sdk.fixtures.format import _decompression_errors

    class FakeError(Exception):
        pass

    def importer(have):
        def _import(name):
            if name not in have:
                raise ImportError(name)
            return have[name]
        return _import

    zstd = types.SimpleNamespace(ZstdError=FakeError)
    assert _decompression_errors(importer({})) == ()
    assert _decompression_errors(importer({"compression.zstd": zstd})) == (FakeError,)
    both = _decompression_errors(importer(
        {"compression.zstd": zstd, "lzma": importlib.import_module("lzma")}))
    import lzma
    assert both == (lzma.LZMAError, FakeError)
    assert lzma.LZMAError in _decompression_errors()
