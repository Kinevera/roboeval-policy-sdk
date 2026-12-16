"""A SystemExit raised by policy code is a failing outcome, never the tool's exit status (issue #15)."""
import numpy as np
import pytest

from roboeval_policy_sdk import ChunkedPolicy, ContractViolation, Verdict
from roboeval_policy_sdk.contract.runner import run_contract_test
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture
from tests._codev1 import make_code_fixture

N_STEPS = 3
FX = make_synthetic_fixture(n_episodes=2, n_steps=N_STEPS, seed=0)
API_FIXTURES = {
    "openarm-v1": FX,
    "openarm-code-v1": make_code_fixture(n_episodes=2, n_steps=N_STEPS),
}
EXITS = [SystemExit(0), SystemExit(3), SystemExit("bye \U0001F600"), SystemExit()]
EXIT_IDS = ["zero", "three", "text", "bare"]
SITES = ["factory", "reset", "predict", "verdict", "episode_report", "close"]


@pytest.fixture(params=sorted(API_FIXTURES))
def api_fx(request):
    return API_FIXTURES[request.param]


@pytest.fixture(params=EXITS, ids=EXIT_IDS)
def exc(request):
    return request.param


def _last_line(text):
    return text.splitlines()[-1]


def _expected_line(e):
    return "SystemExit" if not e.args else f"SystemExit: {e.args[0]}"


class Plain:
    """Duck-typed (not a Policy subclass, per ADR-0002); counts predicts per episode."""

    def reset(self, seed=None):
        self.n = 0

    def predict(self, observation):
        self.n += 1
        return np.zeros(16, dtype=np.float32)


def _policy_raising_at(site, e):
    """A policy class whose `site` raises `e`; everything else behaves."""
    ns = {}
    if site == "reset":
        def reset(self, seed=None):
            raise e
        ns["reset"] = reset
    elif site == "predict":
        def predict(self, observation):
            raise e
        ns["predict"] = predict
    elif site == "verdict":
        def verdict(self):
            raise e
        ns["verdict"] = verdict
    elif site == "episode_report":
        def episode_report(self):
            raise e
        ns["episode_report"] = episode_report
    elif site == "close":
        def close(self):
            raise e
        ns["close"] = close
    return type("P", (Plain,), ns)


def _factory_raising(e):
    def factory():
        raise e
    return factory


# --- Option A: policy_error where it happened, the run goes on ---------------------------------

def test_system_exit_from_the_factory_is_load_policy_error(exc):
    report = run_contract_test(_factory_raising(exc), FX)
    assert report.load_verdict is Verdict.POLICY_ERROR
    assert "SystemExit" in report.load_error
    assert report.episodes == []
    assert not report.passed


def test_system_exit_from_reset_is_episode_policy_error(exc):
    report = run_contract_test(_policy_raising_at("reset", exc), FX)
    assert not report.passed
    assert len(report.episodes) == 2
    for e in report.episodes:
        assert (e.steps_completed, e.verdict) == (0, Verdict.POLICY_ERROR)
        assert _last_line(e.error) == _expected_line(exc)
        assert e.policy_report_status == "absent"


def test_system_exit_from_reset_still_requests_the_report():
    class P(_policy_raising_at("reset", SystemExit(0))):
        def episode_report(self):
            return {"ok": True}

    report = run_contract_test(P, FX)
    assert [e.policy_report_status for e in report.episodes] == ["ok", "ok"]
    assert [e.verdict for e in report.episodes] == [Verdict.POLICY_ERROR] * 2


def test_system_exit_from_predict_has_plain_and_chunked_parity(api_fx, exc):
    class Chunk(ChunkedPolicy):
        def predict_chunk(self, observation):
            raise exc

    def shape(report):
        return [(e.verdict, e.steps_completed, _last_line(e.error),
                 e.policy_verdict_status, e.policy_report_status) for e in report.episodes]

    plain = run_contract_test(_policy_raising_at("predict", exc), api_fx)
    chunked = run_contract_test(Chunk, api_fx)
    assert shape(plain) == shape(chunked)
    assert shape(plain)[0][:3] == (Verdict.POLICY_ERROR, 0, _expected_line(exc))
    assert not plain.passed and not chunked.passed


def test_system_exit_from_reset_has_plain_and_chunked_parity(exc):
    class Chunk(ChunkedPolicy):
        def reset(self, seed=None):
            raise exc

        def predict_chunk(self, observation):
            return np.zeros((2, 16), dtype=np.float32)

    for report in (run_contract_test(_policy_raising_at("reset", exc), FX),
                   run_contract_test(Chunk, FX)):
        assert [(e.verdict, e.steps_completed) for e in report.episodes] == [
            (Verdict.POLICY_ERROR, 0)] * 2


def test_system_exit_from_verdict_ends_the_episode_with_policy_error(api_fx, exc):
    calls = []

    class P(Plain):
        def verdict(self):
            calls.append(self.n)
            if self.n == 2:                      # the poll after the second predict: k = 1
                raise exc

    class Reports(P):
        def episode_report(self):
            return {"n": self.n}

    report = run_contract_test(Reports, api_fx)
    assert not report.passed
    assert len(report.episodes) == 2
    for e in report.episodes:
        assert e.steps_completed == 1
        assert e.verdict is Verdict.POLICY_ERROR
        assert _last_line(e.error) == _expected_line(exc)
        assert e.policy_verdict_status == "error"
        assert e.policy_report_status == "ok"
    assert calls == [1, 2, 1, 2]                 # once per poll, never again after the exit
    assert len(report.latencies_ms) == 2         # one recorded step per episode, not the exiting one


def test_system_exit_while_checking_a_verdict_is_policy_error():
    class Exploding(dict):
        def __len__(self):
            raise SystemExit(0)

    class CheckedValue(Plain):
        def verdict(self):
            return Exploding(outcome="done", reason="x")

    class Prop(Plain):
        @property
        def verdict(self):
            raise SystemExit(0)

    for cls in (CheckedValue, Prop):
        report = run_contract_test(cls, FX)
        assert not report.passed, cls
        for e in report.episodes:
            assert (e.verdict, e.policy_verdict_status) == (Verdict.POLICY_ERROR, "error"), cls
            assert e.steps_completed == 0, cls


def test_system_exit_from_episode_report_fails_a_clean_episode(api_fx, exc):
    report = run_contract_test(_policy_raising_at("episode_report", exc), api_fx)
    assert not report.passed
    for e in report.episodes:
        assert e.policy_report_status == "error"
        assert e.verdict is Verdict.POLICY_ERROR
        assert e.steps_completed == N_STEPS
        assert _last_line(e.error) == _expected_line(exc)


def test_system_exit_while_measuring_an_episode_report_is_policy_error():
    class Exploding(dict):
        def items(self):
            raise SystemExit(0)

    class P(Plain):
        def episode_report(self):
            return Exploding(a=1)

    report = run_contract_test(P, FX)
    for e in report.episodes:
        assert (e.policy_report_status, e.verdict) == ("error", Verdict.POLICY_ERROR)


def test_system_exit_from_episode_report_keeps_an_earlier_verdict():
    class P(Plain):
        def predict(self, observation):
            return np.zeros(3, dtype=np.float32)      # wrong shape

        def episode_report(self):
            raise SystemExit(0)

    report = run_contract_test(P, FX)
    for e in report.episodes:
        assert e.verdict is Verdict.WRONG_SHAPE
        assert e.policy_report_status == "error"
        assert "SystemExit" not in (e.error or "")


def test_system_exit_from_episode_report_after_reset_exit_keeps_that_error():
    class P(_policy_raising_at("reset", SystemExit(3))):
        def episode_report(self):
            raise SystemExit(0)

    e = run_contract_test(P, FX).episodes[0]
    assert (e.verdict, e.policy_report_status, _last_line(e.error)) == (
        Verdict.POLICY_ERROR, "error", "SystemExit: 3")


def test_system_exit_from_close_is_close_policy_error(api_fx, exc):
    report = run_contract_test(_policy_raising_at("close", exc), api_fx)
    assert report.close_verdict is Verdict.POLICY_ERROR
    assert _last_line(report.close_error) == _expected_line(exc)
    assert [e.verdict for e in report.episodes] == [None, None]
    assert not report.passed


def test_system_exit_from_close_after_a_failed_load_is_recorded():
    # check_policy refuses a policy without predict; close() still runs and its exit is recorded
    class NoPredict:
        def reset(self, seed=None):
            pass

        def close(self):
            raise SystemExit(0)

    report = run_contract_test(NoPredict, FX)
    assert report.load_verdict is not None
    assert report.close_verdict is Verdict.POLICY_ERROR


def test_system_exit_from_close_does_not_mask_a_fixture_fault():
    bad = make_synthetic_fixture(n_episodes=1, n_steps=1, seed=0)
    bad.episodes[0].steps[0].state = bad.episodes[0].steps[0].state[:3]   # a malformed observation

    class P(Plain):
        def close(self):
            raise SystemExit(0)

    with pytest.raises(ContractViolation):
        run_contract_test(P, bad)


def test_close_exception_is_still_ignored():
    report = run_contract_test(_policy_raising_at("close", RuntimeError("x")), FX)
    assert report.passed
    assert (report.close_verdict, report.close_error) == (None, None)


def test_report_fields_default_to_none_and_keep_positional_construction():
    from roboeval_policy_sdk.contract.report import ContractReport
    r = ContractReport(0.0, None, None, [], [], 1.5)
    assert (r.peak_rss_mb, r.close_verdict, r.close_error) == (1.5, None, None)


# --- guards: nothing else changes --------------------------------------------------------------

@pytest.mark.parametrize("site", SITES)
def test_keyboard_interrupt_from_policy_code_still_propagates(site):
    e = KeyboardInterrupt()
    target = _factory_raising(e) if site == "factory" else _policy_raising_at(site, e)
    with pytest.raises(KeyboardInterrupt):
        run_contract_test(target, FX)


class _Custom(BaseException):
    pass


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("base", [GeneratorExit(), _Custom()], ids=["generator_exit", "custom"])
def test_other_base_exceptions_still_propagate(site, base):
    target = _factory_raising(base) if site == "factory" else _policy_raising_at(site, base)
    with pytest.raises(type(base)):
        run_contract_test(target, FX)


def test_keyboard_interrupt_while_checking_a_verdict_still_propagates():
    class Exploding(dict):
        def __len__(self):
            raise KeyboardInterrupt

    class P(Plain):
        def verdict(self):
            return Exploding(outcome="done", reason="x")

    with pytest.raises(KeyboardInterrupt):
        run_contract_test(P, FX)


# --- the returned action is participant code while it is validated; the close look-up too -----

class _ArrayExits:
    def __array__(self, *args, **kwargs):
        raise SystemExit(3)


class _LenExits:
    def __len__(self):
        raise SystemExit(3)

    def __getitem__(self, index):
        return 0.0


class _GetitemExits:
    def __len__(self):
        return 16

    def __getitem__(self, index):
        raise SystemExit(3)


ACTION_EXITS = [_ArrayExits, _LenExits, _GetitemExits]


def _verdict_shape(report):
    return [(e.verdict, e.steps_completed, e.policy_verdict_status, e.policy_report_status)
            for e in report.episodes]


@pytest.mark.parametrize("action_cls", ACTION_EXITS)
def test_system_exit_while_the_action_is_validated_has_plain_and_chunked_parity(api_fx, action_cls):
    class PlainP(Plain):
        def predict(self, observation):
            return action_cls()

    class Chunk(ChunkedPolicy):
        def predict_chunk(self, observation):
            return action_cls()

    plain = run_contract_test(PlainP, api_fx)
    chunked = run_contract_test(Chunk, api_fx)
    assert _verdict_shape(plain) == _verdict_shape(chunked)
    assert len(plain.episodes) == len(chunked.episodes) == 2
    if action_cls is _LenExits:
        # numpy swallows an exit raised by __len__ while it looks for a sequence: no exit
        # reaches the runner, the object is a 0-d array, and both paths say wrong_shape.
        assert plain.episodes[0].verdict is Verdict.WRONG_SHAPE
        return
    assert plain.episodes[0].verdict is Verdict.POLICY_ERROR
    assert plain.episodes[0].steps_completed == 0
    assert _last_line(plain.episodes[0].error) == _last_line(chunked.episodes[0].error) \
        == "SystemExit: 3"
    assert not plain.passed and not chunked.passed


def test_an_exception_while_the_action_is_validated_is_not_changed_by_the_guard():
    class Boom:
        def __array__(self, *args, **kwargs):
            raise RuntimeError("from the action")

    class P(Plain):
        def predict(self, observation):
            return Boom()

    with pytest.raises(RuntimeError, match="from the action"):
        run_contract_test(P, FX)


@pytest.mark.parametrize("base", [KeyboardInterrupt, _Custom], ids=["keyboard", "custom"])
def test_other_base_exceptions_while_the_action_is_validated_still_propagate(base):
    class Boom:
        def __array__(self, *args, **kwargs):
            raise base()

    class P(Plain):
        def predict(self, observation):
            return Boom()

    with pytest.raises(base):
        run_contract_test(P, FX)


def _close_lookup_exits(kind, e):
    if kind == "property":
        return type("P", (Plain,), {"close": property(lambda self: (_ for _ in ()).throw(e))})

    def __getattr__(self, name):
        if name == "close":
            raise e
        raise AttributeError(name)
    return type("P", (Plain,), {"__getattr__": __getattr__})


@pytest.mark.parametrize("kind", ["property", "getattr"])
def test_system_exit_while_looking_up_close_is_close_policy_error(api_fx, kind, exc):
    report = run_contract_test(_close_lookup_exits(kind, exc), api_fx)
    assert report.close_verdict is Verdict.POLICY_ERROR
    assert _last_line(report.close_error) == _expected_line(exc)
    assert [e.verdict for e in report.episodes] == [None, None]
    assert not report.passed


@pytest.mark.parametrize("kind", ["property", "getattr"])
@pytest.mark.parametrize("base", [KeyboardInterrupt(), GeneratorExit(), _Custom()],
                         ids=["keyboard", "generator_exit", "custom"])
def test_other_base_exceptions_while_looking_up_close_still_propagate(kind, base):
    with pytest.raises(type(base)):
        run_contract_test(_close_lookup_exits(kind, base), FX)


def test_system_exit_while_looking_up_close_does_not_mask_a_fixture_fault():
    bad = make_synthetic_fixture(n_episodes=1, n_steps=1, seed=0)
    bad.episodes[0].steps[0].state = bad.episodes[0].steps[0].state[:3]
    with pytest.raises(ContractViolation):
        run_contract_test(_close_lookup_exits("property", SystemExit(0)), bad)


def test_system_exit_from_episode_report_after_a_reset_contract_violation_keeps_that_verdict():
    class P(Plain):
        def reset(self, seed=None):
            raise ContractViolation(Verdict.WRONG_SHAPE, "reset said so")

        def episode_report(self):
            raise SystemExit(0)

    report = run_contract_test(P, FX)
    for e in report.episodes:
        assert (e.verdict, e.policy_report_status, e.error) == (
            Verdict.WRONG_SHAPE, "error", "reset said so")
