from roboeval_policy_sdk.injection import smart_call


def test_binds_by_name_and_ignores_extras():
    def f(resources_dir, device):
        return resources_dir, device
    assert smart_call(f, {"device": "cpu", "resources_dir": "/r", "seed": 7}) == ("/r", "cpu")


def test_missing_without_default_gets_none():
    def f(seed):
        return seed
    assert smart_call(f, {}) is None


def test_missing_with_default_keeps_default():
    def f(seed=42):
        return seed
    assert smart_call(f, {}) == 42


def test_aliases_resolve():
    def f(obs):
        return obs
    assert smart_call(f, {"observation": 1}, aliases={"obs": ("observation",)}) == 1


def test_bound_methods_work():
    class P:
        def reset(self, seed=None):
            return seed
    assert smart_call(P().reset, {"seed": 3}) == 3
