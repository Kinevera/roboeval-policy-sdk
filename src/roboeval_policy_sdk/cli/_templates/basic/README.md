# My RoboEval submission

Put your weights and any other data files in `resources/` and declare each one
in `submission.yaml` (`path`, `sha256`, `bytes`) — validation fails on an
undeclared file, because a file with no digest reaches the evaluator unverified.
Write your model into `predict()` in `policy.py`, then run `roboeval-sdk
validate .` to check the bundle and `roboeval-sdk test .` to replay a fixture
through your policy under the compute budgets. When both are clean, run
`roboeval-sdk package .` to build the `code.zip` and `SHA256SUMS` you submit.
