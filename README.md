# roboeval-policy-sdk

The participant SDK for RoboEval robot-policy competitions. It defines the
`openarm-v1` Policy API that every submission implements — the canonical
`Observation` (camera images, proprioceptive state, task instruction), the
action contract, and the typed verdicts the evaluator reports when a
submission violates it. Writing against this SDK is how you find out on your
own machine, in seconds, what the graders would otherwise tell you hours
later.

Install it and scaffold a submission:

```bash
pip install roboeval-policy-sdk
roboeval-sdk init my-submission
```

Licensed under Apache-2.0.
