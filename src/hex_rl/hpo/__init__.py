"""Hyperparameter search for a Hex agent trained under a 4-hour CPU budget.

Plan: https://claude.ai/artifact/4Ew11AXcAmert8F2PS8eio

* ``cost``   -- CPU cost model and the simulated CPU clock (calibrate on the
               target CPU, a MacBook Air M4, then use it on the GPUs)
* ``space``  -- the Optuna search space
* ``evaluate`` -- matches against fixed opponents, used as the score
* ``run``    -- the Optuna study (``python -m hex_rl.hpo.run --help``)
"""
