"""Where HPO runs keep their data.

Everything for one study lives under one folder (default ``runs/<study>/``)::

    runs/round1/
      optuna.journal          # the Optuna study, shared by all workers
      trial_0000/
        config.json           # the full training Config; load_checkpoint reads it
        trial.json            # sampled params, state, score, W&B run id
        metrics.jsonl         # one line per training iteration (+ rung scores)
        model_rung1_00900s.eqx
        model_rung3_14400s.eqx  # only the best ``keep`` checkpoints stay
      trial_0001/ ...

* **Optuna study**: a journal file by default. Several worker processes (one per
  GPU) can append to it at once, which SQLite handles badly. ``sqlite:///...``
  and other RDB URLs still work. Inspect with ``optuna-dashboard runs/round1/optuna.journal``.
* **Curves**: Weights & Biases, one W&B run per trial, grouped by study (see
  :class:`WandbLogger`). ``metrics.jsonl`` keeps the same numbers on disk, so a
  run without W&B (or offline) loses nothing.
* **Checkpoints**: written at every rung; only the ``keep`` best by rung score
  stay on disk (ties go to the later one). ``load_checkpoint(path)`` works from
  the folder alone because ``config.json`` sits next to them.
"""

import dataclasses
import json
import time
from pathlib import Path


def make_storage(url: str):
    """An Optuna storage from a URL or a path.

    ``*.journal`` / ``*.log`` paths (or ``journal:<path>``) give a
    :class:`optuna.storages.JournalStorage` on a file; anything else
    (``sqlite:///hpo.db``, ``postgresql://...``) is passed to Optuna as is.
    """
    import optuna
    from optuna.storages.journal import JournalFileBackend

    path = url.removeprefix("journal:")
    if url.startswith("journal:") or path.endswith((".journal", ".log")):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return optuna.storages.JournalStorage(JournalFileBackend(path))
    return url


class TrialStore:
    """The folder of one trial: config, metrics, the best few checkpoints."""

    def __init__(self, root: str | Path, trial_number: int, keep: int = 2):
        self.dir = Path(root) / f"trial_{trial_number:04d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.checkpoints: list[tuple[float, int, Path]] = []  # (score, order, path)
        self._info: dict = {"trial": trial_number, "started": time.time()}

    def save_config(self, cfg) -> None:
        """``config.json`` (a Config dataclass), as ``train`` writes it."""
        d = dataclasses.asdict(cfg)
        (self.dir / "config.json").write_text(json.dumps(d, indent=2))

    def log(self, record: dict) -> None:
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record, default=float) + "\n")

    def update_info(self, **kv) -> None:
        self._info.update(kv)
        (self.dir / "trial.json").write_text(
            json.dumps(self._info, indent=2, default=str)
        )

    def save_checkpoint(self, model, name: str, score: float) -> Path | None:
        """Save ``model`` as ``name``; drop the worst if more than ``keep`` exist.

        Returns the path, or None if this checkpoint was worse than the kept ones
        (it is then deleted at once).
        """
        from hex_rl.train import save_checkpoint

        path = save_checkpoint(self.dir / name, model)
        self.checkpoints.append((score, len(self.checkpoints), path))
        self.checkpoints.sort(key=lambda c: (c[0], c[1]), reverse=True)
        while len(self.checkpoints) > self.keep:
            _, _, worst = self.checkpoints.pop()
            worst.unlink(missing_ok=True)
        kept = [p for _, _, p in self.checkpoints]
        self.update_info(checkpoints=[p.name for p in kept])
        return path if path in kept else None

    @property
    def best_checkpoint(self) -> Path | None:
        return self.checkpoints[0][2] if self.checkpoints else None


class WandbLogger:
    """One W&B run per trial, grouped by study. A no-op when ``project`` is empty.

    Set ``WANDB_MODE=offline`` to log without network and ``wandb sync`` later.
    """

    def __init__(
        self,
        project: str = "",
        entity: str | None = None,
        group: str | None = None,
        tags: tuple[str, ...] = (),
    ):
        self.project = project
        self.entity = entity or None
        self.group = group
        self.tags = list(tags)
        self.run = None

    def start(self, name: str, config: dict, out_dir: Path) -> str | None:
        if not self.project:
            return None
        import wandb

        self.run = wandb.init(
            project=self.project,
            entity=self.entity,
            group=self.group,
            name=name,
            job_type="hpo-trial",
            tags=self.tags,
            config=config,
            dir=str(out_dir),
            reinit="finish_previous",
        )
        return self.run.id

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def summary(self, **kv) -> None:
        if self.run is not None:
            self.run.summary.update(kv)

    def finish(self, state: str) -> None:
        if self.run is None:
            return
        self.run.summary["state"] = state
        # W&B marks a run "failed" on a non-zero exit code; pruned is not a failure.
        self.run.finish(exit_code=1 if state == "FAIL" else 0)
        self.run = None
