import optuna

from hex_rl.hpo import launch


def test_detect_gpus_uses_cuda_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert launch.detect_gpus() == ["0", "1"]


def test_workers_get_one_gpu_each(tmp_path):
    procs = launch.start_workers(
        ["--help"], tmp_path, gpus=["0", "1"], workers_per_gpu=1
    )
    codes = launch.wait_workers(procs, status_every=0.1)
    assert codes == [0, 0]
    assert sorted(p.name for p in tmp_path.glob("worker*.log")) == [
        "worker0.log",
        "worker1.log",
    ]
    assert "--cost-model" in (tmp_path / "worker0.log").read_text()


def test_summary_and_status(tmp_path, capsys):
    study = optuna.create_study(direction="maximize")
    for v in (0.2, 0.7):
        t = study.ask()
        t.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        study.tell(t, v)
    (tmp_path / "trial_0001").mkdir()
    (tmp_path / "trial_0001" / "model_rung3_14400s.eqx").write_bytes(b"")
    assert "best 0.700 (trial 1)" in launch.status_line(study)
    launch.print_summary(study, tmp_path)
    out = capsys.readouterr().out
    assert "#1    0.700  model_rung3_14400s.eqx" in out
    assert (tmp_path / "summary.json").exists()
