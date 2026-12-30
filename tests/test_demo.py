"""The demo with real containers:  pytest -m docker   (only the first test runs without Docker)."""
import subprocess

import pytest
import yaml

from netload.config import ROOT
from netload.leak_check import check, newest_run

RESULTS = ROOT / "results/demo/containers_s1"
CLIENTS = [f"container-{number}" for number in range(1, 6)]


def compose(*words):
    """Run one docker compose command and return its exit code and output."""
    done = subprocess.run(["docker", "compose", *words], cwd=ROOT, capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


@pytest.fixture(scope="module")
def demo():
    """Start everything, wait for one finished run, and remove the containers after the last test."""
    try:
        code, text = compose("up", "--detach", "superlink", *CLIENTS, "api", "dashboard")
        assert code == 0, text
        code, text = compose("run", "--rm", "run")
        assert code == 0 and (RESULTS / "DONE").exists(), text
        yield
    finally:
        compose("down")


def test_each_container_gets_only_its_own_household_file(households):
    services = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]
    for home in households:
        if home["demo"].startswith("container"):
            file, own_folder = services.pop(home["demo"])["volumes"]
            assert file["source"] == f"./data/processed/households/{home['meter']}.npz" and file["read_only"]
            assert own_folder == f"./out/{home['meter']}:/local"
    assert "container-1" not in services and "processed" not in str(services)       # nobody else gets one


@pytest.mark.docker
def test_only_weights_and_numbers_left_the_containers(demo):
    numbers, problems = check(ROOT / "out", newest_run(ROOT / "out"))
    assert problems == []
    assert list(numbers.values()) == [1 + 4 + 3 + 1] * 5     # who are you, 4 validations, 3 trainings, the final scores


@pytest.mark.docker
def test_a_container_has_only_its_own_file_and_the_app(demo):
    assert compose("exec", "container-1", "ls", "/data") == (0, "household.npz\n")
    code, text = compose("exec", "--user", "root", "container-1", "touch", "/data/household.npz")
    assert code != 0 and "Read-only file system" in text
    app_files = compose("exec", "container-1", "find", "/app/.flwr/apps", "-type", "f")[1]
    assert "/netload/client_app.py" in app_files and "/results/" not in app_files      # what Flower sent to the client


@pytest.mark.docker
def test_the_dashboard_shows_both_views(demo):
    script = ("from streamlit.testing.v1 import AppTest; page = AppTest.from_file('dashboard.py').run(timeout=60); "
              "print(len(page.exception), len(page.get('plotly_chart')), [box.label for box in page.selectbox])")
    answer = compose("exec", "dashboard", "python", "-c", script)[1]
    assert "0 2 ['Experiment', 'Day']" in answer.splitlines(), answer      # the losses per round, and one day


@pytest.mark.docker
def test_a_leaky_client_makes_the_check_fail(demo, tmp_path):
    settings = (ROOT / "pyproject.toml").read_text()
    (tmp_path / "pyproject.toml").write_text(settings.replace("netload.client_app:app", "leaky:app"))
    code, _ = compose("run", "--rm", "--volume", f"{tmp_path}/pyproject.toml:/demo/pyproject.toml:ro",
                      "--volume", f"{ROOT}/tests/leaky.py:/demo/leaky.py:ro", "run")
    assert code == 1                                 # the extra record also stops the run itself
    _, problems = check(ROOT / "out", newest_run(ROOT / "out"))
    assert problems == ["household 695, 002_train: arrays/output.bias contains readings",
                        "household 695, 006_train: debug/sample (96,) is not allowed",
                        "household 695, 006_train: debug/sample contains readings"]
    assert "cannot train on" not in (RESULTS / "log.txt").read_text()               # round 2: a neutral error text
