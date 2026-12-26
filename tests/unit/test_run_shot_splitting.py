"""End-to-end unit tests for shot splitting across dispatch and poll paths."""

from datetime import datetime, timezone
import json
import math
from types import SimpleNamespace

import pytest
from qbraid.runtime import BraketDevice, GateModelResultData, JobStatus, TargetProfile

from metriq_gym.constants import JobType
from metriq_gym.job_manager import JobManager, MetriqGymJob
from metriq_gym.run import dispatch_job, fetch_result
from metriq_gym.schema_validator import validate_and_create_model


class FakePrepared:
    def __init__(self, run_input):
        self.run_input = run_input


class FakeBraketDevice(BraketDevice):
    """Capped Braket device stand-in with no AWS client or credentials."""

    def __init__(self, *, shots_range=(1, 2000)):
        self._profile = TargetProfile(
            device_id="arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1",
            simulator=False,
            num_qubits=12,
            provider_name="AQT",
        )
        self._device = SimpleNamespace(
            properties=SimpleNamespace(service=SimpleNamespace(shotsRange=shots_range))
        )
        self.submit_shots = []
        self.prepared_run_inputs = []
        self._next_task = 0

    def run(self, run_input, *args, **kwargs):
        raise AssertionError("wrapper should pre-process before submit")

    def apply_runtime_profile(self, run_input):
        self.prepared_run_inputs.append(run_input)
        return FakePrepared(run_input)

    def submit(self, run_input, *args, **kwargs):
        self.submit_shots.append(kwargs.get("shots"))
        task = SimpleNamespace(id=f"arn:task-{self._next_task}")
        self._next_task += 1
        return task


class FakeTask:
    def __init__(self, job_id, *, status=JobStatus.COMPLETED, counts=None):
        self.id = job_id
        self._status = status
        self._counts = counts

    def status(self):
        return self._status

    def result(self):
        return SimpleNamespace(data=GateModelResultData(measurement_counts=self._counts))


def _wit_job(*, provider_job_ids, provider_job_groups, shots=8192, num_qubits=7):
    params = validate_and_create_model(
        {"benchmark_name": "WIT", "num_qubits": num_qubits, "shots": shots}
    )
    data = {
        "provider_job_ids": list(provider_job_ids),
        "provider_job_groups": [list(group) for group in provider_job_groups],
    }
    return MetriqGymJob(
        id="mgym-shot-split",
        job_type=JobType.WIT,
        params=params.model_dump(exclude_none=True),
        data=data,
        provider_name="aws",
        device_name="arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1",
        dispatch_time=datetime.now(timezone.utc),
    )


def test_dispatch_job_persists_shot_split_task_groups(monkeypatch, tmp_path, capsys):
    device = FakeBraketDevice(shots_range=(1, 2000))
    config = tmp_path / "wit.json"
    config.write_text(json.dumps({"benchmark_name": "WIT", "num_qubits": 7, "shots": 8192}))
    monkeypatch.setattr("metriq_gym.run.setup_device", lambda *_: device)
    job_manager = JobManager(tmp_path / "jobs.jsonl")
    args = SimpleNamespace(provider="aws", device=device.id, config=str(config))

    dispatch_job(args, job_manager)

    jobs = job_manager.get_jobs()
    assert len(jobs) == 1
    job = jobs[0]
    assert device.submit_shots == [1639, 1639, 1638, 1638, 1638]
    assert len(device.prepared_run_inputs) == 1
    expected_ids = [f"arn:task-{i}" for i in range(5)]
    assert job.data["provider_job_ids"] == expected_ids
    assert job.data["provider_job_groups"] == [expected_ids]
    reloaded = JobManager(tmp_path / "jobs.jsonl").get_job(job.id)
    assert reloaded.data["provider_job_ids"] == expected_ids
    assert reloaded.data["provider_job_groups"] == [expected_ids]
    assert "dispatched with metriq-gym Job ID" in capsys.readouterr().out


def test_fetch_result_merges_wit_shot_split_counts_before_scoring(monkeypatch, tmp_path):
    chunk_ids = [f"arn:task-{i}" for i in range(5)]
    job = _wit_job(
        provider_job_ids=chunk_ids,
        provider_job_groups=[chunk_ids],
    )
    # Five chunk histograms that sum to 4096 ones and 4096 zeros (8192 shots).
    ones = [820, 820, 819, 819, 818]
    sizes = [1639, 1639, 1638, 1638, 1638]
    chunks = {
        task_id: {"0": size - one_count, "1": one_count}
        for task_id, one_count, size in zip(chunk_ids, ones, sizes)
    }
    tasks = {task_id: FakeTask(task_id, counts=counts) for task_id, counts in chunks.items()}
    monkeypatch.setattr(
        "metriq_gym.run.load_job",
        lambda job_id, **_: tasks[job_id],
    )
    job_manager = JobManager(tmp_path / "jobs.jsonl")
    job_manager.add_job(job)
    args = SimpleNamespace(no_cache=False, include_raw=True)

    fetch_output = fetch_result(job, args, job_manager)

    assert fetch_output is not None
    assert fetch_output.from_cache is False
    result = fetch_output.result
    assert result.expectation_value.value == pytest.approx(0.5)
    assert result.expectation_value.uncertainty == pytest.approx(math.sqrt(0.25 / 8192))
    assert len(fetch_output.raw_results) == 1
    merged_counts = fetch_output.raw_results[0].measurement_counts
    assert merged_counts == {"0": 4096, "1": 4096}
    assert sum(merged_counts.values()) == 8192
    assert job.result_data is not None


def test_fetch_result_does_not_merge_when_any_split_task_fails(monkeypatch, tmp_path, capsys):
    chunk_ids = ["arn:task-0", "arn:task-1"]
    job = _wit_job(
        provider_job_ids=chunk_ids,
        provider_job_groups=[chunk_ids],
        shots=4096,
    )
    tasks = {
        "arn:task-0": FakeTask("arn:task-0", counts={"0": 2048}),
        "arn:task-1": FakeTask("arn:task-1", status=JobStatus.FAILED),
    }
    monkeypatch.setattr(
        "metriq_gym.run.load_job",
        lambda job_id, **_: tasks[job_id],
    )
    job_manager = JobManager(tmp_path / "jobs.jsonl")
    job_manager.add_job(job)
    args = SimpleNamespace(no_cache=False, include_raw=True)

    assert fetch_result(job, args, job_manager) is None

    assert job.failed
    assert job.error["source"] == "poll"
    assert "arn:task-1: FAILED" in job.error["message"]
    assert "Job failed. Provider reported:" in capsys.readouterr().out


def test_fetch_result_waits_for_every_split_task(monkeypatch, tmp_path, capsys):
    chunk_ids = ["arn:task-0", "arn:task-1"]
    job = _wit_job(
        provider_job_ids=chunk_ids,
        provider_job_groups=[chunk_ids],
        shots=4096,
    )
    tasks = {
        "arn:task-0": FakeTask("arn:task-0", counts={"0": 2048}),
        "arn:task-1": FakeTask("arn:task-1", status=JobStatus.QUEUED),
    }
    monkeypatch.setattr(
        "metriq_gym.run.load_job",
        lambda job_id, **_: tasks[job_id],
    )
    job_manager = JobManager(tmp_path / "jobs.jsonl")
    job_manager.add_job(job)
    args = SimpleNamespace(no_cache=False, include_raw=True)

    assert fetch_result(job, args, job_manager) is None

    assert job.error is None
    output = capsys.readouterr().out
    assert "Job is not yet completed" in output
    assert "arn:task-1: QUEUED" in output
