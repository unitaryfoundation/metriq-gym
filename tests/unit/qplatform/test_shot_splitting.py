"""Unit tests for splitting shots across per-task capped devices."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from qbraid.runtime import BraketDevice, GateModelResultData, TargetProfile

from metriq_gym.qplatform.device import max_shots_per_task
from metriq_gym.qplatform.shot_splitting import (
    ShotSplitBraketDevice,
    merge_split_results,
    prepare_dispatch_device,
    split_shots,
)


@dataclass
class FakeTask:
    id: str


class FakePrepared:
    def __init__(self, run_input):
        self.run_input = run_input


_UNSET = object()


class FakeBraketDevice(BraketDevice):
    """Minimal BraketDevice stand-in that records submissions without AWS access."""

    def __init__(self, *, shots_range=_UNSET, properties=_UNSET):
        self._profile = TargetProfile(
            device_id="arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1",
            simulator=False,
            num_qubits=12,
            provider_name="AQT",
        )
        if properties is _UNSET:
            if shots_range is _UNSET:
                shots_range = (1, 2000)
            properties = (
                None
                if shots_range is None
                else SimpleNamespace(service=SimpleNamespace(shotsRange=shots_range))
            )
        self._device = SimpleNamespace(properties=properties)
        self.run_calls = []
        self.apply_calls = []
        self.submit_calls = []
        self._next_task = 0
        self.fail_on_submit: int | None = None
        self.submit_result_override = None

    def _new_task(self):
        task = FakeTask(f"task-{self._next_task}")
        self._next_task += 1
        return task

    def run(self, run_input, *args, **kwargs):
        self.run_calls.append((run_input, args, dict(kwargs)))
        if isinstance(run_input, list):
            return [self._new_task() for _ in run_input]
        return self._new_task()

    def apply_runtime_profile(self, run_input):
        self.apply_calls.append(run_input)
        if isinstance(run_input, list):
            return [FakePrepared(circuit) for circuit in run_input]
        return FakePrepared(run_input)

    def submit(self, run_input, *args, **kwargs):
        call_index = len(self.submit_calls)
        self.submit_calls.append((run_input, args, dict(kwargs)))
        if self.fail_on_submit is not None and call_index == self.fail_on_submit:
            raise RuntimeError("task submission rejected")
        if self.submit_result_override is not None:
            return self.submit_result_override
        if isinstance(run_input, list):
            return [self._new_task() for _ in run_input]
        return self._new_task()


def _braket_with_properties(properties):
    device = object.__new__(BraketDevice)
    device._device = SimpleNamespace(properties=properties)
    return device


def _result(counts, measurements=None):
    return GateModelResultData(
        measurement_counts=counts,
        measurements=measurements,
    )


# --- shot splitting -----------------------------------------------------------


@pytest.mark.parametrize(
    ("shots", "max_shots", "expected"),
    [
        (8192, 2000, [1639, 1639, 1638, 1638, 1638]),
        (8000, 2000, [2000, 2000, 2000, 2000]),
        (2001, 2000, [1001, 1000]),
        (2000, 2000, [2000]),
        (1000, 2000, [1000]),
        (5000, 5000, [5000]),
        (5001, 5000, [2501, 2500]),
    ],
)
def test_split_shots_preserves_total_and_respects_cap(shots, max_shots, expected):
    chunks = split_shots(shots, max_shots)

    assert chunks == expected
    assert sum(chunks) == shots
    assert len(chunks) == (shots + max_shots - 1) // max_shots
    assert all(0 < chunk <= max_shots for chunk in chunks)


@pytest.mark.parametrize("max_shots", [None, 0, -1, True, "2000"])
def test_split_shots_does_not_split_without_positive_integer_cap(max_shots):
    assert split_shots(8192, max_shots) == [8192]


def test_split_shots_does_not_split_nonpositive_request():
    assert split_shots(0, 2000) == [0]


# --- provider cap discovery ---------------------------------------------------


def test_max_shots_per_task_reads_braket_shots_range():
    device = FakeBraketDevice(shots_range=(1, 2000))

    assert max_shots_per_task(device) == 2000


@pytest.mark.parametrize(
    "properties",
    [
        None,
        SimpleNamespace(),
        SimpleNamespace(service=None),
        SimpleNamespace(service=SimpleNamespace(shotsRange=None)),
        SimpleNamespace(service=SimpleNamespace(shotsRange=(1,))),
        SimpleNamespace(service=SimpleNamespace(shotsRange=(1, 0))),
        SimpleNamespace(service=SimpleNamespace(shotsRange=(1, -5))),
        SimpleNamespace(service=SimpleNamespace(shotsRange=(1, True))),
    ],
)
def test_max_shots_per_task_returns_none_when_cap_unavailable(properties):
    assert max_shots_per_task(_braket_with_properties(properties)) is None


def test_max_shots_per_task_returns_none_for_other_devices():
    assert max_shots_per_task(SimpleNamespace()) is None


# --- dispatch wrapping --------------------------------------------------------


def test_prepare_dispatch_device_skips_devices_without_known_cap():
    device = FakeBraketDevice(properties=None)

    assert prepare_dispatch_device(device) is device


def test_prepare_dispatch_device_wraps_capped_braket_device():
    device = FakeBraketDevice(shots_range=(1, 2000))

    wrapped = prepare_dispatch_device(device)

    assert isinstance(wrapped, ShotSplitBraketDevice)
    assert wrapped is not device


def test_wrapper_delegates_device_identity_and_capabilities():
    device = FakeBraketDevice(shots_range=(1, 2000))

    wrapped = prepare_dispatch_device(device)

    assert isinstance(wrapped, BraketDevice)
    assert wrapped.id == device.id
    assert wrapped.num_qubits == 12
    assert wrapped.simulator is False
    assert wrapped.profile is device.profile
    assert wrapped._device is device._device


def test_provider_job_groups_include_runs_before_the_first_split():
    device = FakeBraketDevice(shots_range=(1, 2000))
    wrapped = prepare_dispatch_device(device)

    first = wrapped.run(object(), shots=1000)
    split_tasks = wrapped.run([object()], shots=2001)

    assert [task.id for task in split_tasks] == ["task-1", "task-2"]
    assert wrapped.provider_job_groups == [
        [first.id],
        ["task-1", "task-2"],
    ]


def test_split_single_circuit_submits_capped_tasks_and_records_groups():
    device = FakeBraketDevice(shots_range=(1, 2000))
    wrapped = prepare_dispatch_device(device)
    circuit = object()

    tasks = wrapped.run(circuit, shots=8192)

    assert [task.id for task in tasks] == [f"task-{i}" for i in range(5)]
    assert device.run_calls == []
    assert device.apply_calls == [circuit]
    assert [call[2]["shots"] for call in device.submit_calls] == [
        1639,
        1639,
        1638,
        1638,
        1638,
    ]
    prepared_inputs = [call[0] for call in device.submit_calls]
    assert all(prepared is prepared_inputs[0] for prepared in prepared_inputs)
    assert prepared_inputs[0] is not circuit
    assert wrapped.provider_job_groups == [[f"task-{i}" for i in range(5)]]


def test_split_circuit_list_merges_task_order_by_circuit():
    device = FakeBraketDevice(shots_range=(1, 2000))
    wrapped = prepare_dispatch_device(device)
    circuits = [object(), object()]

    tasks = wrapped.run(circuits, shots=4500)

    # Chunk 0 returns task-0/task-1, chunk 1 returns task-2/task-3, chunk 2 returns
    # task-4/task-5. Results are ordered circuit-major, matching provider_job_groups.
    assert [task.id for task in tasks] == [
        "task-0",
        "task-2",
        "task-4",
        "task-1",
        "task-3",
        "task-5",
    ]
    assert device.run_calls == []
    assert len(device.apply_calls) == 1
    assert device.apply_calls[0] == circuits
    assert [call[2]["shots"] for call in device.submit_calls] == [1500, 1500, 1500]
    prepared_inputs = [call[0] for call in device.submit_calls]
    assert all(prepared is prepared_inputs[0] for prepared in prepared_inputs)
    assert wrapped.provider_job_groups == [
        ["task-0", "task-2", "task-4"],
        ["task-1", "task-3", "task-5"],
    ]


def test_run_within_cap_delegates_unchanged_and_records_no_groups():
    device = FakeBraketDevice(shots_range=(1, 2000))
    wrapped = prepare_dispatch_device(device)
    circuit = object()

    task = wrapped.run(circuit, shots=2000, extra="value")

    assert isinstance(task, FakeTask)
    assert device.run_calls == [(circuit, (), {"shots": 2000, "extra": "value"})]
    assert device.apply_calls == []
    assert device.submit_calls == []
    assert wrapped.provider_job_groups is None


def test_run_without_known_cap_delegates_unchanged():
    device = FakeBraketDevice(properties=None)
    wrapped = ShotSplitBraketDevice(device)
    circuit = object()

    task = wrapped.run(circuit, shots=8192)

    assert isinstance(task, FakeTask)
    assert device.run_calls == [(circuit, (), {"shots": 8192})]
    assert device.apply_calls == []
    assert device.submit_calls == []
    assert wrapped.provider_job_groups is None


def test_split_submission_failure_propagates():
    device = FakeBraketDevice(shots_range=(1, 2000))
    device.fail_on_submit = 2
    wrapped = prepare_dispatch_device(device)

    with pytest.raises(RuntimeError, match="task submission rejected"):
        wrapped.run(object(), shots=8192)

    assert len(device.submit_calls) == 3
    assert wrapped.provider_job_groups is None


def test_split_submission_requires_one_task_per_input_circuit():
    device = FakeBraketDevice(shots_range=(1, 2000))
    device.submit_result_override = [FakeTask("only-one")]
    wrapped = prepare_dispatch_device(device)

    with pytest.raises(ValueError, match="expected 2 tasks"):
        wrapped.run([object(), object()], shots=4500)


# --- poll-time merging --------------------------------------------------------


def test_merge_split_results_sums_counts_and_measurements_for_one_circuit():
    first = _result({"0": 3, "1": 7}, np.array([[0, 1], [1, 0], [0, 0]]))
    second = _result({"0": 1, "1": 2}, np.array([[1, 1], [0, 1]]))

    merged = merge_split_results([first, second], [["task-0", "task-1"]])

    assert len(merged) == 1
    assert merged[0].measurement_counts == {"0": 4, "1": 9}
    assert merged[0].measurements is not None
    assert merged[0].measurements.shape == (5, 2)


def test_merge_split_results_keeps_one_result_per_logical_circuit():
    raw = [
        _result({"0": 2}),
        _result({"0": 3, "1": 1}),
        _result({"1": 5}),
    ]

    merged = merge_split_results(
        raw,
        [["task-0", "task-1"], ["task-2"]],
        provider_job_ids=["task-0", "task-1", "task-2"],
    )

    assert len(merged) == 2
    assert merged[0].measurement_counts == {"0": 5, "1": 1}
    assert merged[1] is raw[2]


@pytest.mark.parametrize("groups", [None, []])
def test_merge_split_results_without_groups_returns_input_unchanged(groups):
    raw = [_result({"0": 1})]

    assert merge_split_results(raw, groups) is raw


def test_merge_split_results_rejects_group_ids_mismatch():
    raw = [_result({"0": 1})]

    with pytest.raises(ValueError, match="do not match"):
        merge_split_results(
            raw,
            [["task-0"]],
            provider_job_ids=["task-9"],
        )


def test_merge_split_results_rejects_result_count_mismatch():
    raw = [_result({"0": 1})]

    with pytest.raises(ValueError, match="describe 2 provider task"):
        merge_split_results(raw, [["task-0", "task-1"]])


def test_merge_split_results_rejects_empty_group():
    raw = [_result({"0": 1})]

    with pytest.raises(ValueError, match="must not contain empty groups"):
        merge_split_results(raw, [["task-0"], []])


@pytest.mark.parametrize("bad_counts", [None, {}, [{"0": 1}]])
def test_merge_split_results_rejects_missing_or_malformed_counts(bad_counts):
    raw = [_result({"0": 2}), _result(bad_counts)]

    with pytest.raises(ValueError, match="measurement counts"):
        merge_split_results(raw, [["task-0", "task-1"]])
