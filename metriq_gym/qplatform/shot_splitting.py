"""Split shot requests that exceed a device's per-task limit across tasks."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from qbraid import QuantumDevice
from qbraid.runtime import BraketDevice, GateModelResultData

from metriq_gym.qplatform.device import max_shots_per_task


def split_shots(shots: int, max_shots: int | None) -> list[int]:
    """Split ``shots`` into the fewest tasks that each stay within ``max_shots``.

    Shots are distributed as evenly as possible so no task receives a tiny remainder
    (which could fall below a device's minimum shot count). The total is preserved
    exactly. Returns ``[shots]`` when the request already fits or no cap is known.
    """
    if (
        max_shots is None
        or isinstance(max_shots, bool)
        or not isinstance(max_shots, int)
        or max_shots <= 0
    ):
        return [shots]
    if not isinstance(shots, int) or isinstance(shots, bool) or shots <= max_shots:
        return [shots]

    num_tasks = (shots + max_shots - 1) // max_shots
    base_shots, extra_shots = divmod(shots, num_tasks)
    return [base_shots + 1] * extra_shots + [base_shots] * (num_tasks - extra_shots)


def _normalize_submitted_jobs(submitted: Any, expected: int) -> list[Any]:
    jobs = submitted if isinstance(submitted, list) else [submitted]
    if len(jobs) != expected:
        raise ValueError(
            f"Shot-split submission returned {len(jobs)} job(s); expected {expected} tasks."
        )
    return jobs


class ShotSplitBraketDevice(BraketDevice):
    """Braket device proxy that transparently splits shots above the per-task cap.

    The wrapped device's runtime preprocessing runs once per ``run`` call, and every
    split task submits that identical prepared program so all shots come from the same
    compiled circuit. ``provider_job_groups`` records the provider task IDs belonging
    to each logical circuit so poll-time merging can reconstruct per-circuit counts.
    """

    def __init__(self, inner: BraketDevice) -> None:
        # Do not call super().__init__: BraketDevice.__init__ constructs an AWS device.
        self._inner = inner
        self._shot_job_groups: list[list[Any]] = []
        self._split_occurred = False

    def __getattr__(self, name: str) -> Any:
        try:
            inner = object.__getattribute__(self, "_inner")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(inner, name)

    @property
    def provider_job_groups(self) -> list[list[Any]] | None:
        """Task IDs grouped per logical circuit, or None when no split occurred."""
        return self._shot_job_groups if self._split_occurred else None

    def _record_groups(self, run_input: Any, result: Any) -> None:
        circuit_count = 1 if not isinstance(run_input, list) else len(run_input)
        jobs = result if isinstance(result, list) else [result]
        if len(jobs) != circuit_count:
            raise ValueError(
                "Cannot record shot-split task groups: device returned "
                f"{len(jobs)} job(s) for {circuit_count} circuit(s)."
            )
        for job in jobs:
            self._shot_job_groups.append([job.id])

    def run(self, run_input: Any, *args: Any, **kwargs: Any) -> Any:
        shots = kwargs.get("shots")
        max_shots = max_shots_per_task(self._inner)
        task_shots: list[int] | None = None
        if (
            isinstance(shots, int)
            and not isinstance(shots, bool)
            and shots > 0
            and max_shots is not None
        ):
            task_shots = split_shots(shots, max_shots)

        if task_shots is None or len(task_shots) == 1:
            quantum_job = self._inner.run(run_input, *args, **kwargs)
            self._record_groups(run_input, quantum_job)
            return quantum_job

        prepared_input = self._inner.apply_runtime_profile(run_input)
        is_single = not isinstance(run_input, list)
        circuit_count = 1 if is_single else len(run_input)
        tasks_by_circuit: list[list[Any]] = [[] for _ in range(circuit_count)]
        for chunk_shots in task_shots:
            chunk_jobs = self._inner.submit(
                prepared_input, *args, **{**kwargs, "shots": chunk_shots}
            )
            for index, job in enumerate(_normalize_submitted_jobs(chunk_jobs, circuit_count)):
                tasks_by_circuit[index].append(job)

        self._split_occurred = True
        for group in tasks_by_circuit:
            self._shot_job_groups.append([job.id for job in group])
        return [job for group in tasks_by_circuit for job in group]


def prepare_dispatch_device(device: QuantumDevice) -> QuantumDevice:
    """Wrap a Braket device that exposes a per-task shot cap for dispatch."""
    if isinstance(device, ShotSplitBraketDevice):
        return device
    if not isinstance(device, BraketDevice):
        return device
    if max_shots_per_task(device) is None:
        return device
    return ShotSplitBraketDevice(device)


def _merge_result_group(chunk_results: list[GateModelResultData]) -> GateModelResultData:
    merged_counts: dict[str, int] = {}
    for result in chunk_results:
        counts = result.measurement_counts
        if not isinstance(counts, Mapping) or not counts:
            raise ValueError(
                "Cannot merge shot-split results: every provider task must return "
                "measurement counts."
            )
        for outcome, count in counts.items():
            merged_counts[outcome] = merged_counts.get(outcome, 0) + count

    measurements = [getattr(result, "measurements", None) for result in chunk_results]
    merged_measurements = None
    if all(measurement is not None for measurement in measurements):
        try:
            merged_measurements = np.concatenate(
                [np.asarray(measurement) for measurement in measurements], axis=0
            )
        except (TypeError, ValueError):
            merged_measurements = None
    return GateModelResultData(
        measurement_counts=merged_counts,
        measurements=merged_measurements,
    )


def merge_split_results(
    result_data: list[GateModelResultData],
    provider_job_groups: list[list[str]] | None,
    provider_job_ids: list[str] | None = None,
) -> list[GateModelResultData]:
    """Merge per-task results for each logical circuit back into one result.

    Returns ``result_data`` unchanged when ``provider_job_groups`` is absent/empty.
    """
    if not provider_job_groups:
        return result_data
    if any(not group for group in provider_job_groups):
        raise ValueError("Shot-split task groups must not contain empty groups.")
    if provider_job_ids is not None:
        grouped_ids = [job_id for group in provider_job_groups for job_id in group]
        if grouped_ids != list(provider_job_ids):
            raise ValueError("Shot-split task groups do not match the job's provider job IDs.")

    expected_results = sum(len(group) for group in provider_job_groups)
    if expected_results != len(result_data):
        raise ValueError(
            "Shot-split task groups describe "
            f"{expected_results} provider task(s), but {len(result_data)} result(s) were loaded."
        )

    merged: list[GateModelResultData] = []
    offset = 0
    for group in provider_job_groups:
        group_results = result_data[offset : offset + len(group)]
        offset += len(group)
        if len(group_results) == 1:
            merged.append(group_results[0])
        else:
            merged.append(_merge_result_group(group_results))
    return merged
