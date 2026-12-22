"""Command-line interface for running Metriq-Gym benchmarks using Typer.

Usage overview:
  - Dispatch a single job:
      mgym job dispatch path/to/config.json -p <provider> -d <device>
  - Poll latest job and write JSON results:
      mgym job poll latest --json results.json
  - Dispatch a suite of jobs:
      mgym suite dispatch path/to/suite.json -p <provider> -d <device>
  - Estimate a complete bundled suite:
      mgym suite estimate metriq_score_1_0 -p <provider> -d <device> --all
  - Poll a suite:
      mgym suite poll <suite_id>
  - Dry-run upload (no network):
      mgym job upload latest --dry-run
"""

import argparse
import logging
from typing import Annotated, Optional

import typer

from tabulate import tabulate

from metriq_gym.constants import RecordOutcome
from metriq_gym.job_manager import JobManager, MetriqGymJob


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

LIST_JOBS_HEADERS = [
    "Metriq-gym Job Id",
    "Provider",
    "Device",
    "Type",
    "# Qubits",
    "Dispatch time (UTC)",
]
LIST_JOBS_HEADERS_FULL = ["Suite ID"] + LIST_JOBS_HEADERS

LATEST_ID = "latest"

# Main Typer app
app = typer.Typer(
    name="mgym",
    help="Metriq-Gym CLI — dispatch, poll, and upload results for quantum benchmarks",
)

# Sub-apps for job and suite commands
job_app = typer.Typer(help="Job operations")
suite_app = typer.Typer(help="Suite operations")

app.add_typer(job_app, name="job")
app.add_typer(suite_app, name="suite")


@app.command("dashboard")
def dashboard(
    port: Annotated[int, typer.Option(help="Port to serve the dashboard on")] = 8787,
) -> None:
    """Launch the local jobs dashboard web UI."""
    from metriq_gym.dashboard.server import main as dashboard_main

    dashboard_main(port=port)


def _show_help_and_exit_if_no_subcommand(ctx: typer.Context) -> None:
    """Show help and exit successfully when invoked without a subcommand."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Show top-level help when mgym is invoked without a command."""
    _show_help_and_exit_if_no_subcommand(ctx)


@job_app.callback(invoke_without_command=True)
def job_main(ctx: typer.Context) -> None:
    """Show job help when mgym job is invoked without a subcommand."""
    _show_help_and_exit_if_no_subcommand(ctx)


@suite_app.callback(invoke_without_command=True)
def suite_main(ctx: typer.Context) -> None:
    """Show suite help when mgym suite is invoked without a subcommand."""
    _show_help_and_exit_if_no_subcommand(ctx)


def list_jobs(
    jobs: list[MetriqGymJob], show_index: bool = False, show_suite_id: bool = True
) -> None:
    """List jobs recorded in the job manager.

    Args:
        jobs: List of MetriqGymJob instances.
        show_index: Whether to show the job index in the output table.
        show_suite_id: Whether to show the suite ID column.
    """
    if not jobs:
        print("No jobs found.")
        return
    print(
        tabulate(
            [job.to_table_row(show_suite_id=show_suite_id) for job in jobs],
            headers=LIST_JOBS_HEADERS if not show_suite_id else LIST_JOBS_HEADERS_FULL,
            tablefmt="grid",
            showindex=show_index,
        )
    )


def prompt_for_job(job_id: Optional[str], job_manager: JobManager) -> MetriqGymJob | None:
    """Prompt user to select a job if job_id is not provided.

    Args:
        job_id: Optional job ID or 'latest'.
        job_manager: JobManager instance.

    Returns:
        Selected MetriqGymJob or None.
    """
    if job_id:
        if job_id == LATEST_ID:
            return job_manager.get_latest_job()
        return job_manager.get_job(job_id)
    jobs = job_manager.get_jobs()
    if not jobs:
        print("No jobs found.")
        return None
    print("Available jobs:")
    list_jobs(jobs, show_index=True)
    selected_index: int
    user_input: str
    while True:
        try:
            user_input = input("Select a job index (or 'q' for quit): ")
            if user_input.lower() == "q":
                print("\nExiting...")
                return None
            selected_index = int(user_input)
            if 0 <= selected_index < len(jobs):
                break
            else:
                print(f"Invalid index. Please enter a number between 0 and {len(jobs) - 1}")
        except KeyboardInterrupt:
            print("\nExiting...")
            return None
        except ValueError:
            print("Invalid input. Please enter a valid number.")
    return jobs[selected_index]


# Type aliases for common options
ProviderOption = Annotated[
    Optional[str],
    typer.Option(
        "--provider",
        "-p",
        help="Provider name (e.g., ibm, aws, azure, ionq, local; braket aliases aws)",
    ),
]

DeviceOption = Annotated[
    Optional[str],
    typer.Option(
        "--device",
        "-d",
        help="Device identifier",
    ),
]

EstimateVerboseOption = Annotated[
    bool,
    typer.Option(
        "--verbose",
        "-v",
        help="Show per-job resources, circuit statistics, and estimation assumptions",
    ),
]

EstimateFullOption = Annotated[
    bool,
    typer.Option(
        "--full",
        help="Build every circuit instead of using benchmark-specific estimation sampling.",
    ),
]


# -----------------------------------------------------------------------------
# Job commands
# -----------------------------------------------------------------------------


@job_app.command("dispatch")
def job_dispatch(
    config: Annotated[str, typer.Argument(help="Path to job configuration JSON file")],
    provider: ProviderOption = None,
    device: DeviceOption = None,
) -> None:
    """Dispatch a benchmark job to a quantum device or simulator."""
    from metriq_gym.run import dispatch_job as _dispatch_job

    args = argparse.Namespace()
    args.config = config
    args.provider = provider
    args.device = device

    job_manager = JobManager()
    _dispatch_job(args, job_manager)


@job_app.command("estimate")
def job_estimate(
    config: Annotated[str, typer.Argument(help="Path to job configuration JSON file")],
    provider: ProviderOption = None,
    device: DeviceOption = None,
    verbose: EstimateVerboseOption = False,
    full: EstimateFullOption = False,
) -> None:
    """Estimate job costs from provider usage without dispatching.

    IBM estimates QPU seconds using backend timing metadata and local compilation.
    Quantinuum estimates H-series Quantum Credits (HQCs). AWS (or braket) shows
    total shots and tasks, counting one task per circuit. No jobs are submitted.
    These usage metrics are proxies for cost.
    """
    from metriq_gym.run import estimate_job as _estimate_job

    args = argparse.Namespace()
    args.config = config
    args.provider = provider
    args.device = device
    args.verbose = verbose
    args.full = full

    _estimate_job(args)


@job_app.command("poll")
def job_poll(
    job_id: Annotated[
        Optional[str], typer.Argument(help="Job ID to poll (use 'latest' for most recent)")
    ] = None,
    json_output: Annotated[
        Optional[str],
        typer.Option("--json", help="Export results to JSON file"),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Ignore locally cached results and refetch"),
    ] = False,
    include_raw: Annotated[
        bool,
        typer.Option(
            "--include-raw",
            help="Include raw measurement counts in JSON export for debugging/replay",
        ),
    ] = False,
) -> None:
    """Poll job status and retrieve results when complete."""
    from metriq_gym.run import poll_job as _poll_job

    args = argparse.Namespace()
    args.job_id = job_id
    args.no_cache = no_cache
    args.include_raw = include_raw
    if json_output is not None:
        args.json = json_output

    job_manager = JobManager()
    _poll_job(args, job_manager)


@job_app.command("view")
def job_view(
    job_id: Annotated[
        Optional[str], typer.Argument(help="Job ID to view (lists all if omitted)")
    ] = None,
) -> None:
    """View job details and metadata."""
    from metriq_gym.run import view_job as _view_job

    args = argparse.Namespace()
    args.job_id = job_id

    job_manager = JobManager()
    _view_job(args, job_manager)


@job_app.command("delete")
def job_delete(
    job_id: Annotated[Optional[str], typer.Argument(help="Job ID to delete")] = None,
) -> None:
    """Delete a job from the local database.

    Note: This only removes the job from local tracking. It does not cancel
    jobs running on quantum hardware.
    """
    from metriq_gym.run import delete_job as _delete_job

    args = argparse.Namespace()
    args.job_id = job_id

    job_manager = JobManager()
    _delete_job(args, job_manager)


@job_app.command("upload")
def job_upload(
    job_id: Annotated[Optional[str], typer.Argument(help="Job ID to upload")] = None,
    repo: Annotated[
        str,
        typer.Option(
            "--repo",
            help="Target GitHub repo (owner/repo)",
            envvar="MGYM_UPLOAD_REPO",
        ),
    ] = "unitaryfoundation/metriq-data",
    base_branch: Annotated[
        str,
        typer.Option(
            "--base",
            help="Base branch for the PR",
            envvar="MGYM_UPLOAD_BASE_BRANCH",
        ),
    ] = "main",
    upload_dir: Annotated[
        Optional[str],
        typer.Option(
            "--dir",
            help="Directory in repo for the JSON file",
            envvar="MGYM_UPLOAD_DIR",
        ),
    ] = None,
    branch_name: Annotated[
        Optional[str],
        typer.Option("--branch", help="Branch name for the PR"),
    ] = None,
    pr_title: Annotated[
        Optional[str],
        typer.Option("--title", help="Pull request title"),
    ] = None,
    pr_body: Annotated[
        Optional[str],
        typer.Option("--body", help="Pull request body"),
    ] = None,
    commit_message: Annotated[
        Optional[str],
        typer.Option("--commit-message", help="Commit message"),
    ] = None,
    clone_dir: Annotated[
        Optional[str],
        typer.Option(
            "--clone-dir",
            help="Working directory to clone into",
            envvar="MGYM_UPLOAD_CLONE_DIR",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Do not push or open a PR; print actions only"),
    ] = False,
    outcome: Annotated[
        Optional[RecordOutcome],
        typer.Option(
            "--outcome",
            case_sensitive=False,
            help=(
                "Upload a non-completed outcome record instead of results: "
                "'error' (default for failed jobs), 'unsupported' (device cannot run "
                "this benchmark instance) or 'not_applicable'. The latter two require --reason."
            ),
        ),
    ] = None,
    reason: Annotated[
        Optional[str],
        typer.Option("--reason", help="Human-readable reason for the --outcome classification"),
    ] = None,
) -> None:
    """Upload job results to GitHub via pull request.

    Failed jobs (dispatch raised, or the provider reported a failure) are uploaded as
    'error' outcome records carrying the captured error message.
    """
    from metriq_gym.run import upload_job as _upload_job

    args = argparse.Namespace()
    args.job_id = job_id
    args.repo = repo
    args.base_branch = base_branch
    args.upload_dir = upload_dir
    args.branch_name = branch_name
    args.pr_title = pr_title
    args.pr_body = pr_body
    args.commit_message = commit_message
    args.clone_dir = clone_dir
    args.dry_run = dry_run
    args.outcome = outcome
    args.reason = reason

    job_manager = JobManager()
    _upload_job(args, job_manager)


@job_app.command("replay")
def job_replay(
    debug_file: Annotated[
        str,
        typer.Argument(help="Path to debug JSON file (created with --include-raw)"),
    ],
    json_output: Annotated[
        Optional[str],
        typer.Option("--json", help="Export replayed results to JSON file"),
    ] = None,
) -> None:
    """Replay benchmark computation from a debug file.

    This allows recomputing benchmark results locally without access to the
    original quantum provider, using the raw measurement data captured with
    --include-raw.
    """
    from metriq_gym.run import replay_from_debug_file

    result = replay_from_debug_file(debug_file)
    if result is None:
        raise typer.Exit(1)

    if json_output:
        import json

        with open(json_output, "w") as f:
            json.dump(result.model_dump(), f, indent=4)
        print(f"Replayed results exported to {json_output}")
    else:
        # Print results to CLI
        print("\n=== Replayed Results ===")
        for key, value in result.model_dump().items():
            print(f"{key}: {value}")


# -----------------------------------------------------------------------------
# Suite commands
# -----------------------------------------------------------------------------


@suite_app.command("dispatch")
def suite_dispatch(
    suite_config: Annotated[
        str,
        typer.Argument(help="Path to suite configuration file or bundled suite name"),
    ],
    provider: ProviderOption = None,
    device: DeviceOption = None,
    components: Annotated[
        Optional[list[str]],
        typer.Option(
            "--component",
            "-c",
            help="Component to dispatch; repeat the option to select multiple components",
        ),
    ] = None,
    all_components: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Explicitly dispatch every component, including guarded full suites",
        ),
    ] = False,
) -> None:
    """Dispatch a suite of benchmark jobs to a quantum device."""
    from metriq_gym.run import dispatch_suite as _dispatch_suite

    args = argparse.Namespace()
    args.suite_config = suite_config
    args.provider = provider
    args.device = device
    args.components = components
    args.all_components = all_components

    job_manager = JobManager()
    _dispatch_suite(args, job_manager)


@suite_app.command("estimate")
def suite_estimate(
    suite_config: Annotated[
        str,
        typer.Argument(help="Path to suite configuration file or bundled suite name"),
    ],
    provider: ProviderOption = None,
    device: DeviceOption = None,
    components: Annotated[
        Optional[list[str]],
        typer.Option(
            "--component",
            "-c",
            help="Component to estimate; repeat the option to select multiple components",
        ),
    ] = None,
    all_components: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Explicitly estimate every component, including guarded full suites",
        ),
    ] = False,
    verbose: EstimateVerboseOption = False,
    full: EstimateFullOption = False,
) -> None:
    """Estimate suite costs from provider usage without dispatching.

    IBM estimates QPU seconds using backend timing metadata and local compilation.
    Quantinuum estimates H-series Quantum Credits (HQCs). AWS (or braket) shows
    total shots and tasks, counting one task per circuit.
    These usage metrics are proxies for cost.
    """
    from metriq_gym.run import estimate_suite as _estimate_suite

    args = argparse.Namespace()
    args.suite_config = suite_config
    args.provider = provider
    args.device = device
    args.components = components
    args.all_components = all_components
    args.verbose = verbose
    args.full = full

    _estimate_suite(args)


@suite_app.command("poll")
def suite_poll(
    suite_id: Annotated[Optional[str], typer.Argument(help="Suite ID to poll")] = None,
    json_output: Annotated[
        Optional[str],
        typer.Option("--json", help="Export results to JSON file"),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Ignore locally cached results and refetch"),
    ] = False,
) -> None:
    """Poll suite jobs and retrieve results when complete."""
    from metriq_gym.run import poll_suite as _poll_suite

    args = argparse.Namespace()
    args.suite_id = suite_id
    args.no_cache = no_cache
    if json_output is not None:
        args.json = json_output

    job_manager = JobManager()
    _poll_suite(args, job_manager)


@suite_app.command("view")
def suite_view(
    suite_id: Annotated[Optional[str], typer.Argument(help="Suite ID to view")] = None,
) -> None:
    """View jobs in a suite."""
    from metriq_gym.run import view_suite as _view_suite

    args = argparse.Namespace()
    args.suite_id = suite_id

    job_manager = JobManager()
    _view_suite(args, job_manager)


@suite_app.command("delete")
def suite_delete(
    suite_id: Annotated[Optional[str], typer.Argument(help="Suite ID to delete")] = None,
) -> None:
    """Delete all jobs in a suite from the local database.

    Note: This only removes the jobs from local tracking. It does not cancel
    jobs running on quantum hardware.
    """
    from metriq_gym.run import delete_suite as _delete_suite

    args = argparse.Namespace()
    args.suite_id = suite_id

    job_manager = JobManager()
    _delete_suite(args, job_manager)


@suite_app.command("upload")
def suite_upload(
    suite_id: Annotated[
        Optional[str],
        typer.Argument(help="Suite ID to upload or 'latest' for the most recent suite"),
    ] = None,
    repo: Annotated[
        str,
        typer.Option(
            "--repo",
            help="Target GitHub repo (owner/repo)",
            envvar="MGYM_UPLOAD_REPO",
        ),
    ] = "unitaryfoundation/metriq-data",
    base_branch: Annotated[
        str,
        typer.Option(
            "--base",
            help="Base branch for the PR",
            envvar="MGYM_UPLOAD_BASE_BRANCH",
        ),
    ] = "main",
    upload_dir: Annotated[
        Optional[str],
        typer.Option(
            "--dir",
            help="Directory in repo for the JSON file",
            envvar="MGYM_UPLOAD_DIR",
        ),
    ] = None,
    branch_name: Annotated[
        Optional[str],
        typer.Option("--branch", help="Branch name for the PR"),
    ] = None,
    pr_title: Annotated[
        Optional[str],
        typer.Option("--title", help="Pull request title"),
    ] = None,
    pr_body: Annotated[
        Optional[str],
        typer.Option("--body", help="Pull request body"),
    ] = None,
    commit_message: Annotated[
        Optional[str],
        typer.Option("--commit-message", help="Commit message"),
    ] = None,
    clone_dir: Annotated[
        Optional[str],
        typer.Option(
            "--clone-dir",
            help="Working directory to clone into",
            envvar="MGYM_UPLOAD_CLONE_DIR",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Do not push or open a PR; print actions only"),
    ] = False,
) -> None:
    """Upload suite results to GitHub via pull request."""
    from metriq_gym.run import upload_suite as _upload_suite

    job_manager = JobManager()
    if suite_id == LATEST_ID:
        suite_id = job_manager.get_latest_suite_id()
        if suite_id is None:
            typer.echo("No suites found in the local database.", err=True)
            raise typer.Exit(1)

    args = argparse.Namespace()
    args.suite_id = suite_id
    args.repo = repo
    args.base_branch = base_branch
    args.upload_dir = upload_dir
    args.branch_name = branch_name
    args.pr_title = pr_title
    args.pr_body = pr_body
    args.commit_message = commit_message
    args.clone_dir = clone_dir
    args.dry_run = dry_run

    _upload_suite(args, job_manager)
