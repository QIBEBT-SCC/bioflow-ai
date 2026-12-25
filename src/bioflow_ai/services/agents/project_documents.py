"""Project planner outputs shared by upstream and downstream agents."""

from pathlib import Path

SAMPLES_FILENAME = 'SAMPLES.md'
PLAN_FILENAME = 'PLAN.md'


def has_project_plan(workdir: Path) -> bool:
    """Whether the project directory holds both planner outputs."""
    return (workdir / SAMPLES_FILENAME).is_file() and (workdir / PLAN_FILENAME).is_file()
