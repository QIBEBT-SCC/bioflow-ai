"""Branch rules shared by the service and the standalone runner (stdlib only)."""

import hashlib
import json
import operator
import os
import stat
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from fnmatch import fnmatchcase
from itertools import combinations
from math import isfinite
from pathlib import Path, PureWindowsPath
from typing import Any

Guard = dict[str, frozenset[str]]
_OPERATORS = {
    'eq': operator.eq,
    'ne': operator.ne,
    'gt': operator.gt,
    'gte': operator.ge,
    'lt': operator.lt,
    'lte': operator.le,
}


def normalize_patterns(patterns: Sequence[str]) -> list[str]:
    """Canonicalize relative glob patterns before scanning or fingerprinting."""
    if not patterns or isinstance(patterns, str):
        msg = 'At least one file pattern is required'
        raise ValueError(msg)
    result = set()
    for raw in patterns:
        pattern = Path(raw)
        if (
            not raw.strip()
            or not pattern.parts
            or pattern.anchor
            or PureWindowsPath(raw).drive
            or '..' in pattern.parts
            or '\\' in raw
            or '\x00' in raw
        ):
            msg = f'Invalid relative file pattern: {raw!r}'
            raise ValueError(msg)
        result.add(pattern.as_posix())
    return sorted(result)


def evaluate_file_count(folder: Path | str, patterns: Sequence[str]) -> tuple[int, str]:
    """Scan matching prefixes once, propagating directory and stat errors."""
    root = Path(folder)
    if stat.S_ISLNK(root.lstat().st_mode):
        msg = f'Symlink in input directory: {root}'
        raise ValueError(msg)
    manifest: list[tuple[str, int, int]] = []

    def scan(directory: Path, prefixes: set[tuple[str, ...]]) -> None:
        # ** also matches zero directories.
        for original in tuple(prefixes):
            prefix = original
            while prefix[0] == '**' and len(prefix) > 1:
                prefix = prefix[1:]
                prefixes.add(prefix)
        with os.scandir(directory) as entries:
            for entry in entries:
                matches = [p for p in prefixes if fnmatchcase(entry.name, p[0])]
                if not matches:
                    continue
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    msg = f'Symlink in file count: {entry.path}'
                    raise ValueError(msg)
                if stat.S_ISDIR(info.st_mode):
                    children = {p if p[0] == '**' else p[1:] for p in matches if len(p) > 1 or p[0] == '**'}
                    if children:
                        scan(Path(entry.path), children)
                elif stat.S_ISREG(info.st_mode) and any(len(p) == 1 for p in matches):
                    manifest.append((Path(entry.path).relative_to(root).as_posix(), info.st_size, info.st_mtime_ns))

    scan(root, {Path(pattern).parts for pattern in normalize_patterns(patterns)})
    return len(manifest), hashlib.sha256(json.dumps(sorted(manifest)).encode()).hexdigest()


def _number(value: Any) -> int | float:
    if type(value) not in {int, float, str}:
        msg = 'Expected a finite number'
        raise ValueError(msg)
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip('+-').isdecimal():
        return int(value)
    parsed = float(value)
    if not isfinite(parsed):
        msg = 'Expected a finite number'
        raise ValueError(msg)
    return parsed


def validate_conditions(cases: Sequence[Mapping[str, Any]], value_type: str) -> None:
    """Check every operand even if an earlier case always matches."""
    for index, case in enumerate(cases):
        condition = case.get('when')
        if case.get('default'):
            if index != len(cases) - 1 or condition is not None:
                msg = 'Only the last case can be an unconditional default'
                raise ValueError(msg)
            continue
        if not condition or condition.get('op') not in _OPERATORS:
            msg = 'A non-default case needs a comparison'
            raise ValueError(msg)
        operand = condition.get('value')
        if value_type == 'number':
            _number(operand)
        elif value_type != 'string' or condition['op'] not in {'eq', 'ne'} or not isinstance(operand, str):
            msg = 'String rules require eq/ne and a string operand'
            raise ValueError(msg)


def evaluate_rule_switch(
    config: Mapping[str, Any], *, folder: Path | str | None = None, raw_value: str | None = None
) -> dict[str, Any]:
    """Select the first matching case and capture the observed input."""
    rule = config['rule']
    signature = None
    observed: int | float | str
    if rule['kind'] == 'file_count' and folder is not None:
        observed, signature = evaluate_file_count(folder, rule['patterns'])
        kind = 'number'
    elif rule['kind'] == 'value' and raw_value is not None:
        kind = rule['value_type']
        observed = _number(raw_value) if kind == 'number' else raw_value
    else:
        msg = 'Missing switch rule input'
        raise ValueError(msg)
    return {
        'mode': 'rule',
        'selected_case': select_rule_case(config['cases'], kind, observed),
        'observed_value': observed,
        'observation_signature': signature,
    }


def select_rule_case(cases: Sequence[Mapping[str, Any]], kind: str, observed: float | str) -> str:
    """Choose a case from a fresh or compile-local cached observation."""
    validate_conditions(cases, kind)
    for case in cases:
        if not case.get('default'):
            condition = case['when']
            operand = condition['value']
            if not _OPERATORS[condition['op']](observed, _number(operand) if kind == 'number' else operand):
                continue
        return case['id']
    msg = 'No matching switch case'
    raise ValueError(msg)


def normalize_guard(guard: Guard, all_cases: Guard) -> Guard:
    """Remove fully covered decisions."""
    return {key: values for key, values in guard.items() if values != all_cases[key]}


def intersect_guards(guards: Iterable[Guard]) -> Guard:
    """Combine required bindings and reject unreachable nodes."""
    result: Guard = {}
    for guard in guards:
        for key, values in guard.items():
            result[key] = result.get(key, values) & values
            if not result[key]:
                msg = f'Unreachable node: conflicting cases of switch {key}'
                raise ValueError(msg)
    return result


def mutually_exclusive(a: Guard, b: Guard) -> bool:
    """Check for a shared switch with disjoint case sets."""
    return any(a[key].isdisjoint(b[key]) for key in a.keys() & b.keys())


def merge_guards(guards: Sequence[Guard], all_cases: Guard) -> Guard:
    """Coalesce candidates differing in exactly one switch dimension."""
    if len(guards) <= 1:
        msg = 'Merge requires at least two candidates'
        raise ValueError(msg)
    keys = set().union(*guards)
    differing = [k for k in keys if len({g.get(k, all_cases[k]) for g in guards}) > 1]
    if len(differing) != 1 or not all(mutually_exclusive(a, b) for a, b in combinations(guards, 2)):
        msg = 'Merge candidates must be mutually exclusive cases of one switch with identical outer guards'
        raise ValueError(msg)
    key = differing[0]
    return normalize_guard({**guards[0], key: frozenset().union(*(g[key] for g in guards))}, all_cases)


class BindingState(StrEnum):
    """State of an individual source handle."""

    WAITING = 'waiting'
    ACTIVE = 'active'
    INACTIVE = 'inactive'
    FAILED = 'failed'


def classify_binding(status: str, source_handle: str, selected_case: str | None = None) -> BindingState:
    """Classify a source output using its persisted decision when available."""
    if status == 'skipped' or (status == 'succeeded' and selected_case is not None and selected_case != source_handle):
        return BindingState.INACTIVE
    if status == 'succeeded':
        return BindingState.ACTIVE
    if status in {'failed', 'blocked', 'cancelled'}:
        return BindingState.FAILED
    return BindingState.WAITING


def decide_ordinary_node(states: Sequence[BindingState], *, undecided: bool = False) -> str:
    """Delay failure only while an unresolved guard can still skip this node."""
    if BindingState.INACTIVE in states:
        return 'skipped'
    if BindingState.FAILED in states and not undecided:
        return 'blocked'
    return 'pending' if BindingState.WAITING in states or undecided else 'ready'


def decide_merge_node(states: Sequence[BindingState]) -> str:
    """Require a single live candidate, never falling back after failure."""
    if states.count(BindingState.ACTIVE) > 1:
        return 'failed'
    if BindingState.FAILED in states:
        return 'blocked'
    if BindingState.WAITING in states:
        return 'pending'
    return 'ready' if BindingState.ACTIVE in states else 'skipped'
