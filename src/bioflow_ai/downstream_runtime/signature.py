"""Static AST signature parser for downstream Python node modules."""

import ast
from dataclasses import dataclass, field
from typing import Any

from .models import (
    ENTRY_NODE_TYPES,
    NODE_TYPES,
    Diagnostic,
    HandleKind,
    HandleSpec,
    ParamKind,
    ParamSpec,
    ReturnKind,
    SignatureResult,
)

_SCALAR_KINDS = {'bool', 'int', 'float', 'str'}
_PARAM_KIND_MAP: dict[str, ParamKind] = {
    'bool': 'bool',
    'int': 'int',
    'float': 'float',
    'str': 'str',
    'select': 'select',
}
_DATA_KINDS = {'dataframe', 'path'}
_TWO_PARTS = 2
_THREE_PARTS = 3


@dataclass
class _ImportEnv:
    polars_modules: set[str] = field(default_factory=set)
    dataframe_names: set[str] = field(default_factory=set)
    lazyframe_names: set[str] = field(default_factory=set)
    pathlib_modules: set[str] = field(default_factory=set)
    path_names: set[str] = field(default_factory=set)
    matplotlib_modules: set[str] = field(default_factory=set)
    matplotlib_figure_modules: set[str] = field(default_factory=set)
    figure_names: set[str] = field(default_factory=set)
    typing_modules: set[str] = field(default_factory=set)
    literal_names: set[str] = field(default_factory=set)
    optional_names: set[str] = field(default_factory=set)
    union_names: set[str] = field(default_factory=set)


def entry_node_signature(node_type: str) -> SignatureResult:
    """Return the fixed signature for an upstream entry node."""
    if node_type not in ENTRY_NODE_TYPES:
        return SignatureResult(
            diagnostics=(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_NODE_TYPE',
                    message=f'Unsupported downstream node type: {node_type!r}.',
                ),
            )
        )
    return SignatureResult(
        input_handles=(),
        output_handles=(HandleSpec(name='path', kind='path', required=True),),
        params=(),
        has_output_dir=False,
        return_kind='path',
        diagnostics=(),
    )


def _collect_imports(tree: ast.Module) -> _ImportEnv:
    env = _ImportEnv()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split('.')[0]
                if alias.name == 'polars' and (alias.asname is not None or '.' not in alias.name):
                    env.polars_modules.add(local)
                elif alias.name == 'pathlib' and (alias.asname is not None or '.' not in alias.name):
                    env.pathlib_modules.add(local)
                elif alias.name == 'matplotlib' and alias.asname is not None:
                    env.matplotlib_modules.add(local)
                elif alias.name == 'matplotlib' and '.' not in alias.name:
                    env.matplotlib_modules.add('matplotlib')
                elif alias.name == 'matplotlib.figure':
                    if alias.asname is not None:
                        env.matplotlib_figure_modules.add(alias.asname)
                    else:
                        env.matplotlib_modules.add('matplotlib')
                elif alias.name == 'typing' and (alias.asname is not None or '.' not in alias.name):
                    env.typing_modules.add(local)
        elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
            for alias in stmt.names:
                if alias.name == '*':
                    continue
                local = alias.asname or alias.name
                if stmt.module == 'polars':
                    if alias.name == 'DataFrame':
                        env.dataframe_names.add(local)
                    elif alias.name == 'LazyFrame':
                        env.lazyframe_names.add(local)
                elif stmt.module == 'pathlib':
                    if alias.name == 'Path':
                        env.path_names.add(local)
                elif stmt.module == 'matplotlib':
                    if alias.name == 'figure':
                        env.matplotlib_figure_modules.add(local)
                elif stmt.module == 'matplotlib.figure':
                    if alias.name == 'Figure':
                        env.figure_names.add(local)
                elif stmt.module in {'typing', 'typing_extensions'}:
                    if alias.name == 'Literal':
                        env.literal_names.add(local)
                    elif alias.name == 'Optional':
                        env.optional_names.add(local)
                    elif alias.name == 'Union':
                        env.union_names.add(local)
    return env


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is None:
            return None
        return f'{parent}.{node.attr}'
    return None


def _parse_annotation_expr(node: ast.AST, line: int) -> tuple[ast.AST | None, Diagnostic | None]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            parsed = ast.parse(node.value, mode='eval').body
        except SyntaxError as error:
            return None, Diagnostic(
                level='error',
                code='INVALID_ANNOTATION_SYNTAX',
                message=f'Invalid string annotation syntax: {error.msg}',
                line=line,
                column=node.col_offset,
            )
        return parsed, None
    return node, None


def _is_none_expr(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_typing_member(node: ast.AST, direct_names: set[str], typing_modules: set[str], member: str) -> bool:
    dotted = _dotted_name(node)
    if dotted is None:
        return False
    if dotted in direct_names:
        return True
    parts = dotted.split('.')
    return len(parts) == _TWO_PARTS and parts[0] in typing_modules and parts[1] == member


def _unwrap_optional(node: ast.AST, env: _ImportEnv) -> tuple[ast.AST, bool, bool]:
    """Return ``(inner_node, is_optional, invalid_union)``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        members = _flatten_bitor(node)
        non_none = [item for item in members if not _is_none_expr(item)]
        has_none = len(non_none) < len(members)
        if len(non_none) == 1:
            return non_none[0], has_none, False
        return node, has_none, True

    if isinstance(node, ast.Subscript):
        if _is_typing_member(node.value, env.optional_names, env.typing_modules, 'Optional'):
            return node.slice, True, False
        if _is_typing_member(node.value, env.union_names, env.typing_modules, 'Union'):
            slice_items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            non_none = [item for item in slice_items if not _is_none_expr(item)]
            has_none = len(non_none) < len(slice_items)
            if len(non_none) == 1:
                return non_none[0], has_none, False
            return node, has_none, True

    return node, False, False


def _flatten_bitor(node: ast.BinOp) -> list[ast.AST]:
    items: list[ast.AST] = []
    for side in (node.left, node.right):
        if isinstance(side, ast.BinOp) and isinstance(side.op, ast.BitOr):
            items.extend(_flatten_bitor(side))
        else:
            items.append(side)
    return items


def _classify_base_type(node: ast.AST, env: _ImportEnv) -> tuple[str, tuple[Any, ...] | None, str | None]:
    """Return ``(kind, literal_options, error_tuple_code)``."""
    if _is_none_expr(node):
        return 'none', None, None

    if isinstance(node, ast.Subscript):
        if _is_typing_member(node.value, env.literal_names, env.typing_modules, 'Literal'):
            raw_items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            if not raw_items:
                return 'unsupported', None, 'EMPTY_LITERAL'
            options: list[Any] = []
            for item in raw_items:
                try:
                    value = ast.literal_eval(item)
                except (ValueError, TypeError):
                    return 'unsupported', None, 'NON_LITERAL_OPTION'
                if not isinstance(value, (str, int, float, bool)):
                    return 'unsupported', None, 'UNSUPPORTED_LITERAL_OPTION'
                options.append(value)
            return 'select', tuple(options), None
        return 'unsupported', None, None

    dotted = _dotted_name(node)
    if dotted is None:
        return 'unsupported', None, None

    parts = dotted.split('.')
    if dotted in env.dataframe_names or (
        len(parts) == _TWO_PARTS and parts[0] in env.polars_modules and parts[1] == 'DataFrame'
    ):
        return 'dataframe', None, None
    if dotted in env.lazyframe_names or (
        len(parts) == _TWO_PARTS and parts[0] in env.polars_modules and parts[1] == 'LazyFrame'
    ):
        return 'lazyframe', None, None
    if dotted in env.path_names or (
        len(parts) == _TWO_PARTS and parts[0] in env.pathlib_modules and parts[1] == 'Path'
    ):
        return 'path', None, None
    if dotted in env.figure_names:
        return 'figure', None, None
    if len(parts) == _TWO_PARTS and parts[0] in env.matplotlib_figure_modules and parts[1] == 'Figure':
        return 'figure', None, None
    if (
        len(parts) == _THREE_PARTS
        and parts[0] in env.matplotlib_modules
        and parts[1] == 'figure'
        and parts[2] == 'Figure'
    ):
        return 'figure', None, None
    if dotted in _SCALAR_KINDS:
        return dotted, None, None
    return 'unsupported', None, None


def _eval_default_value(
    default_node: ast.AST,
    kind: str,
    options: tuple[Any, ...] | None,
    *,
    line: int,
    param_name: str,
    node_id: str | None,
) -> tuple[Any, Diagnostic | None]:
    col = getattr(default_node, 'col_offset', None)
    try:
        value = ast.literal_eval(default_node)
    except (ValueError, TypeError):
        return None, Diagnostic(
            level='error',
            code='NON_LITERAL_DEFAULT',
            message=f'Parameter {param_name!r} default must be a static Python literal.',
            node_id=node_id,
            line=line,
            column=col,
        )

    if kind == 'bool':
        if not isinstance(value, bool):
            return None, Diagnostic(
                level='error',
                code='INVALID_DEFAULT_TYPE',
                message=f'Parameter {param_name!r} expects a bool default, got {type(value).__name__}.',
                node_id=node_id,
                line=line,
                column=col,
            )
        return value, None

    if kind == 'int':
        if isinstance(value, bool) or not isinstance(value, int):
            return None, Diagnostic(
                level='error',
                code='INVALID_DEFAULT_TYPE',
                message=f'Parameter {param_name!r} expects an int default, got {type(value).__name__}.',
                node_id=node_id,
                line=line,
                column=col,
            )
        return value, None

    if kind == 'float':
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, Diagnostic(
                level='error',
                code='INVALID_DEFAULT_TYPE',
                message=f'Parameter {param_name!r} expects a float default, got {type(value).__name__}.',
                node_id=node_id,
                line=line,
                column=col,
            )
        return float(value), None

    if kind == 'str':
        if not isinstance(value, str):
            return None, Diagnostic(
                level='error',
                code='INVALID_DEFAULT_TYPE',
                message=f'Parameter {param_name!r} expects a str default, got {type(value).__name__}.',
                node_id=node_id,
                line=line,
                column=col,
            )
        return value, None

    if kind == 'select':
        matched = any(type(value) is type(opt) and value == opt for opt in (options or ()))
        if not matched:
            return None, Diagnostic(
                level='error',
                code='INVALID_DEFAULT_OPTION',
                message=f'Parameter {param_name!r} default {value!r} must be one of {list(options or ())}.',
                node_id=node_id,
                line=line,
                column=col,
            )
        return value, None

    return value, None


def _aligned_args(func: ast.FunctionDef) -> list[tuple[ast.arg, ast.AST | None]]:
    positional = list(func.args.posonlyargs) + list(func.args.args)
    pos_defaults: list[ast.AST | None] = [None] * (len(positional) - len(func.args.defaults)) + list(func.args.defaults)
    pairs = list(zip(positional, pos_defaults, strict=True))
    pairs.extend(zip(func.args.kwonlyargs, func.args.kw_defaults, strict=True))
    return pairs


def _validate_return_annotation(
    node_type: str,
    returns: ast.AST | None,
    env: _ImportEnv,
    *,
    func_line: int,
    node_id: str | None,
) -> tuple[tuple[HandleSpec, ...], ReturnKind, list[Diagnostic]]:
    if returns is None:
        return (
            (),
            'none',
            [
                Diagnostic(
                    level='error',
                    code='MISSING_RETURN_ANNOTATION',
                    message='Function `run` must declare an explicit return type annotation.',
                    node_id=node_id,
                    line=func_line,
                )
            ],
        )

    parsed_ret, syntax_diag = _parse_annotation_expr(returns, getattr(returns, 'lineno', func_line))
    if syntax_diag is not None or parsed_ret is None:
        return (), 'none', [syntax_diag] if syntax_diag is not None else []

    ret_line = getattr(returns, 'lineno', func_line)
    ret_col = getattr(returns, 'col_offset', None)

    if isinstance(parsed_ret, ast.Subscript) and _dotted_name(parsed_ret.value) in {'tuple', 'typing.Tuple', 'Tuple'}:
        return (
            (),
            'none',
            [
                Diagnostic(
                    level='error',
                    code='MULTI_OUTPUT_UNSUPPORTED',
                    message='Multiple outputs (tuple) are not supported; each node must return a single value.',
                    node_id=node_id,
                    line=ret_line,
                    column=ret_col,
                )
            ],
        )

    inner, is_optional, invalid_union = _unwrap_optional(parsed_ret, env)
    if invalid_union or is_optional:
        return (
            (),
            'none',
            [
                Diagnostic(
                    level='error',
                    code='INVALID_RETURN_TYPE',
                    message='Return annotation cannot be Optional or a Union.',
                    node_id=node_id,
                    line=ret_line,
                    column=ret_col,
                )
            ],
        )

    kind, _, _ = _classify_base_type(inner, env)
    if kind == 'lazyframe':
        return (
            (),
            'none',
            [
                Diagnostic(
                    level='error',
                    code='UNSUPPORTED_LAZYFRAME',
                    message='pl.LazyFrame is not supported in V1; return pl.DataFrame instead.',
                    node_id=node_id,
                    line=ret_line,
                    column=ret_col,
                )
            ],
        )

    expected_by_type: dict[str, tuple[str, HandleKind, ReturnKind, str]] = {
        'ds_transform': ('table', 'table', 'table', 'pl.DataFrame'),
        'ds_plot': ('image', 'image', 'image', 'matplotlib.figure.Figure'),
        'ds_export': ('file', 'path', 'path', 'pathlib.Path'),
    }
    if node_type in expected_by_type:
        handle_name, handle_kind, return_kind, label = expected_by_type[node_type]
        expected_base = {'table': 'dataframe', 'image': 'figure', 'path': 'path'}[handle_kind]
        if kind != expected_base:
            return (
                (),
                'none',
                [
                    Diagnostic(
                        level='error',
                        code='INVALID_RETURN_TYPE',
                        message=f'Node type {node_type!r} must return `{label}`.',
                        node_id=node_id,
                        line=ret_line,
                        column=ret_col,
                    )
                ],
            )
        return (HandleSpec(name=handle_name, kind=handle_kind, required=True),), return_kind, []

    if node_type == 'ds_code':
        if kind == 'path':
            return (HandleSpec(name='folder', kind='path', required=True),), 'path', []
        if kind == 'none':
            return (HandleSpec(name='folder', kind='path', required=True),), 'none', []
        return (
            (),
            'none',
            [
                Diagnostic(
                    level='error',
                    code='INVALID_RETURN_TYPE',
                    message='Node type `ds_code` must return `pathlib.Path` or `None`.',
                    node_id=node_id,
                    line=ret_line,
                    column=ret_col,
                )
            ],
        )

    return (), 'none', []


def parse_node_signature(node_type: str, source: str, *, node_id: str | None = None) -> SignatureResult:
    """Statically parse the ``def run(...)`` contract of a downstream node module."""
    if node_type not in NODE_TYPES:
        return SignatureResult(
            diagnostics=(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_NODE_TYPE',
                    message=f'Unsupported downstream node type: {node_type!r}.',
                    node_id=node_id,
                ),
            )
        )
    if node_type in ENTRY_NODE_TYPES:
        return entry_node_signature(node_type)

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return SignatureResult(
            diagnostics=(
                Diagnostic(
                    level='error',
                    code='SYNTAX_ERROR',
                    message=f'Python syntax error: {error.msg}',
                    node_id=node_id,
                    line=error.lineno,
                    column=error.offset,
                ),
            )
        )

    env = _collect_imports(tree)
    async_runs = [stmt for stmt in tree.body if isinstance(stmt, ast.AsyncFunctionDef) and stmt.name == 'run']
    if async_runs:
        return SignatureResult(
            diagnostics=(
                Diagnostic(
                    level='error',
                    code='ASYNC_RUN_UNSUPPORTED',
                    message='Entry function `run` must be synchronous (`def run(...)`), not `async def`.',
                    node_id=node_id,
                    line=async_runs[0].lineno,
                    column=async_runs[0].col_offset,
                ),
            )
        )

    run_funcs = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name == 'run']
    if not run_funcs:
        return SignatureResult(
            diagnostics=(
                Diagnostic(
                    level='error',
                    code='MISSING_RUN_FUNC',
                    message='Node module must define a top-level `def run(...)` function.',
                    node_id=node_id,
                ),
            )
        )
    if len(run_funcs) > 1:
        return SignatureResult(
            diagnostics=(
                Diagnostic(
                    level='error',
                    code='DUPLICATE_RUN_FUNC',
                    message='Node module must define only one top-level `run` function.',
                    node_id=node_id,
                    line=run_funcs[1].lineno,
                    column=run_funcs[1].col_offset,
                ),
            )
        )

    func = run_funcs[0]
    diagnostics: list[Diagnostic] = []
    input_handles: list[HandleSpec] = []
    params: list[ParamSpec] = []
    has_output_dir = False

    if func.args.vararg is not None:
        diagnostics.append(
            Diagnostic(
                level='error',
                code='UNSUPPORTED_VARARG',
                message=f'Variadic `*{func.args.vararg.arg}` is not supported in `run(...)`.',
                node_id=node_id,
                line=func.args.vararg.lineno,
                column=func.args.vararg.col_offset,
            )
        )
    if func.args.kwarg is not None:
        diagnostics.append(
            Diagnostic(
                level='error',
                code='UNSUPPORTED_KWARG',
                message=f'Variadic `**{func.args.kwarg.arg}` is not supported in `run(...)`.',
                node_id=node_id,
                line=func.args.kwarg.lineno,
                column=func.args.kwarg.col_offset,
            )
        )

    for arg, default_node in _aligned_args(func):
        arg_line = arg.lineno
        if arg.annotation is None:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='MISSING_TYPE_ANNOTATION',
                    message=f'Parameter `{arg.arg}` must have an explicit type annotation.',
                    node_id=node_id,
                    line=arg_line,
                    column=arg.col_offset,
                )
            )
            continue

        parsed_ann, syntax_diag = _parse_annotation_expr(arg.annotation, arg_line)
        if syntax_diag is not None or parsed_ann is None:
            if syntax_diag is not None:
                diagnostics.append(
                    Diagnostic(
                        level=syntax_diag.level,
                        code=syntax_diag.code,
                        message=syntax_diag.message,
                        node_id=node_id,
                        line=syntax_diag.line,
                        column=syntax_diag.column,
                    )
                )
            continue

        inner_ann, is_optional, invalid_union = _unwrap_optional(parsed_ann, env)
        if invalid_union:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNSUPPORTED_ANNOTATION',
                    message=f'Unsupported Union annotation on parameter `{arg.arg}`.',
                    node_id=node_id,
                    line=arg_line,
                    column=arg.col_offset,
                )
            )
            continue

        kind, options, extra_err = _classify_base_type(inner_ann, env)
        if kind == 'lazyframe':
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNSUPPORTED_LAZYFRAME',
                    message=f'Parameter `{arg.arg}` uses `pl.LazyFrame`, which is not supported in V1; use `pl.DataFrame`.',
                    node_id=node_id,
                    line=arg_line,
                    column=arg.col_offset,
                )
            )
            continue

        if arg.arg == 'output_dir' and node_type in {'ds_export', 'ds_code'}:
            if is_optional or kind != 'path':
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='INVALID_OUTPUT_DIR_TYPE',
                        message='Reserved parameter `output_dir` must be annotated as non-optional `pathlib.Path`.',
                        node_id=node_id,
                        line=arg_line,
                        column=arg.col_offset,
                    )
                )
            else:
                has_output_dir = True
            continue

        if kind in _DATA_KINDS:
            if default_node is not None and not _is_none_expr(default_node):
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='INVALID_DEFAULT',
                        message=f'Data input handle `{arg.arg}` only supports `= None` as a default.',
                        node_id=node_id,
                        line=arg_line,
                        column=getattr(default_node, 'col_offset', None),
                    )
                )
                continue
            handle_kind: HandleKind = 'table' if kind == 'dataframe' else 'path'
            input_handles.append(HandleSpec(name=arg.arg, kind=handle_kind, required=not is_optional))
            continue

        if kind in _PARAM_KIND_MAP:
            if is_optional:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='OPTIONAL_SCALAR_UNSUPPORTED',
                        message=f'Scalar parameter `{arg.arg}` cannot be Optional; provide a non-optional scalar type.',
                        node_id=node_id,
                        line=arg_line,
                        column=arg.col_offset,
                    )
                )
                continue
            default_value: Any = None
            required = default_node is None
            if default_node is not None:
                default_value, default_diag = _eval_default_value(
                    default_node,
                    kind,
                    options,
                    line=arg_line,
                    param_name=arg.arg,
                    node_id=node_id,
                )
                if default_diag is not None:
                    diagnostics.append(default_diag)
                    continue
            param_kind = _PARAM_KIND_MAP[kind]
            params.append(
                ParamSpec(
                    name=arg.arg,
                    kind=param_kind,
                    required=required,
                    default=default_value,
                    options=options or (),
                )
            )
            continue

        err_msg = f'Unsupported parameter annotation on `{arg.arg}`.'
        if extra_err == 'EMPTY_LITERAL':
            err_msg = f'Literal annotation on `{arg.arg}` must list at least one option.'
        elif extra_err in {'NON_LITERAL_OPTION', 'UNSUPPORTED_LITERAL_OPTION'}:
            err_msg = f'Literal options on `{arg.arg}` must be static str/int/float/bool constants.'
        diagnostics.append(
            Diagnostic(
                level='error',
                code=extra_err or 'UNSUPPORTED_ANNOTATION',
                message=err_msg,
                node_id=node_id,
                line=arg_line,
                column=arg.col_offset,
            )
        )

    output_handles, return_kind, ret_diags = _validate_return_annotation(
        node_type,
        func.returns,
        env,
        func_line=func.lineno,
        node_id=node_id,
    )
    diagnostics.extend(ret_diags)

    return SignatureResult(
        input_handles=tuple(input_handles),
        output_handles=output_handles,
        params=tuple(params),
        has_output_dir=has_output_dir,
        return_kind=return_kind,
        diagnostics=tuple(diagnostics),
    )
