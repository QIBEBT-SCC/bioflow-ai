# BioFlowAI Downstream Analysis Workspace Guidelines

This `/workspace` directory is a standard Python 3.13 `uv` project for a BioFlowAI downstream statistical analysis and visualization workflow.

## Workspace Structure

```text
/workspace/
├── pyproject.toml   # Explicit project dependencies (managed by uv add / uv remove)
├── uv.lock          # Resolved dependency lockfile
├── .venv/           # Shared Python 3.13 virtual environment
├── graph.toml       # Declarative DAG: [[nodes]], [nodes.params], [[edges]]
├── src/             # Node modules (<node_id>.py) and shared helper modules (e.g. utils.py)
├── data/            # Read-only upstream inputs (collections/, project_marks/, project_files/)
├── .cache/          # Managed Parquet cache & index.json (do not edit manually)
├── outputs/         # Clean user-facing deliverables (figures, exported tables, reports)
├── .logs/           # Managed execution logs and receipts (do not edit manually)
└── AGENTS.md        # Read-only workspace instructions
```

### Read-Only Input Layout (`data/`)

- `data/collections/<mark_name>/<sample_name>/...`: Materialized outputs from upstream dynamic `sample_mark` collections, grouped by sample name.
- `data/project_marks/<keyword>/...`: Materialized files or directories from upstream dynamic `project_mark` outputs.
- `data/project_files/<keyword>/...`: Static project-level files (`proj:<keyword>`), mounted on demand once referenced by a `ds_project_file` node in `graph.toml`.

## Workspace Tools & CLI Commands

- `bioflow-ds validate`: Static validation of `graph.toml`, node AST signatures, edge handle types, and `pyproject.toml`.
- `bioflow-ds run <node_id>`: Execute `<node_id>` (auto-running missing or stale upstream nodes) with zero-copy in-memory `DataFrame` handoff.
- `bioflow-ds run --from <node_id>`: Re-run `<node_id>` and all reachable downstream nodes.
- `bioflow-ds run --all`: Execute the full DAG.
- Run `bioflow-ds run` at most once per shell command; do not chain multiple `bioflow-ds run` invocations with `&&` or `;`, as each invocation overwrites `.logs/_run_result.json`.
- `bioflow-ds inspect <node_id> [--head 20]`: Inspect `.cache/<node_id>.parquet` schema, null counts, and sample rows.
- `uv`, `ruff`, `ty`: Dependency management, Python linting/formatting, and static type checking.
- Container inspection utilities such as `fd`, `rg`, `jq`, `yq`, and `mlr` are available for examining read-only input files.

## Environment & Dependency Policy

Manage dependencies strictly through `uv` (`uv add <pkg>`, `uv remove <pkg>`, `uv sync`). Never invoke `pip` or `conda`, create ad-hoc virtualenvs, or hand-edit `uv.lock`.

- **Prioritize core foundational packages & keep them modern**: The workspace ships with `polars`, `matplotlib`, `pyarrow`, and `loguru` (plus dev tools `ruff` and `ty`). Always keep this core stack and modern `numpy` working cleanly and up to date.
- **Avoid heavy umbrella bioinformatics packages; implement directly with Polars & matrix math**: Avoid installing large monolithic bioinformatics Python packages (such as `biopython`, `scanpy`, etc.). Whenever an operation can be implemented directly using `polars` expressions, vectorized/matrix math (`numpy`), or standard Python—such as table merging, filtering, TPM/CPM/log2 normalization, Z-score scaling, PCA/SVD, basic hypothesis tests, or parsing standard biological text tables—implement it cleanly in workspace code rather than pulling in heavy bio ecosystems.
- **Single-purpose specialized algorithm packages are allowed**: Focused, standalone algorithm or statistics packages that are non-trivial to re-implement from scratch (for example `umap-learn`, `scipy`, `statsmodels`, `scikit-learn`, `adjustText`, `lifelines`) may be installed with `uv add <pkg>` when genuinely needed.
- **Strict Python 3.13 compatibility guard**: If a candidate package lacks Python 3.13 support, depends on legacy `numpy`/`scipy` APIs, or causes `uv` to downgrade or break `polars`, `matplotlib`, `pyarrow`, or `numpy`, **do not install it** and never downgrade foundational packages to force it to fit. Choose a compatible modern alternative or compute the method directly with `polars` / `numpy` / `scipy`.

## Node Types, AST Signature Contract & `graph.toml`

Every node module lives at `src/<node_id>.py` (`node_id` must match `^[a-zA-Z][a-zA-Z0-9_]*$`) and must define **exactly one** top-level synchronous `def run(...) -> ...:` function. Reusable helper functions belong in `src/utils.py` (or `src/helpers/*.py`).

### Supported Node Types

1. **`ds_sample_collection`**: Entry node for a dynamic `sample_mark` collection.
   - Required field in `graph.toml`: `mark_name = "..."`.
   - Output handle: `path` (`Path`).
2. **`ds_project_file`**: Entry node for a dynamic `project_mark` or static project file.
   - Required field in `graph.toml`: `keyword = "proj:..."` (or `<keyword>`).
   - Output handle: `path` (`Path`).
3. **`ds_transform`**: Tabular reader, transformation, or statistical calculation node.
   - Inputs: `pl.DataFrame` (`table` handle) and/or `pathlib.Path` (`path` handle); optional handles must be typed `pl.DataFrame | None = None` or `Path | None = None`.
   - Output: **strictly one `pl.DataFrame`** (`-> pl.DataFrame`). Returning `pl.LazyFrame` or multi-table tuples is forbidden.
   - Cache: `.cache/<node_id>.parquet` is automatically persisted/overwritten and passed in memory during runs.
4. **`ds_plot`**: Statistical visualization node.
   - Inputs: `pl.DataFrame` / `Path` handles plus typed scalar parameters.
   - Output: **strictly one `matplotlib.figure.Figure`** (`-> Figure`). Do not call `plt.show()`.
   - Output path: Set a descriptive business filename ending in `.png` in `graph.toml` under `outputs/` (e.g. `output = "outputs/volcano_deg.png"`). Both `.png` (300 DPI) and `.svg` are exported automatically.
5. **`ds_export`**: Clean deliverable export node.
   - Declare reserved parameter `output_dir: Path` (injected as `Path("outputs")`) and return `-> Path` pointing to a file created inside `output_dir` (e.g. `output_dir / "deg_significant.tsv"`).
6. **`ds_code`**: General fallback node.
   - Accepts optional `output_dir: Path` and returns `-> Path` (inside `outputs/`) or `-> None`.

### Scalar Parameters & Edges in `graph.toml`

- Expose tunable thresholds, column selections, and method choices as typed scalar parameters on `def run(...)`:
  - Allowed annotations: `bool`, `int`, `float`, `str`, `Literal['a', 'b', ...]` (rendered as UI form controls).
  - Always provide sensible defaults in `def run(...)`; override customized values under `[nodes.params]` in `graph.toml`.
  - Disallowed in `def run(...)`: `*args`, `**kwargs`, untyped arguments, and container annotations (`list[...]`, `dict[...]`).
- Declare DAG connections under `[[edges]]` with `from = "<src_node>.<output_handle>"` and `to = "<dst_node>.<input_handle>"`:
  - Only matching `table -> table` and `path -> path` edges are valid; `image` outputs cannot connect into downstream inputs.
