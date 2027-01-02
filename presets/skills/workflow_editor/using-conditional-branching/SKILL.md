---
name: using-conditional-branching
description: "当任务明确需要按运行时结果条件路由、跳过部分下游步骤或走互斥分支时查阅"
---

# Using Conditional Branching (`switch` and `merge`)

Use `switch` and `merge` **only** when the workflow explicitly requires runtime conditional routing—for example, skipping a tool that fails when 0 or 1 files remain, routing between alternative steps based on a runtime file count or value, or letting an AI agent inspect an input to select one branch.

Do **not** add conditional branches in ordinary linear workflows or for gratuitous defensive checks. If you only need to handle an `[optional]` (`is_required=False`) tool output for `copy2folder`, `sample_mark`, or `project_mark`, load `using-optional-file` instead.

## Related Nodes

| Node | Manager Action | Args | Input Handles | Output Handles |
|---|---|---|---|---|
| `switch` | `utility_node_manager` (`add_processor` / `update_processor`) | `mode`, `cases`, plus `rule` (`mode="rule"`) or `prompt` and optional `model_role` (`mode="llm"`) | `path` (+ `value` when `mode="rule"` and `rule.kind="value"`) | One output handle per `case.id` |
| `merge` | `utility_node_manager` (`add_processor` / `update_processor`) | Optional `output_kind` (`"any"` \| `"file"` \| `"directory"`) | `candidates` (multiple mutually exclusive edges) | `path` |

## Configuring `switch`

### Inputs and Cases

- **`path`**: Requires a single file or directory path. Rejects `value_string`, `read_file_content`, `optional_file`, `collect_mount_dirs`, and `bind_param`.
- **`value`**: Exposed only when `mode="rule"` and `rule.kind="value"`. Requires `value_string` or `read_file_content`.
- No auxiliary mounts or extra inputs exist on `switch`.
- **`cases`** (`min_length=2`): Each case needs a unique `id` matching `^[a-z][a-z0-9_]{0,63}$` (excluding reserved names `workdir` and `log`), plus optional `label` and `description`. Each `case.id` is directly the logical output handle name.
- At runtime, exactly one case activates and forwards `path` without copying. Unselected branches and their exclusive downstream nodes are marked `skipped`.

### Rule Mode (`mode="rule"`)

- File count rule: `rule: {"kind": "file_count", "patterns": ["*.fa", ...]}` recursively counts regular files matching relative glob patterns under `path`. A missing/unreadable directory or matched symlink fails the node.
- Value rule: `rule: {"kind": "value", "value_type": "number" | "string"}` compares the text or numeric input on `value`.
- Cases are evaluated top-to-bottom (first match wins):
  - Each case specifies `when: {"op": ..., "value": ...}`.
  - Supported operators: `eq`, `ne`, `gt`, `gte`, `lt`, `lte` with finite numbers; `eq`, `ne` only for strings.
  - Only the **last** case may omit `when` and set `default: true`. If no case matches, the node fails.

### LLM Mode (`mode="llm"`)

- Set `prompt` (non-empty instruction) and optional `model_role` (`"agent"` default, or `"simple"`).
- Cases must **not** set `when` or `default`; describe each branch's selection criteria in `description`.
- At runtime, only `path` is mounted read-only at `/data/input` inside an inspection container, and the model selects one `case.id` via structured output.
- Use LLM mode only when rule-based counting or value comparison cannot express the condition; never use it for heavy analysis.

## Branch Endings

1. **Reconverge with `merge`**: Connect provably mutually exclusive branch paths to `merge.candidates`. `merge.path` forwards the one active path (zero copy) and enforces `output_kind` (`"any"` / `"file"` / `"directory"`). If all incoming branches are skipped, `merge` is also skipped. Non-exclusive inputs are rejected.
2. **Mutually exclusive same-named marks**: Within one workflow, multiple `sample_mark` or `project_mark` nodes may share the same `mark_name` **only** when they sit on provably mutually exclusive branches. Cross-workflow duplicate marks and consuming a mark produced by the same workflow remain forbidden.
3. **Unconnected branch (early stop)**: A `switch` output handle may remain unconnected (for example, `zero` when no items remain). When that branch is chosen, the other branches are skipped and the workflow run settles as `succeeded`.

## Subgraphs, ForEach, and Editing Helpers

- Inside a `ForEach` subgraph, only `mode="rule"` is allowed (`mode="llm"` is rejected), and every exposed subgraph output port must cover all branches (typically via `merge`).
- Use `utility_node_manager(action="update_processor", ...)` to update processor arguments while keeping connected handles.
- Use `workflow_manager(action="patch_edges", ...)` to remove and add edges atomically.

## Example: Binning Dereplication (3-Way `file_count`)

```json
{
  "mode": "rule",
  "rule": { "kind": "file_count", "patterns": ["*.fa", "*.fasta", "*.fna"] },
  "cases": [
    { "id": "derep", "label": "Dereplicate", "when": { "op": "gte", "value": 2 } },
    { "id": "single", "label": "Single bin", "when": { "op": "eq", "value": 1 } },
    { "id": "zero", "label": "No bins", "default": true }
  ]
}
```

```text
filtered_bins_dir -> switch.path
  switch.derep  -> dRep -> sample_mark(final_bins)   (or merge.candidates)
  switch.single -> sample_mark(final_bins)           (or merge.candidates)
  switch.zero   -> (unconnected: run finishes as succeeded)
```
