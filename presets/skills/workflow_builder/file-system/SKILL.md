---
name: file-system
description: Load project or sample files (proj:<keyword>, sample:<tag>), inspect existing marks with view_marks, and use project_mark, sample_mark, or sample_mark_collection for cross-workflow transfer or downstream analysis handoff.
---

# File System and Dynamic Marks

Initial inputs (`is_dynamic=false`) and workflow marks (`is_dynamic=true`) share the same project/sample mapping system.

## Reference Syntax

| Syntax | Scope | Loader |
|---|---|---|
| `proj:<keyword>` | Project file or directory | `file` resource |
| `sample:<tag>` | Current sample file, directory, or paired R1/R2 | `file` resource (`sequence` only for paired R1/R2) |

For sample **metadata as text** (`value_string` with `sample:<key>`), load the `using-text-inputs` skill instead.

## Discover Existing Marks

Inspect initial resources, published workflow marks, and planned draft marks across the current session before choosing a mark name or loading an upstream output:

```text
resource_node_manager(action="view_marks", params={})
```

## Related Nodes

| Node | Manager Action | Args | Input Handles | Output Handles |
|---|---|---|---|---|
| `project_mark` | `utility_node_manager` (`add_processor`) | `mark_name`, `description` | `file` | - |
| `sample_mark` | `utility_node_manager` (`add_processor`) | `mark_name`, `description` | `file` | - |
| `sample_mark_collection` | `resource_node_manager` (`add`) | `mark_name` | - | `folder_path` |

## When to Add Marks (Two Cases Only)

Add `sample_mark` or `project_mark` **only** when at least one of these two cases applies:

1. **Used by a subsequent workflow** (cross-workflow transfer):

| Need | Producer | Consumer |
|---|---|---|
| Project output -> later project workflow | `project_mark` (`project_level`) | `file` with `proj:<mark_name>` |
| Sample output -> later workflow for same sample | `sample_mark` (`sample_level`) | `file` with `sample:<mark_name>` |
| Sample outputs -> project-level aggregation | `sample_mark` (`sample_level`) | `sample_mark_collection` (`project_level`) |

2. **Used by downstream script analysis** (downstream statistical / visualization subsystem):
   - `sample_mark` (`sample_level`): materializes per-sample outputs into `data/collections/<mark_name>/<sample_name>/` for the downstream analysis subsystem.
   - `project_mark` (`project_level`): materializes project outputs into `data/project_marks/<mark_name>/` for the downstream analysis subsystem.
   - Always write a clear `description` stating the file format and biological content.

**Do not add `sample_mark` or `project_mark` in any other case.** Connect nodes within the same workflow via direct edges. Never mark intermediate files consumed only inside the current workflow (e.g., trimmed reads, intermediate BAMs, aligner indexes) or standalone reports/outputs that neither a subsequent workflow nor downstream script analysis reads. For multi-sample aggregation patterns, see `adapt-sample-mark-collections`.

## Rules

- **Scope**: `project_mark` and `sample_mark_collection` are `project_level` only; `sample_mark` is `sample_level` only.
- **Ownership**: a dynamic mark cannot overwrite an initial mapping or a mark owned by another workflow (checked at validation; delete the owning workflow or pick a new name).
- **Lifecycle**: marks publish immediately when their node succeeds and are cleared/re-synced on workflow reruns or deletion; initial files are never removed.
- **Read-only inputs**: initial files, DBs/genomes, and collection folders are read-only; if validation flags a writable pass-through input, copy it first (e.g., `copy2folder` + `select_file_in_folder`) or adjust the edge.
