---
name: using-optional-file
description: Use the optional_file processor when connecting an optional Tool output ([optional], is_required=False) to copy2folder, sample_mark, or project_mark so missing outputs are ignored instead of failing the workflow.
---

# Using the Optional File Processor

Some tools declare optional outputs (marked `[optional]`, `is_required=False`) that are validly omitted when no matching hits or records exist for a given sample. Connecting such an output directly to downstream nodes causes execution to fail if the file does not exist on disk.

Use `optional_file` between the optional Tool output and `copy2folder`, `sample_mark`, or `project_mark` so missing outputs are safely ignored instead of failing the workflow run.

## Related Nodes

| Node | Manager Action | Args | Input Handles | Output Handles |
|---|---|---|---|---|
| `optional_file` | `utility_node_manager` (`add_processor`) | - | `file` | `file_path` |

Pass `{}` for `arguments` when adding `optional_file` via `utility_node_manager(action="add_processor", ...)`.

## Connection Rules & Behavior

- **Upstream (`optional_file.file`)**: Must connect directly to an optional output (`[optional]`, `is_required=False`) of a Tool node. Required outputs, `workdir`, non-tool nodes, and subgraph boundary inputs are rejected.
- **Downstream (`optional_file.file_path`)**: Can only connect to `copy2folder.files`, `sample_mark.file`, or `project_mark.file`.
- **When the file exists**: `optional_file` forwards the path normally. `copy2folder` copies/hardlinks it, and `sample_mark` / `project_mark` registers it as usual.
- **When the file is absent**: `optional_file` succeeds without failing and omits the path:
  - `copy2folder` ignores that input and continues copying any other existing inputs (producing an empty folder if all inputs are absent).
  - `sample_mark` / `project_mark` skips registering the mark for that run.

## Example: GTDB-Tk Optional Classification Summaries

In **GTDB-Tk classify_wf**, `bac120_summary` and `ar53_summary` are both `[optional]` (`is_required=False`) because a sample might only contain bacteria, only archaea, or neither.

### Collect Multiple Optional Outputs into One Folder and Mark

Use one `optional_file` per optional output, feed them into `copy2folder`, and mark the resulting folder with `sample_mark`:

```text
GTDB-Tk classify_wf.bac120_summary -> optional_file (1).file -> optional_file (1).file_path ┐
                                                                                             ├─ copy2folder.files [folder_name = "gtdb_summary"] -> copy2folder.folder_path -> sample_mark.file
GTDB-Tk classify_wf.ar53_summary   -> optional_file (2).file -> optional_file (2).file_path ┘
```

If a sample produces only `bac120_summary`, `copy2folder` copies that file and ignores the missing `ar53_summary`; if neither is produced, `copy2folder` produces an empty `gtdb_summary` folder without error.

### Directly Mark a Single Optional Output

When collecting a single optional output across samples via `sample_mark`:

```text
GTDB-Tk classify_wf.bac120_summary -> optional_file.file -> optional_file.file_path -> sample_mark.file
```

Samples that produce `bac120_summary` are registered and materialized in the collection; samples without it skip registration without failing.
