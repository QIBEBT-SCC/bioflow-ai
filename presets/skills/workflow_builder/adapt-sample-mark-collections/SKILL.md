---
name: adapt-sample-mark-collections
description: Aggregate outputs from sample-level runs in a project-level workflow using `sample_mark_collection`. Covers `folder_path` layout, folder-scanning tools, shell wildcards, CODE table merging, and multi-mark pairing.
---

# Aggregate Sample Run Outputs

Use `sample_mark_collection` in a `project_level` workflow when many `sample_level` runs publish the same `sample_mark`.

## Related Nodes

| Node | Manager Action | Args | Input Handles | Output Handles |
|---|---|---|---|---|
| `sample_mark_collection` | `resource_node_manager` (`add`) | `mark_name` | - | `folder_path` |

## Output Contract

- Set `mark_name` to one sample mark. `sample_mark_collection` outputs one read-only directory on `folder_path`.
- Layout inside `folder_path`:
  - Marked file: `<folder_path>/<sample_name>/<filename>`
  - Marked directory: `<folder_path>/<sample_name>/<relative_dir_contents>`
- Samples without `mark_name` are simply absent; the node fails only if no sample has an existing output.

## Connection Patterns

### 1. Folder-scanning tools (e.g., MultiQC)

```text
sample_mark_collection.folder_path -> tool.input_folder
```

### 2. Multi-file CLI tools (`bedtools multiinter`, `featureCounts`, `samtools merge`)

Connect `folder_path` to one folder input and expand files with a shell wildcard (sorted by sample name at runtime):

```text
sample_mark_collection.folder_path -> tool.peaks_dir
# Command: bedtools multiinter -i {peaks_dir}/*/*.broadPeak
```

If creating a new tool for this, declare one folder input (`<input>/<sample_name>/<filename>`) and use `{<input>}/*/*.<ext>` rather than one input per sample.

### 3. CODE aggregation (e.g., merging TSV/abundance tables)

```text
sample_mark_collection.folder_path -> bind_param(--input-dir) -> Python/Bash/R CODE node
```

Iterate sorted `<sample_name>` subdirectories inside `--input-dir` and write the merged output to `/workspace/output/...`.

### 4. Multi-mark pairing (e.g., R1 + R2 for QIIME 2)

Add one `sample_mark_collection` per mark, pair by matching `<sample_name>` subdirectories in CODE, and mount each `folder_path` directly on the downstream tool without copying data files:

```text
collection(mark_a).folder_path -> bind_param(--dir-a) -> CODE -> select_file_in_folder -> tool.manifest
collection(mark_b).folder_path -> bind_param(--dir-b) ┘
collection(mark_a).folder_path -> tool.dir_a
collection(mark_b).folder_path -> tool.dir_b
```

Write container mount paths (`<tool_mount>/<sample_name>/<filename>`) in the generated manifest. For a concrete QIIME 2 example, call `read_skill_resource(skill_name="adapt-sample-mark-collections", resource_path="references/qiime2-paired-end.md")`.
