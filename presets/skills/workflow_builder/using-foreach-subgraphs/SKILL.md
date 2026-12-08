---
name: using-foreach-subgraphs
description: Build a workflow stage that processes an unknown number of files produced inside one run, such as annotating every bin FASTA after binning. Configure `foreach` directly on one reusable subgraph node; do not use this for whole-workflow sample runs or cross-sample aggregation.
---

# Process dynamic files inside one workflow

Use this when an upstream node creates a folder containing an unknown number of matching files and each file needs the same follow-up analysis. The workflow itself still runs at its chosen sample or project scope. The number of child runs is determined when the ForEach subgraph executes.

Choose the right batch boundary:

- When the same complete workflow runs for registered samples, use a sample-level workflow and select the samples at run time.
- When outputs of separate sample runs must be analyzed together, use a project-level workflow with `sample_mark_collection`. Read `adapt-sample-mark-collections` for its input contract.
- When one run dynamically creates many files for identical follow-up work, add one subgraph node with `foreach` configured on its directory input port.

## Build the file stage

1. Inspect the upstream producer's actual output directory and file naming so you know the exact relative glob `pattern` (for example `*.fasta` or `**/*.fa`). A pattern with no matches fails at runtime. Do not assume every binning tool uses `.fasta`.
2. Call `subgraph_node_manager` `search` and inspect relevant results with `view`. Reuse a subgraph only when its single-file task, input handles, and outputs fit. Otherwise call `create` with `purpose="foreach"`, then inspect the returned input and output port IDs.
3. In the child task, declare external inputs with `add_subgraph_inputs` before adding tools. The builder will return the virtual source node and stable input port IDs. Connect those to the internal tools in their normal upstream-first order. Choose the outputs with `set_subgraph_outputs` (with unique output handle names) and finish with `save_subgraph`.
4. Call `subgraph_node_manager` `add` with:
   - `input_edges`: connect the upstream directory directly to the subgraph's per-item input port ID, and connect any other subgraph input ports to shared upstream sources;
   - `foreach`: `{"input_port_id": "<per_item_input_port_id>", "pattern": "<relative_glob>"}`.
   This turns the subgraph into a ForEach stage directly—no intermediate collection node is needed, and every declared subgraph output handle remains exposed on the parent canvas.
5. Connect each subgraph output handle directly to downstream tools or CODE nodes. Each output handle produces one read-only batch directory (`<output_dir>/<item_name>/<file_or_contents>`). Do not create one tool node per future file or register generated files as project samples.

ForEach children cannot contain `sample_mark` / `project_mark` or nested ForEach subgraphs. Keep cross-item aggregation after the batch stage.

## Output Contract

Each declared subgraph output handle emits one read-only directory on its output handle ID (`<output_dir>/<item_name>/<file_or_contents>`), mirroring the layout of `sample_mark_collection`:

- Exported file: `<output_dir>/<item_name>/<filename>`
- Exported directory: `<output_dir>/<item_name>/<relative_dir_contents>`
- `<item_name>` is derived deterministically from each matched input file's sanitized stem (stripping extensions and compound compression suffixes such as `.fasta.gz`), disambiguated by parent directory or numeric suffix when stems collide.

## Connection Patterns

### 1. Folder-scanning tools (e.g., MultiQC)

```text
subgraph.<output_handle> -> tool.input_folder
```

### 2. Multi-file CLI tools (`bedtools multiinter`, `featureCounts`, `samtools merge`)

Connect a subgraph output handle to one folder input and expand files with a shell wildcard:

```text
subgraph.<output_handle> -> tool.input_dir
# Command: ... {input_dir}/*/*.gff
```

### 3. CODE aggregation (e.g., merging TSV/abundance tables)

```text
subgraph.<output_handle> -> bind_param(--input-dir) -> Python/Bash/R CODE node
```

Iterate sorted `<item_name>` subdirectories inside `--input-dir` and write the merged output to `/workspace/output/...`.

### 4. Multi-output pairing across handles

When downstream analysis needs multiple outputs per item (for example `bacterial_rrna` and `archaeal_rrna`), connect each needed output handle via `bind_param` to the CODE node and pair items by matching `<item_name>` subdirectories across those input directories.

## Example: bin FASTA annotation

```text
binning output directory
  -> saved "Annotate one bin" subgraph (foreach={input_port_id: "in_1", pattern: "*.fasta"})
       input genome_fasta -> Prokka -> exposed outputs (e.g. gff, faa, tsv)
  -> subgraph.gff -> folder-consuming tool or CODE merge
```

If Prokka also needs a constant database or configuration, declare a second subgraph input and connect that input to a shared source on the parent graph. The annotation subgraph still describes one bin, independently of how many bins the producer emits.
