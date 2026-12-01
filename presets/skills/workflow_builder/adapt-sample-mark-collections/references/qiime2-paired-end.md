# Example: Import Filtered Paired-End Reads into QIIME 2

## Goal

Use the filtered R1 and R2 files made by every sample workflow in one QIIME 2 import run.

The QIIME tool has three inputs:

- `manifest` receives a TSV file that lists every sample and its R1/R2 container paths.
- `r1_root` mounts the collected R1 folder inside the QIIME container at `/data/reads_r1`.
- `r2_root` mounts the collected R2 folder inside the QIIME container at `/data/reads_r2`.

(If the QIIME tool expects a single `/data/reads` folder containing two marks, see the single-tool-mount note below;
using one folder input per `sample_mark_collection` is the cleanest pattern.)

## Step 1: Save the Two Files in the Sample Workflow

Connect the filtered outputs to two `sample_mark` nodes:

```text
filtered R1 -> sample_mark with mark_name = primer_trimmed_r1
filtered R2 -> sample_mark with mark_name = primer_trimmed_r2
```

Run this workflow successfully for every sample that should be included in QIIME.

## Step 2: Add Two Collection Nodes in a Project-Level Workflow

Add two `sample_mark_collection` nodes:

```text
Node A: mark_name = "primer_trimmed_r1"
Node B: mark_name = "primer_trimmed_r2"
```

## Step 3: Connect the Nodes

```text
Node A.folder_path -> bind_param(--r1-dir) -> Python CODE node
Node B.folder_path -> bind_param(--r2-dir) -> Python CODE node
  -> select_file_in_folder(file_name = "pe_manifest.tsv")
  -> QIIME.manifest

Node A.folder_path -> QIIME.r1_root
Node B.folder_path -> QIIME.r2_root
```

## Step 4: Generate the QIIME TSV

Ask the CODE node to write `pe_manifest.tsv` with header:

```text
sample-id\tforward-absolute-filepath\treverse-absolute-filepath
```

For each sample directory present in both `--r1-dir` and `--r2-dir`:

- Use the subdirectory name as `sample-id`.
- Find the FASTQ file inside `--r1-dir/<sample_id>/` and `--r2-dir/<sample_id>/`.
- Write `/data/reads_r1/<sample_id>/<r1_filename>` and `/data/reads_r2/<sample_id>/<r2_filename>` in the TSV.

For example:

```text
sample-id    forward-absolute-filepath                      reverse-absolute-filepath
S1           /data/reads_r1/S1/sample_R1.fastq.gz           /data/reads_r2/S1/sample_R2.fastq.gz
```

Do not copy FASTQ files in the CODE node. Connect `Node A.folder_path` and `Node B.folder_path` directly to the QIIME
tool's folder inputs so those paths exist inside the QIIME container at runtime.
