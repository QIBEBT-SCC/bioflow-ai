## Examples

Assume that the tool library already contains the following two tools:

### Existing tool 1: `samtools view (bam2bam)`

- Input:
  - BAM
- Output:
  - BAM

This tool represents general BAM-to-BAM processing with `samtools view`. Options such as `-q`, `-f`, `-F`, `-h`, and threading parameters can be configured as needed.

### Existing tool 2: `samtools view (bam2header)`

- Input:
  - BAM
- Output:
  - SAM header

This tool runs `samtools view -H` and extracts the SAM header from the input BAM.

---

### Positive example: create a new tool

Suppose a workflow needs to run:

```bash
samtools view input.bam chr1 chr2 chrX
```

This operation requires (BAM + BAI + region arguments) and produces (BAM).
The existing `samtools view (bam2bam)` tool is insufficient because region-based random access requires an indexed BAM and additional positional region arguments.

A new `samtools view (bam2bam with regions)` tool should therefore be created with an interface such as:

- Input:
  - BAM
  - BAI
  - regions
- Output:
  - BAM

The reason for creating the tool is not that it performs “region extraction”, but that its required interface differs from the existing BAM-to-BAM tool.

---

### Negative example 1: reuse one existing tool with different parameters

Suppose a workflow needs:

```bash
samtools view \
    -f 2 \
    -F 3844 \
    -q 20 \
    input.bam
```

This command selects properly paired reads, removes reads matching specific SAM flags, and applies a minimum mapping-quality threshold.
Although this may represent a distinct analytical task such as “strict BAM filtering”, its interface remains (BAM → BAM)

Therefore, a new tool such as `samtools view (strict filtering)` should **not** be created.
Instead, reuse `samtools view (bam2bam)` and update its parameters:

```text
-f 2 -F 3844 -q 20
```

The analytical behavior changes, but the tool interface does not.

---

### Negative example 2: compose existing tools and a glue step

Suppose a workflow needs to perform strict filtering while excluding the mitochondrial reference.

The original compound shell command below must be split across workflow nodes:

```bash
samtools view \
    -o output.strict.bam \
    -h \
    -b \
    -f 2 \
    -F 3844 \
    -q 20 \
    input.bam \
    $(samtools view -H input.bam \
        | awk '$1=="@SQ" && $2!="SN:MT"' \
        | cut -f2 \
        | sed 's/^SN://')
```

It may be tempting to create a dedicated tool such as `samtools view (strict filtering without MT)`
However, this is unnecessary because the task can be decomposed into existing reusable components.

First, use `samtools view (bam2header)` to obtain the SAM header.
Then use a simple bash step to extract reference names from the header while excluding `MT`:
Finally, pass those regions together with the filtering parameters to `samtools view (bam2bam with regions)` using parameters such as:

```text
-f 2 -F 3844 -q 20
```

The workflow therefore becomes:

```text
BAM
 │
 ├───────────────┐
 │               │
 ▼               │
bam2header       │
 │               │
 ▼               │
code: extract    │
non-MT regions   │
 │               │
 ▼               ▼
regions      BAM + BAI
     \          /
      \        /
       ▼      ▼
samtools view
(bam2bam with regions)
       │
       ▼
 filtered BAM
```

No new task-specific tool is required.

The general principle is that a workflow-specific operation should preferably be expressed through **parameterization and composition of reusable tools**. A new tool should be introduced only when the required interface itself is new.

In short:

> **Create tools for distinct interfaces, not for distinct parameter combinations or analytical intentions.**
