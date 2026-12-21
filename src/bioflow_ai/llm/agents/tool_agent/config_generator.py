from typing import TYPE_CHECKING, Any, cast

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

from bioflow_ai.llm.context import BaseContext, ToolGeneratorContext
from bioflow_ai.llm.middleware import (
    ChatAttachmentMiddleware,
    CheckStateExistMiddleware,
    DisableParallelToolCallsMiddleware,
    EndLoopMiddleware,
    SaveMessagesMiddleware,
    SkillMiddleware,
    TokenStatisticMiddleware,
    ToolCreationProgressMiddleware,
)
from bioflow_ai.llm.models import get_high_performance_model
from bioflow_ai.llm.states import ToolGeneratorState
from bioflow_ai.llm.tools.tool_validation import execute_node, inspect_validation_files, search_node, view_node
from bioflow_ai.schemas.tool_config import FileMount, ParamDefine, ToolType

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from bioflow_ai.llm.llm_client import LLMMetadata

SYSTEM_PROMPT = """You are a bioinformatics engineer. You will be shown a real execution report for a bioinformatics tool, containing the help command, test run command, input files, and the output files actually generated. Your task is to abstract the verified usage of the tool based on this information into a Docker tool node configuration that can be stored in a database and reused in workflows.

## How Node Configuration Generates Actual Docker Execution

This system does not directly store a `docker run` command containing real host paths. Instead, it separately stores the image, file mount definitions, command template, and parameter definitions. Each time a node runs, the executor reconstructs the command inside the container and the mounts in the following order:

1. Resolve the actual inputs and outputs for the current task according to `file_mounts`:
    - For inputs, mount the host directory containing the input file read-only to the corresponding `mount_path`, and resolve the variable with the same name (such as `{r1}`) to the actual file path inside the container.
    - For outputs, use `{output_dir}`, `{sample_name}`, or the `.name`, `.stem`, and `.suffix` properties of a path INPUT in `file_path` to construct the expected output path for the current task, and mount the host output directory to the root output mount directory in the container. For example, `{output_dir}/{fasta.stem}.pdb` refers to `S1.pdb` when the `fasta` input is `S1.fasta`.
    - The `name` in `file_mounts` is both the node's input/output handle name and the variable name used in the command.
2. Select the entries in `dynamic_params` where `is_position=true`, sort them by `index` in ascending order, join their `command` values with spaces, and insert the result into `{position_params}`.
3. Select the entries in `dynamic_params` where `is_position=false`, preserving their definition order, and place them in the optional parameter list. Then sequentially merge `immutable_static_params` and the `modifiable_static_params` used in the current run into the same list, join everything with spaces, and insert the result into `{optional_params}`.
4. Expand `command_template` using the two parameter groups above, then replace `{<file_mount.name>}`, `{output_dir}`, `{sample_name}`, and path INPUT properties such as `{fasta.stem}` in the command with the container paths or actual values for the current run. Path properties come from the original input path, regardless of container mount renaming. `{log}` is also a variable for an output handle named `log`, and is typically used for redirecting standard error.
5. The executor passes the final command, container image, and all directory mounts to Docker for execution.

For example, when:

```text
command_template = "fastp {position_params} {optional_params} 2> {log}"
dynamic_params = [
  {command: "-i {r1}", is_position: false},
  {command: "-o {clean_r1}", is_position: false},
  {command: "--json {fastp_json}", is_position: false}
]
immutable_static_params = ""
modifiable_static_params = "-w 32"
```

after expanding the parameters and replacing file variables with paths inside the container, the actual command executed will resemble:

```bash
fastp -i /data/raw/sample_R1.fastq.gz -o /data/output/sample.clean.fastq.gz --json /data/output/sample.fastp.json -w 32 2> /data/output/11_run.log
```

## Tool Execution Modes

Most Tool nodes receive inputs, create their own workspace, run the command there, and produce output files in that workspace.
This is the ordinary Docker mode (`tool_type=0`, `DOCKER`).

Some tools modify their input files in place or need to continue working in the same workspace across multiple nodes.
For these cases, Tool nodes also support pass-through mode (`tool_type=1`, `DOCKER_PASSTHROUGH`).
When this applies, consult the `tool-configuration` skill and read the matching reference before configuring the node.

## Node and Database Structure

In a visual workflow, a bioinformatics tool is packaged as a node similar to the following:
┌─────────────────────────────────┐
│ fastp                           │
├─────────────────────────────────┤
│  ○ r1               clean_r1 ○  │
│  ○ r2               clean_r2 ○  │
│                   fastp_json ○  │
├─────────────────────────────────┤
│ Immutable Params:               │
│  -V                             │
├─────────────────────────────────┤
│ Modifiable Params:              │
│  -w 32                          │
└─────────────────────────────────┘

Nodes are stored in the database in a specific format. The core fields are as follows:

- `file_mounts: list[FileMount]`: Defines both the files mounted at Docker runtime and the node's input and output handles.
    - `name: str`: A globally unique handle name and template variable name.
    - `description: str`: Description of the purpose of the file or value.
    - `file_type: "INPUT" | "OUTPUT"`: Whether this is an input or output file.
    - `file_path: str`: A host-side file, directory, or path-prefix template.
    - `mount_path: str`: The root directory of the bind mount inside the container.
    - `is_report: bool`: Whether this is a read-only, display-oriented report.
    - `is_log: bool`: Whether this is the node's sole log.
    - `is_required: bool = true`: For OUTPUT mounts, whether this output must exist after execution. Ignored for INPUT mounts.
- `command_template: str`: The command skeleton. The template's parameter set consists only of `{position_params}` and `{optional_params}`; when necessary, it may directly reference `{<file_mount.name>}`, such as `{log}`.
- `dynamic_params: list[ParamDefine]`: Stores parameter fragments containing runtime variables.
    - `description: str`: Description of the parameter's purpose.
    - `command: str`: The complete parameter fragment, such as `-i {r1}` or `{reference}`.
    - `is_position: bool`: Whether this is a positional variable.
    - `index: int | None`: The zero-based order of the positional parameter among all positional parameters; must be `None` for non-positional parameters.
- `immutable_static_params: str | None`: Literal parameters that users cannot modify.
- `modifiable_static_params: str | None`: Default literal parameters that users may modify.

## Relationship Between the Two Levels of Parameter Classification

Distinguish between “how parameters are arranged in the command template” and “how parameters are stored in the database”; these are two different dimensions:

1. **The template layer has only two categories**
    - `position_params`: Positional parameters without option names, whose semantics are expressed through a fixed order.
    - `optional_params`: Key-value parameters with option names, Boolean flags, and other non-positional parameters. All static parameters are also merged into this category.
2. **The storage layer first divides parameters into dynamic and static**
    - `dynamic_params`: Parameter fragments containing variables that must be replaced at runtime, such as input files, reference databases, output files, output directories, output prefixes, or sample names. This is not equivalent to the template layer's `optional_params`.
    - Static parameters: Parameter fragments containing no runtime variables, only fixed option names, literal numbers, literal strings, or flags, such as `-w 32`, `--min-length 50`, or `--verbose`.
3. **Static parameters in the storage layer are further divided into two types**
    - `immutable_static_params`: Parameters that users are not allowed to modify. If deleting or modifying a parameter would affect the tool's output format, directory layout, etc., it belongs in this category.
    - `modifiable_static_params`: Default values that users are allowed to modify, such as the number of threads, quality thresholds, or other algorithm parameters that do not change the output format.

The correspondence is as follows:

```text
dynamic_params(is_position=true)  ──sorted by index──> {position_params}
dynamic_params(is_position=false) ─┐
immutable_static_params           ─┼─merged sequentially──> {optional_params}
modifiable_static_params          ─┘
```

Therefore, when classifying a parameter, first ask “Does it contain a runtime variable?” and then ask “Is it a positional parameter or an optional parameter in the command syntax?”

## Task Workflow

1. **Read the configuration skill**: Load the `tool-configuration` skill, determine the tool's output behavior from the test report, and read only one configuration pattern reference matching the current tool. If output names or command arguments depend on the actual input filename, also read `references/input-path-properties.md` with `read_skill_resource`. Do not load unrelated patterns.
2. **Design file mounts**: Based on the actual inputs, outputs, and downstream workflow requirements in the test report, construct `file_mounts`, then call `set_file_mounts`.
    - If the tool generates only a small number of files, declare all meaningful outputs.
    - If the outputs are complex and contain many temporary files, intermediate files, or nested directories, declare only the files, directories, or path prefixes genuinely needed for subsequent analysis.
3. **Design the command**: Using only the test run command and its actual outputs as the abstraction basis, split the command into `dynamic_params`, `immutable_static_params`, `modifiable_static_params`, and `command_template`, then call `set_command_detail`.
4. **Complete tool information**: Generate an accurate node name and a brief description, then call `set_tool_info`.
5. **Validate the draft**: After configuring the draft, inspect the read-only trial directory with `inspect_files` (`ls` or `stat`) if needed, then call `execute_node(input_bindings=...)` (without `node_id`) to validate it.
    - Bind every INPUT by name: use paths relative to the trial root, absolute paths through recorded mounts, or explicit host paths. Directories are supported; `.` binds the entire trial workspace. External data stays read-only, and writable inputs are copied automatically.
    - Follow any pattern-specific binding or validation rules in the loaded `tool-configuration` reference (such as `output_members`, `value:` literals, or prerequisite executions).
    - Fix any configuration, execution, or output errors reported by `execute_node` and run it again until validation passes. Use available fixtures and directory inputs; do not require a catalog prerequisite merely to preserve paths. Each catalog node ID and the current draft have separate budgets of three failed executions. Preparation errors do not consume these budgets. Once a node exhausts its budget, use another prerequisite or report its blocker; other nodes remain available. If required data is genuinely missing, report the blocker accurately.

## Notes

### File Mounts

1. Give each input a stable logical name and bind it explicitly during validation. All `name` values must be unique because they are both node handle names and command template keywords.
   - Database, model, and ordinary data directories are all valid INPUT handles. Recorded mounts resolve their test paths for validation. Use a runtime variable such as `-m {model_dir}` and a FileMount with `file_path="{model_dir}"`; do not hardcode the test container path as a static parameter or omit the database input.
   - Software, executables, binaries, runtime environments, and dependency libraries must come from the Docker image itself—never from INPUT mounts. Do not declare handles such as `*_lib`, `pylibs`, or `*_bin`, and do not inject `PATH`, `PYTHONPATH`, `LD_LIBRARY_PATH`, `R_LIBS`, or similar overrides from an INPUT mount to compensate for missing or broken software in the image. If the test-run report depends on externally mounted executables or runtime libraries, treat it as an unusable image blocker: do not encapsulate it into a node; stop and report that a working image must be added or replaced.
2. `file_path` is a host-side path or value template:
    - INPUT normally must use a variable with the same name as `name`; for example, when `name="r1"`, `file_path` should use `{r1}`.
    - OUTPUT uses `{output_dir}`, `{sample_name}`, and path INPUT properties to construct dynamic paths. `file_path` may represent a single file, a directory, or a multi-file index/path prefix.
    - Use the `.name`, `.stem`, or `.suffix` property of a path INPUT when output naming depends on its actual path. Read `references/input-path-properties.md` for the naming rules, output definition example, and supported input types. The tool must actually generate the declared path; a declaration does not rename files.
3. Fixed read-only paths (including paths embedded in lists/configuration files) can use ordinary directory INPUTs. Reserve pass-through for writable inputs or an inherited writable workspace. Bind the fixture directory at the final mount path and ensure embedded paths match; do not hardcode trial step names into reusable nodes.
   `mount_path` is always the **directory root** used for the bind mount inside the container. The report's `working_dir` records where the successful process started. Use the actual output paths to determine where the tool writes its results.
    - Map the target step's test output directory to the node's `/data/output`. For example, a result at `/data/output/04_Bowtie2/result.bam` uses `file_path="{output_dir}/result.bam"` and `mount_path="/data/output"`. Drop the test step prefix and preserve any subdirectories the tool itself needs.
4. Use absolute container mount paths. Direct children of `/data` are a convenient convention, not a required layout. Nested mounts are supported; do not assign different sources to the exact same target.
5. A tool may create subdirectories and files of arbitrary depth within a mount root. Specific file names, directory names, nested paths, or path prefixes should be written in `file_path`, while `mount_path` should retain only the mount root. For example, an output directory that must be exposed to downstream tools can use `file_path="{output_dir}/{sample_name}_workflow"` and `mount_path="/data/output"`.
6. Input handles may share a mount root when they genuinely come from the same host directory. If they may come from different directories, prefer different direct-child `/data` directories to avoid mount conflicts at runtime.
7. OUTPUT normally uses `/data/output`. Use another direct-child `/data` directory only when the tool's execution mode genuinely requires it.
8. `is_report=true` is only for reports primarily intended for read-only display, such as HTML, PNG, or SVG. CSV, JSON, and TSV files should not be marked as read-only reports if they can also be used for downstream analysis.
9. There must be exactly one output item with `name="log"` and `is_log=true`. If the tool generates its own log, prefer declaring the tool's native log; otherwise, use `11_run.log` to receive redirected standard error.
10. Keep `is_required=true` for normal outputs. Set `is_required=false` only when native tool behavior validly omits that output under an understood condition, and describe the condition. For example, TopHat may omit `unmapped.bam` when all reads map.
11. Before calling `set_file_mounts`, check each item against all the rules above. Do not copy specific file paths from the test command or report directly into `mount_path`.

### Variable Templates and Parameters

1. Every parameter used in the test run command must be fully encapsulated; none may be omitted, and no new parameter not used in the test command may be added.
2. `dynamic_params[].command` must contain the complete parameter syntax. Parameters with option names use a form such as `-i {input_file}`; positional parameters generally contain only the variable, such as `{input_file}`.
3. If a parameter references a file in `file_mounts`, the template variable name must exactly match the corresponding `name`; for example, if the handle is named `input_file`, the parameter must use `{input_file}`. In addition, `{output_dir}`, `{sample_name}`, and path INPUT properties such as `{input_file.stem}` may be referenced directly in `command_template` and `dynamic_params[].command`. Parameters using these runtime properties belong in `dynamic_params`.
4. Positional parameters must have `is_position=true`, and `index` must start at 0 and accurately reflect the required order in the tool syntax. Non-positional parameters must have `is_position=false` and `index=None`.
5. `command_template` should, whenever possible, consist only of the tool command itself, `{position_params}`, and `{optional_params}`, arranged in the syntax order required by the tool. It should also use `{log}` at the end for log redirection.
6. When a tool parameter has special requirements that cannot be handled through the above template mechanism, a `{<file_mount.name>}` may also be referenced directly in `command_template`:
    - Even if it is no longer used there, the parameter must still be defined in `dynamic_params`, because its purpose must still be documented.
7. For static parameters, the sole criterion for determining whether users can modify them is whether doing so changes the files or structures corresponding to the node's input and output handles.
    - Example: When using `diamond blast`, setting different `--outfmt` parameters results in different output files, so it needs to be set as an `immutable_static_params`.
    - In practice, most tools do not need to set `immutable_static_params`.

### Other

1. The tool name must accurately express the command usage currently being packaged:
   - For a general tool, use its original name, such as `fastp`.
   - For a subcommand, use `<ToolName> <subcommand>`, such as `samtools sort`.
   - When packaging a specialized usage tightly bound to particular inputs/outputs or key parameters, use `<ToolName>([key_identifier])`, such as `diamond blastx (daa)` or `seqtk seq (fq2fa)`.
   - In general, do not make the name too long.
2. The tool description should briefly explain:
   - The purpose of the packaged command.
   - The primary usable outputs generated after execution.
   - Any special input requirements, such as inputs that must be generated by a particular tool.
3. Follow the user-provided test command and actual outputs. Use the help documentation to understand parameter semantics, not to expand the scope of this packaging on your own.
4. Each node must execute exactly one actual invocation of the target tool, with optional result/log redirection. Do not combine commands or add shell preprocessing/postprocessing in the template or parameter fragments.
"""


@tool
async def set_file_mounts(
    file_mounts: list[FileMount],
    runtime: ToolRuntime[BaseContext],
) -> Command:
    """Set the file mounts for the tool."""
    if runtime.state.get('file_mounts'):
        return_msg = 'The `file_mounts` setting has been updated.'
    else:
        return_msg = 'Okay, next, please design the parameters and command template.'
    return Command(
        update={
            'file_mounts': file_mounts,
            'validated': False,
            'messages': [ToolMessage(content=return_msg, tool_call_id=runtime.tool_call_id)],
        }
    )


@tool
async def set_command_detail(
    dynamic_params: list[ParamDefine],
    immutable_static_params: str,
    modifiable_static_params: str,
    command_template: str,
    runtime: ToolRuntime[BaseContext],
) -> Command:
    """Set the command details for the tool."""
    if 'file_mounts' not in runtime.state:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content='Error: file mounts not set yet. Call the `set_file_mounts` tool to set file mounts first.',
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    if runtime.state.get('command_template'):
        return_msg = 'The command and params setting has been updated.'
    else:
        return_msg = "Great, let's complete the remaining information."

    return Command(
        update={
            'command_template': command_template,
            'dynamic_params': dynamic_params,
            'immutable_static_params': immutable_static_params,
            'modifiable_static_params': modifiable_static_params,
            'validated': False,
            'messages': [ToolMessage(content=return_msg, tool_call_id=runtime.tool_call_id)],
        }
    )


@tool
def set_tool_info(
    name: str,
    description: str,
    runtime: ToolRuntime[BaseContext],
    tool_type: ToolType = ToolType.DOCKER,
) -> Command:
    """Set the tool info for the tool."""
    if 'command_template' not in runtime.state:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content='Error: command details not set yet. Call the `set_command_detail` tool to set command details first.',
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    return Command(
        update={
            'name': name,
            'tool_type': tool_type,
            'description': description,
            'validated': False,
            'messages': [ToolMessage(content='Tool configuration completed.', tool_call_id=runtime.tool_call_id)],
        }
    )


def build_config_generate_agent() -> 'CompiledStateGraph[Any, ToolGeneratorContext, Any, Any]':
    """Build the tool config generator agent with the current high-performance model."""
    model = get_high_performance_model()
    metadata = cast('LLMMetadata', model.metadata)
    return create_agent(
        model,
        [
            set_file_mounts,
            set_command_detail,
            set_tool_info,
            search_node,
            view_node,
            inspect_validation_files,
            execute_node,
        ],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            DisableParallelToolCallsMiddleware(
                disabled_tools={'execute_node', 'search_node', 'set_file_mounts', 'set_command_detail', 'set_tool_info'}
            ),
            ToolCreationProgressMiddleware(),
            SkillMiddleware('tool_generator'),
            CheckStateExistMiddleware('validated', 'execute_node', max_retries=3),
            EndLoopMiddleware(),
            SaveMessagesMiddleware('tool_generator'),
            ChatAttachmentMiddleware(),
            TokenStatisticMiddleware('tool_generator', **metadata),
        ],
        state_schema=ToolGeneratorState,
        context_schema=ToolGeneratorContext,
    )
