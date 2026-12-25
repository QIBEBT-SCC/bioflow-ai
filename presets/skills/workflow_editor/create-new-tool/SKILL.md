---
name: create-new-tool
description: "检索后仍找不到可复用的 Tool 接口时，准备创建请求、验证检索依据并处理创建失败。"
---

# Is It Necessary to Create a New Tool Node?

## Search before requesting creation

Before calling `tool_node_manager(action="create")`, search the catalog for the current operation with
`action="search"`. Its `patterns` are case-insensitive regular expressions over complete commands, and every pattern
must match. If a restrictive search finds nothing, remove optional flags or other restrictions and search by program
name or subcommand. Review the candidates for reusable interfaces and editable parameters before creating a node.

Every creation request must include these two required parameters alongside `name` and `request`:

- `attempted_searches`: A non-empty list of the actual search parameters already executed for this operation.
  Preserve each combination separately, for example:
  `[{"patterns": ["samtools", "view"]}, {"patterns": ["samtools"]}]`.
  Do not list planned searches or unrelated searches from another operation.
- `reason`: Explain whether no suitable node was found, or which existing candidates cannot be reused and why.
  Describe the incompatible input/output handles or fixed parameters, and why changing editable parameters or
  composing existing nodes cannot satisfy the requirement.

Search first, then retry with the actual search records and a concrete justification.

If the choice between parameter changes, composition and creating a distinct interface is unclear, read `references/reuse-examples.md` with `read_skill_resource(skill_name="create-new-tool", resource_path="references/reuse-examples.md")`.

# Principles for Creating a New Tool Node

## 1. Clearly describe the node’s inputs, operation, and outputs

The creation request should specify:

- Which tool will be used and what specific operation it will perform;
- The inputs expected by the node, along with their semantics and approximate types, such as sequence files, alignment files, reference databases, or directories;
- Which results the node is expected to produce for use by downstream nodes, along with the approximate semantics and types of the corresponding output handles.

There is no need to guess unconfirmed command-line parameters, subcommands, exact filenames, or other implementation details. The focus is on ensuring that the generated node has input and output handles that can connect to existing upstream outputs and pass the required results to downstream nodes. The description should be specific enough to express the workflow’s connection requirements, but should not mislead the node-generation process with unverified details.

## 2. One Tool Invocation per Node

Each Tool node must encapsulate exactly one actual invocation of the target tool, with optional result and log
redirection. Do not combine commands with separators, pipelines, subshells, or command substitutions, or hide extra
tool calls in parameter fragments. Data copying, preprocessing, postprocessing, and repeated calls to the same tool
must be separate workflow steps.

If a requirement contains multiple steps, split it into separate nodes and pass results through their connections.
Search for or create each missing Tool invocation separately; use a Bash node for simple glue or text processing.

## Creation results

- On success, check the returned handles and call `add` with the returned catalog ID to insert the tool on the active panel. Creation alone only registers the reusable tool.
- If a new catalog match is returned during the search recheck, inspect it before requesting creation again.
- If the response includes `<handoff_context>`, no tool was created. Use the reported findings to revise the request, split a compound operation or evaluate compatible alternatives. Preserve explicit user choices. Do not resubmit the same failed request without addressing its cause.
- If creation stops because no usable container image exists or the selected image lacks required tools/runtime dependencies, do not ask tool creation to mount external executables or libraries; either switch to an available alternative that preserves the user's intent, or use `ask_human` to ask the user to add or replace the image.
- If creation requires an unavailable external database or model that cannot be simulated, use the resource manager's `search_db` and, if needed, `create_db` with the built-in confirmation flow. Retry only once the required resource is available.
- If the choice affects the user's intended method or results, explain the constraint and use `ask_human`. A request to stop does not authorize submitting unfinished workflows. Follow the editor's finalization rules.
