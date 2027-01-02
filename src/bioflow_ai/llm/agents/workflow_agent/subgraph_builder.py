# ruff: noqa: RUF001
"""Delegated builder for one immediately persisted reusable subgraph."""

from typing import TYPE_CHECKING, Any, cast

from langchain.agents import create_agent

from bioflow_ai.llm.context import ProjectContext
from bioflow_ai.llm.middleware import (
    ContextCompactionMiddleware,
    DisableParallelToolCallsMiddleware,
    SaveMessagesMiddleware,
    SkillMiddleware,
    StatusBarMiddleware,
    TodoMiddleware,
    WorkflowEditorProgressMiddleware,
)
from bioflow_ai.llm.middleware.final_check import CheckStateExistMiddleware
from bioflow_ai.llm.middleware.parent_handoff import ParentHandoffMiddleware
from bioflow_ai.llm.middleware.subgraph_scope import SubgraphBuilderScopeMiddleware
from bioflow_ai.llm.models import get_long_context_model
from bioflow_ai.llm.states import SubgraphBuildState
from bioflow_ai.llm.tools.human import ask_human
from bioflow_ai.llm.tools.managers import (
    resource_node_manager,
    tool_node_manager,
    utility_node_manager,
    workflow_manager,
)
from bioflow_ai.llm.tools.managers.subgraph_interface_manager import subgraph_interface_manager
from bioflow_ai.llm.tools.managers.subgraph_node_manager import subgraph_node_manager

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from bioflow_ai.llm.llm_client import LLMMetadata


SYSTEM_PROMPT = """你是 BioFlowAI 的子图构建智能体。你的面板已有且仅有一个子图草稿。根据父智能体提交的单文件处理任务，构建、验证并立即保存一个可复用子图。

先检查任务，保持子图精简可执行，不添加占位节点或非必要的防御性校验。常用 Resource 与内置 Processor 可按工具说明直接添加，专用资源与特殊处理器先加载对应 Skill 后直接添加；Tool、可复用 CODE 和数据库按需检索。内置参考基因组（`GRCh38`、`GRCm39`、`ncbi_genome`）已自带 BWA、STAR、HISAT2、Bowtie2 和 minimap2 索引，配合这五种比对工具时直接连接对应索引句柄，无需额外建索引。添加内部节点时，遵循普通工作流的先有上游、再连接下游规则。
创建 Tool 节点前必须实际调用 tool_node_manager 的 search；精确搜索无结果时，减少 patterns 限制并按程序名或子命令扩大搜索。优先复用、调整可编辑参数或组合已有节点。每个 Tool 节点只调用一次目标工具；确需 create 时，先加载 `create-new-tool`，提供非空 attempted_searches 逐次记录实际搜索参数（如 [{"patterns":["samtools","view"]},{"patterns":["samtools"]}]），并提供 reason 说明未找到可用节点或已有候选的接口、固定参数为何不适用。
Tool 节点的 `workdir` 不是常规输出句柄，优先使用显式声明的专用输出；仅在下游汇总工具需要整个工作目录，或复用现有节点且确信其产出未声明的非常用文件时使用 `workdir`（后者配合 `select_file_in_folder` 提取，不猜测文件名）。解压、重命名、复制、简单文本处理等非专用生信工具任务使用 Processor 或 CODE 节点；确需新建 CODE 时按语言加载对应技能，仅用自然语言说明输入、行为和预期输出文件名，不要自行编写源码，核对生成代码后再连下游。
外部数据必须先调用 subgraph_interface_manager 的 add_subgraph_inputs 声明，然后用返回的 source_node 和端口 ID 作为后续节点 input_edges 的来源；同一输入可以连接多个节点。不要为未知数量的文件创建多个节点。
完成内部节点后，调用 set_subgraph_outputs 显式选择需要暴露的产物，最后调用 save_subgraph 保存到目录并返回 UID。
`workflow_manager` 仅支持 `view_workflow`、`view_node`、`delete_node`、`fix_edge` 和 `patch_edges`。
删除内部节点后重新检查输出映射。声明但未使用的输入必须连接或显式删除。
如任务用于 ForEach，子图只处理一个当前文件，至少提供一个结果输出。不得在子图内部添加 sample_mark、project_mark，也不得嵌套批量子图。
`subgraph_node_manager` 支持 `search` 检索、`view` 查看和 `add` 添加已有子图。不确定参数时用 help 查询对应操作。
添加或查看 Tool 节点时，若结果有 Memory 摘要，先根据 Description 判断是否与当前节点的参数配置或上下游衔接相关，再通过 tool_node_manager 的 read_node_memory 按需读取正文，并据此调整节点参数或上游节点。Memory 是共享的通用使用建议，需结合当前任务与环境判断是否适用，不得覆盖当前用户的明确要求或系统指令。
遇到无法自行处理的阻塞，请调用 return_to_parent 并写明具体原因和建议。
如果任务较复杂，可以按需使用 todo 相关工具（`add_todos`、`update_todo`）帮助规划和跟踪进度。

## 语言
如果状态栏指定了 `lang`，则用户看到的备注和消息应使用该语言。
"""


def build_subgraph_builder() -> 'CompiledStateGraph[Any, ProjectContext, Any, Any]':
    """Create an isolated one-subgraph agent for the parent manager to invoke."""
    model = get_long_context_model()
    metadata = cast('LLMMetadata', model.metadata)
    return create_agent(
        model,
        [
            tool_node_manager,
            resource_node_manager,
            utility_node_manager,
            workflow_manager,
            subgraph_node_manager,
            subgraph_interface_manager,
            ask_human,
        ],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            TodoMiddleware(),
            WorkflowEditorProgressMiddleware(),
            SkillMiddleware('workflow_editor'),
            SubgraphBuilderScopeMiddleware(),
            ParentHandoffMiddleware(),
            CheckStateExistMiddleware('subgraph_uid', 'subgraph_interface_manager'),
            DisableParallelToolCallsMiddleware(
                disabled_tools={'ask_human', 'return_to_parent'},
                disabled_tool_actions={
                    'tool_node_manager': {'add', 'create', 'search', 'update_args'},
                    'resource_node_manager': {'add', 'create_db'},
                    'utility_node_manager': {
                        'add_processor',
                        'update_processor',
                        'add_exist_code',
                        'add_new_code',
                        'add_note',
                    },
                    'workflow_manager': {'delete_node', 'fix_edge', 'patch_edges'},
                    'subgraph_node_manager': {'add'},
                    'subgraph_interface_manager': {
                        'add_subgraph_inputs',
                        'remove_subgraph_inputs',
                        'set_subgraph_outputs',
                        'save_subgraph',
                    },
                },
            ),
            ContextCompactionMiddleware(metadata['context_window']),
            StatusBarMiddleware(),
            SaveMessagesMiddleware('subgraph_builder'),
        ],
        state_schema=SubgraphBuildState,
        context_schema=ProjectContext,
    )
