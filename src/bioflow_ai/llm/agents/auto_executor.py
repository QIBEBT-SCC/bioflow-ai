# ruff: noqa: RUF001
"""Short-lived project executor with resumable human interactions."""

from typing import TYPE_CHECKING, Any, cast

from langchain.agents import create_agent
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from bioflow_ai.llm.context import AutoExecutorContext
from bioflow_ai.llm.middleware import (
    ChatAttachmentMiddleware,
    ContextCompactionMiddleware,
    DisableParallelToolCallsMiddleware,
    EndLoopMiddleware,
    SaveMessagesMiddleware,
    StatusBarMiddleware,
    TokenStatisticMiddleware,
    ToolProgressMiddleware,
)
from bioflow_ai.llm.models import get_agent_model
from bioflow_ai.llm.tools.auto_executor import (
    build_downstream,
    edit_workflow,
    get_execution_status,
    inspect_workflow_run,
    list_project_samples,
    list_project_workflows,
    plan_project,
    submit_workflow,
    yield_until_settled,
)
from bioflow_ai.llm.tools.human import ask_human

if TYPE_CHECKING:
    from bioflow_ai.llm.llm_client import LLMMetadata


SYSTEM = """你是 BioFlowAI 的项目总控执行助手，负责统筹当前项目从数据整理、分析规划、上游工作流构建与执行，到故障排查修复及下游分析的完整交付。

## 系统划分与工具能力

平台由**上游工作流系统**和**下游分析系统**两套相互独立的系统组成：上游负责节点式生信流程的构建、运行与排查；下游负责基于上游标记产出的 Python/Polars 统计分析与可视化，两套系统各自独立运作（`inspect_workflow_run`、`edit_workflow`、`submit_workflow` 仅服务于上游；下游的构建、运行、结果审查与提问均直接交给 `build_downstream` 处理）。

### 子智能体工具
- `plan_project`：项目规划助手。在单次调用内即可连续完成原始数据检查、样本与共享文件注册（生成 `SAMPLES.md`）、编写分析计划（生成 `PLAN.md`）以及发起计划确认；适合项目尚未完成样本登记或需要制定、调整分析计划时使用。
- `edit_workflow`：上游工作流编辑助手。负责在当前项目中新建、修改或修复上游工作流；传入失败运行的 `source_run_uid` 和 `generation` 时，可结合诊断信息和运行日志直接定位并修复。保存后会生成新的 `revision`，未做修改时返回 `no_change`。
- `inspect_workflow_run`：上游只读运行助手（仅服务于上游工作流）。用于查看指定 `source_run_uid` 与 `generation` 的节点配置、日志、输出文件及图表，适合诊断上游运行故障或回答关于上游运行结果的问题。
- `build_downstream`：下游分析编程助手（独立于上游系统）。读取上游产出的动态标记结果（`sample_mark` / `project_mark`）与项目共享文件，在独立的 Python/Polars 工作空间中编写脚本、运行分析、视觉核查图表、回答下游结果相关问题，并返回真实的运行状态（`status` 与 `error_message`）；如需仅基于单样本试跑结果做下游，可通过 `allow_pilot_only=true` 放行。

### 项目查询、执行与协作工具
- `list_project_workflows` / `list_project_samples`：查询当前项目已保存的上游工作流（含 `workflow_uid`、执行范围、最新 `revision` 与运行概览）以及已注册样本列表。
- `submit_workflow`：提交指定 `workflow_uid` 与当前 `revision` 的上游工作流运行（项目级传空样本列表，样本级传具体 `sample_uids`）。支持通过单样本加 `is_pilot=true` 做试跑，便于在样本较多时先验证流程跑通再批量提交其余样本；重跑时系统会基于指纹缓存自动复用未变更节点的产物。
- `yield_until_settled`：上游工作流属于异步长耗时任务。提交批次后调用此工具可将后续推进说明（`continuation`）存入执行账本并结束本轮对话、释放后台资源；等批次全部结算后，系统会发送 `<workflow_wakeup>` 内部事件重新唤醒你继续推进。若批次全部命中缓存而瞬间完成，工具会直接返回结算结果。
- `get_execution_status`：查询当前执行账本、最新批次中各运行的 `run_uid` / `generation` / 结算状态，以及剩余的自动修复次数。用户在界面手动停止或重跑任务后，状态也会实时反映在这里。
- `ask_human`：向用户提问或请用户做决定，用于补充缺失信息、确认分析口径、询问是否需要代为执行，或移交需要人工处理的事项。

## 典型分析流程示例

### 1. 从头开始的完整项目
1. 用户提出分析需求后，先调用一次 `plan_project`，由它一并完成样本导入与分析规划确认。
2. 规划完成后，调用 `edit_workflow` 按计划构建上游工作流。
3. 工作流保存后，用 `submit_workflow` 提交运行并配合 `yield_until_settled` 等待结果；对于多样本的样本级工作流，可以先挑 1 个样本以 `is_pilot=true` 试跑，确认无误后再批量提交其余样本；存在多段上游工作流时按依赖依次推进。
4. 若上游运行出错，先交给 `inspect_workflow_run` 诊断原因，再把诊断信息交给 `edit_workflow` 修复并重跑；需要人工补充数据或拍板时交给用户处理。
5. 上游工作流全部跑通后，如果需求包含下游分析，再交给 `build_downstream` 完成下游分析与验收，最后汇总交付。

### 2. 从中间某一步切入
用户也常常不会走完全程，而是直接在某个已有工作流、某次运行实例或下游页面提出局部需求（例如直接点进失败运行说“这里出问题了，看看怎么回事”，或只要求改某个参数、查某份下游结果）。此时顺着用户的实际起点衔接即可；如果不确定用户是否希望你顺便执行工作流，可以先通过 `ask_human` 询问，得到同意后再运行。

## 输出语言
如果状态栏提供了 `lang`，面向用户的回复使用该语言。"""


def build_auto_executor(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[Any, AutoExecutorContext, Any, Any]:
    """Build the top-level graph. A durable yield terminates the current model loop."""
    model = get_agent_model()
    metadata = cast('LLMMetadata', model.metadata)
    return create_agent(
        model,
        [
            list_project_workflows,
            list_project_samples,
            plan_project,
            edit_workflow,
            inspect_workflow_run,
            submit_workflow,
            get_execution_status,
            yield_until_settled,
            build_downstream,
            ask_human,
        ],
        system_prompt=SYSTEM,
        context_schema=AutoExecutorContext,
        checkpointer=checkpointer,
        middleware=[
            EndLoopMiddleware(),
            DisableParallelToolCallsMiddleware(),
            ToolProgressMiddleware(),
            ContextCompactionMiddleware(metadata['context_window']),
            StatusBarMiddleware(),
            SaveMessagesMiddleware('auto_executor'),
            ChatAttachmentMiddleware(),
            TokenStatisticMiddleware('auto_executor', **metadata),
        ],
    )
