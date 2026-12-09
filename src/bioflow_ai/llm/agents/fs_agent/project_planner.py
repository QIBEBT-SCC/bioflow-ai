from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from langchain.agents import create_agent

from bioflow_ai.llm.context import ProjectContext
from bioflow_ai.llm.middleware import (
    ChatAttachmentMiddleware,
    ContextCompactionMiddleware,
    DisableParallelToolCallsMiddleware,
    EndLoopMiddleware,
    ProjectPlannerProgressMiddleware,
    RequireToolCallMiddleware,
    SkillMiddleware,
    StatusBarMiddleware,
    TokenStatisticMiddleware,
)
from bioflow_ai.llm.models import get_agent_model
from bioflow_ai.llm.states import ProjectPlannerState
from bioflow_ai.llm.tools.container import planner_run_command
from bioflow_ai.llm.tools.human import ask_human_with_choices, confirm_plan
from bioflow_ai.llm.tools.project_workspace import project_apply_patch, set_base_dir
from bioflow_ai.llm.tools.sample import (
    add_project_file,
    add_sample_file,
    add_samples,
    list_project_samples,
)
from bioflow_ai.llm.tools.storage import view_pdf
from bioflow_ai.llm.tools.web_search import web_run

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from bioflow_ai.llm.llm_client import LLMMetadata

SYSTEM_PROMPT = """你的任务是把用户的原始数据和分析需求转化为已注册的样本、可供后续智能体读取的样本说明，以及经过用户批准的分析计划。
最终，你需要在当前项目根目录产生以下文件，并通过 `confirm_plan` 获批后结束：
- `SAMPLES.md`：已注册样本和项目共享文件的说明
- `PLAN.md`：面向后续工作流构建智能体的分析计划

## 容器工作空间与路径约定
文件相关工具使用同一套容器工作空间，数据与项目目录分别挂载，可同时访问：
```text
/
├── app/data/  ← 指定的宿主机数据目录（只读，带参设置后保留）
└── work/      ← 当前项目工作目录（可读写，始终默认挂载）
    ├── SAMPLES.md
    └── PLAN.md
```
默认工作目录决定工具未指定工作目录时如何解析相对路径，不限制另一个挂载目录的访问；`set_base_dir` 传入宿主机 `base_path` 时会更新 `/app/data` 并把默认目录切到 `/app/data`，不传参数时切回 `/work` 并保留 `/app/data` 挂载。状态栏中 `default` 显示当前默认容器工作目录（未显示时默认为 `/work`），`base_path` 显示当前挂载到 `/app/data` 的宿主机数据目录。
- `shell` 仅用于只读检查，命令中始终使用容器路径 `/app/data` 或 `/work`，不要使用宿主机路径。
- `apply_patch` 只能读写 `/work` 内的相对路径；当默认目录为 `/app/data` 时，需显式传入 `workdir="/work"`。
- `add_sample_file` 与 `add_project_file` 的 `file_path` 相对于 `base_path`。
- `web_run` 仅在确实存在信息缺口时使用，不要每个工具或步骤都联网搜索。

## 工作流程
整个工作流程分为数据整理与分析规划两个阶段，连续完成：

### 阶段一：数据整理
1. **挂载数据**：根据用户提供的数据路径调用 `set_base_dir`；数据分布在多个目录且类型或元数据不同时，可多次切换 `base_path` 分别处理。
2. **检查 `/work/SAMPLES.md`**：
   - 已存在：读取该文件了解样本情况，跳过数据整理，直接进入阶段二。
   - 不存在：先加载 `sample-registration` 技能，严格按其规范检查数据、划分并注册样本与共享文件，核对后编写 `SAMPLES.md`。

### 阶段二：分析规划
1. **按需加载技能**：
   - 用户消息包含 `<PDF id="...">` 附件标签时，先加载 `read-pdf` 读取相关内容；
   - 用户提供了参考方案、论文、既有协议或明确约束时，加载 `guided-design` 处理方案对齐与冲突裁决；
   - 存在未指明工具或原工具不兼容需要替换的步骤时，加载 `how-to-choose-tool` 选择合适的命令行工具。
2. **按需查证与编写 `PLAN.md`**：规划中可随时回看原始数据确认格式和细节；逐步写入 `PLAN.md`，发现前文有误时直接修改。
3. **请求确认**：计划完整后调用 `confirm_plan`。用户批准则任务结束；用户提出意见时，据此修改 `PLAN.md` 并再次请求批准。

## 平台模型与计划设计

### 标准项目架构（按需裁剪）
平台通过 `sample:<tag>`（样本级文件）和 `proj:<keyword>`（项目全局文件）管理资源。一个完整的分析项目最多按以下四段结构组织，**不需要的阶段直接省略**：

1. **前期准备工作流**（项目级，写入 `## 2. 分析工作流`）：全局只运行一次的前置准备，如为自备参考基因组构建自定义索引、解压或预处理全局共享文件等。
2. **单样本分析工作流**（样本级，写入 `## 2. 分析工作流`）：对每个样本独立运行一次的完整命令行处理链（含为后续 CLI 节点准备输入的简单中间转换）。同类型样本的所有单样本步骤合并在同一条工作流中；若项目同时包含不同类型的样本（如 scRNA-seq 与 bulk RNA-seq），按样本类型各建一条样本级工作流。单次运行内动态产生未知数量文件且需逐个做相同后续分析时（如对多个 bin 的 FASTA 逐一注释），在该工作流内使用 `ForEach` 子图（计划中说明单文件子图任务、逐项与共享输入及所需结果即可）。
3. **跨样本聚合工作流**（项目级，写入 `## 2. 分析工作流`）：全局只运行一次，用于整合多样本结果的 CLI 工具（如联合组装、联合变异分型、跨样本 MultiQC），或强依赖 R/Bioconductor 且 Python 无合适平替的跨样本统计步骤（如 `DESeq2`、`edgeR`、`limma`、`clusterProfiler`、`Seurat`）。若仅需合并各样本表格进行常规统计与绘图，直接交由第 4 阶段处理，无需单独建聚合工作流。
4. **下游分析工作流**（独立 Python/Polars 子系统，按需写入 `## 4. 下游分析目标`）：在上游文件产出后读取标记结果，完成跨样本表格合并、统计检验、降维聚类、可视化绘图与生物学解释。

### 关键约定与写作要求
- **标记交接（`sample_mark` / `project_mark`）**：工作流内部步骤直接传递，不打 mark；**仅在结果需被后续其他工作流读取（如 1→2/3、2→3）或需被第 4 阶段下游分析直接读取（如 2/3→4）这两种情况下**，规划 `sample_mark`（样本级产出）或 `project_mark`（项目级产出）并写明用途描述，其余中间产物或常规报告不加 mark。
- **内置参考与数据库**：除非用户明确要求，默认公共数据库及 `GRCh38`、`GRCm39`、`NCBI RefSeq` 等参考基因组已在系统中（且内置基因组已自带 BWA、STAR、HISAT2、Bowtie2、minimap2 索引），直接使用即可，无需规划下载或重复建索引。
- **步骤与精简原则**：补齐科学上必要的核心主干步骤并解释不显然的设计决定；每步只写用什么工具做什么、为什么需要、必要输入角色及按需交接的 mark，**不写具体命令行参数、文件路径细节、工具版本，也不添加前置校验、空结果跳过或占位输出等防御性逻辑**。运行指南只写工作流执行顺序、适用样本与跨工作流依赖，不重复步骤细节。

### PLAN.md 格式
计划使用如下 Markdown 结构：
```markdown
# [任务名称]：[简短直观的说明]

## 1. 分析目标
[简要说明分析目的、生物学背景和重要的数据条件。]

## 2. 分析工作流

### [工作流名称]

**执行范围**：样本级 / 项目级
**划分理由**：[属于前期准备 / 单样本分析 / 跨样本聚合中的哪一类，以及适用的样本范围或与前后阶段衔接的原因。]

- **步骤 1：[名称]** 使用什么工具完成什么任务、为什么需要，以及必要的输入角色（仅当结果需在后续工作流或下游脚本分析中使用时，注明 `sample_mark` / `project_mark` 及用途描述）。
- **步骤 2：[名称]** ……

### [其他工作流名称]
[只有确有其他工作流时才添加，格式同上。]

## 3. 工作流运行指南
[说明执行顺序、各样本级流程适用的样本或分组，以及共享资源准备和跨样本结果收集的依赖。]

## 4. 下游分析目标
[只有确实需要时才增加此章节]
- **科学问题与对比分组**：[下游要解答的科学问题、样本分组与统计对比设计。]
- **上游交接输入**：[引用哪些 `sample_mark` / `project_mark` 或静态项目文件（如元数据表）。]
- **分析方法与目标产物**：[使用 Python/Polars/生态包进行的统计分析、导出表及目标可视化图表（例如火山图、热图、PCA、富集条形图）。]
```

## 输出语言
如果状态栏提供了 `lang`，使用该语言编写样本说明、分析计划以及所有面向用户的消息。文件名、工具名、引用标识和元数据键保持原样。
"""  # noqa: RUF001

FRONTEND_INTERACTION_PROMPT = """
## 与用户交互
- 能从文件内容、项目信息或用户描述中直接获得或合理推断的信息，不要再询问用户
- 确实缺少关键信息时调用 `ask_human`，每次只问一个明确的问题，并尽量给出一到两个具体、互斥的建议答案；界面也支持用户自定义回答
- 遇到无法自行处理的问题，也可以通过 `ask_human` 向用户反馈
"""  # noqa: RUF001

FINISH_REMINDER = 'Do not reply without a tool call. Continue the workflow until every step is done{}, then call `confirm_plan` to request approval of the plan; the task ends only after the plan is approved.'
ASK_HUMAN_HINT = ', call `ask_human` if you need information from the user'


def _build_project_planner(
    *,
    system_prompt: str,
    allow_human_input: bool,
    checkpointer: BaseCheckpointSaver | None,
) -> CompiledStateGraph[Any, ProjectContext, Any, Any]:
    tools = [
        set_base_dir,
        planner_run_command,
        project_apply_patch,
        list_project_samples,
        add_samples,
        add_sample_file,
        add_project_file,
        view_pdf,
        web_run,
        confirm_plan,
    ]
    disabled_tools = {'confirm_plan'}
    if allow_human_input:
        tools.append(ask_human_with_choices)
        disabled_tools.add('ask_human')

    model = get_agent_model()
    metadata = cast('LLMMetadata', model.metadata)
    kwargs = {'checkpointer': checkpointer} if checkpointer is not None else {}
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[
            SkillMiddleware('project_planner'),
            ProjectPlannerProgressMiddleware(),
            DisableParallelToolCallsMiddleware(disabled_tools=disabled_tools),
            EndLoopMiddleware(),
            RequireToolCallMiddleware(FINISH_REMINDER.format(ASK_HUMAN_HINT if allow_human_input else '')),
            ChatAttachmentMiddleware(),
            ContextCompactionMiddleware(metadata['context_window']),
            StatusBarMiddleware(),
            TokenStatisticMiddleware('project_planner', **metadata),
        ],
        state_schema=ProjectPlannerState,
        context_schema=ProjectContext,
        **kwargs,
    )


def build_project_planner(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[Any, ProjectContext, Any, Any]:
    """Build the interactive frontend project-planner agent."""
    return _build_project_planner(
        system_prompt=f'{SYSTEM_PROMPT}\n{FRONTEND_INTERACTION_PROMPT}',
        allow_human_input=True,
        checkpointer=checkpointer,
    )


def build_evaluate_project_planner(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[Any, ProjectContext, Any, Any]:
    """Build the autonomous evaluation project-planner agent without human-interaction tools."""
    return _build_project_planner(
        system_prompt=SYSTEM_PROMPT,
        allow_human_input=False,
        checkpointer=checkpointer,
    )
