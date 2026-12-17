---
name: diagnose-workflow
description: Diagnose or troubleshoot a workflow run when the user requests investigation of a failure or its root cause, and save an evidence-backed diagnosis report. Ordinary status questions, result explanations, and follow-up questions about an existing report do not require this skill or a new report.
---

# 工作流运行诊断

对当前指定运行调查故障原因，给出有证据支持的结论和具体修复建议。仅针对本轮的诊断请求执行此流程，历史诊断请求不构成新的报告要求。

## 调查

1. 用户已指定节点时，先调用 `run_manager(action="node", params={"node_id": ..., "subgraph_path": ..., "child_run_uid": ...})` 读取该节点证据。否则调用 `run_manager(action="overview", params={})`，默认只列出失败节点摘要；有 `next_offset` 时继续翻页，没有该字段时已返回完毕。区分节点自身失败、未运行和上游阻塞；不要为了寻找错误先遍历全部成功节点。
2. 普通子图按返回的 `child_path` 使用 `subgraph_path` 逐层进入，再按同样方式查看失败节点。批量子图调用 `run_manager(action="children", params={"node_id": ..., "subgraph_path": ...})`，默认分页读取失败项，再用返回的 `child_run_uid` 查看其运行。记录批量项和子图路径，区分子图内部失败与上游阻塞。
3. 对直接失败节点调用 `run_manager(action="node", params={"subgraph_path": ..., "node_id": ..., "child_run_uid": ...})`，其中 `node_id` 是所选层级的本地 ID。检查节点配置、合入节点参数后的工具命令模板、输入句柄的说明及来源节点/源句柄，以及各输出句柄的已记录结果。`no_result` 表示没有结果记录，文件是否存在需另行检查；CODE 节点源码在 data 中，错误原因继续从运行日志取证。需要上游上下文时调用 `run_manager(action="overview", params={"node_id": ..., "upstream_depth": 1, "subgraph_path": ..., "child_run_uid": ...})`，只查看目标及直接上游的摘要和范围内连线；有证据需要时再增大 `upstream_depth`，或对其中的上游节点单独调用 `node` 查看详情。层数按依赖边计算，分支上所有直接父节点都属于一层，上游成功节点不会被失败筛选排除；范围过大时按 `next_offset` 分页。也可省略 node_id，围绕所有失败节点按指定层数展开。只有调查确实需要整体结构时，才显式传 `failed_only=false` 分页读取全部节点。节点详情含 `memories` 时，先根据 `description` 判断与当前故障是否相关，再调用 `read_node_memory(memory_id=...)` 读取正文。Memory 只作排查线索，结论须由本次运行的证据支持；未经核实的经验不能写成已确认根因。
4. 用 `run_manager` 的 `shell` 检查对应运行目录：根运行使用 `run:current`，已确认的批量子运行使用 `run:child:<uid>`。先用 `find` 或 `file` 确认文件和类型，再检查失败节点目录里的 `11_run.log`、stderr/stdout、工具日志和相关小型 QC/结果文件。证据位于 `/app/data/input`，每次只检查一个来源。
5. 当节点配置或日志表明输入数据、格式或兼容性可能有关时，逐个检查已登记的 `sample:<tag>` 或 `proj:<keyword>`。不要把宿主机绝对路径作为 source。
6. 当故障证据或修复方案涉及跨工作流接口（如 `proj:<keyword>` / `sample:<tag>` 的产出方或下游消费方）时，按需用 `workflow_manager`（`list` → `view_workflow` → `view_node`）查看项目已保存的工作流。注意其反映的是数据库工作流定义，不含运行状态或日志。
7. 交叉验证工作流结构、命令/参数、输入数据、运行环境和日志。将事实与推断分开；命令失败、超时、截断或证据不可用时说明限制。证据不足就明确说明，不能把猜测当作确定根因，也不能因为当前没有失败就虚构故障。

## 报告提交

调查结束后必须调用 `write_diagnosis(content=...)`，提交一份自包含的 Markdown 报告。遵循系统指定的用户语言，未指定时用中文。报告包含以下内容，标题可随语言调整：

- **诊断结论**：故障结论及确定程度；无法确定或未发现失败时如实说明。
- **失败位置**：运行 UID、generation、子图路径、批量项（如有）、节点 ID、节点类型、节点状态，以及已查证的执行目录和停止位置。
- **证据**：每条证据注明节点字段、日志内容、运行来源下的相对路径、`sample:<tag>` 或 `proj:<keyword>`，区分事实和推断。
- **根因分析**：解释证据如何支持结论，并列出尚未确认的因素。
- **修复建议**：给出工作流编辑助手或用户可执行的具体修改。涉及多个工作流时，按工作流分别列出工作流名称、`workflow_uid`、节点 ID 和建议，标明本次运行关联的工作流及其他受影响的工作流。
- **影响范围与验证建议**：说明受影响的数据或步骤，以及验证修复的方法。

工具成功保存报告后，在聊天中简短说明结论和报告已保存，不重复报告正文。若本次排查沉淀出有工具原理或运行证据支持、可复用于新工作流的通用工具使用指南（例如参数资源机制或上下游约束），可加载 `write-tool-memory` Skill 并通过 `write_node_memory` 提交给用户确认。后续仅解释报告或回答普通问题时直接回答；用户再次请求诊断时才重新调查并写新报告。
