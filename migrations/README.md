# 项目工作流一次性迁移

适用旧版后端 `182079be` 的 PostgreSQL 默认表结构和约束名，表位于 `public`。全新安装直接用新版初始化流程。旧库必须在新版应用首次启动建表之前执行 [project_workflows.sql](./project_workflows.sql)，只能成功执行一次。

## 停机与执行

1. 先在旧版完成或取消所有运行，处理等待输入的智能体会话，停止 API、调度器、Celery worker 和离线评估写入。不要恢复旧版挂起的编辑任务。保留 Redis 队列中的其他业务数据。
2. 备份数据库、项目存储、Milvus 和检查点。确认磁盘能容纳每个项目的完整图副本和事务日志。建议先在备份还原库演练。脚本会独占相关表，等待锁超过 10 秒会失败。
3. 在后端仓库根目录执行以下命令。`PGURI` 使用指向目标库的 PostgreSQL 连接串，使用表所有者身份，需有建 schema 权限。核对第一条命令的输出后再继续。若运行账号与迁移账号不同，请按现有授权策略授予应用对三张新表的读写权限，限制归档访问。

```sh
psql -X "${PGURI:?请指定目标库}" -c 'SELECT current_database(), current_user, inet_server_addr(), version()'
pg_dump -Fc --dbname="$PGURI" --file=bioflow-before-project-workflows.dump
pg_restore --list bioflow-before-project-workflows.dump
psql -X -v ON_ERROR_STOP=1 --dbname="$PGURI" -f migrations/project_workflows.sql
```

4. 核对脚本末尾的项目副本、子图、脱离项目运行及仅归档数量。以下前两项应为零。最后一项列出无法匹配现存项目工作流的历史资源，需要按项目核对，不会自动删除。

```sql
SELECT count(*) FROM workflow_templates;
SELECT count(*) FROM workflow_runs r LEFT JOIN project_workflows p ON p.uid=r.workflow_uid
 WHERE r.workflow_uid IS NOT NULL AND (p.uid IS NULL OR p.project_id IS DISTINCT FROM r.project_id);
WITH producers AS (
 SELECT project_id, producer_workflow_uid FROM project_file_mappings
 UNION SELECT s.project_id, f.producer_workflow_uid FROM sample_files f JOIN samples s ON s.uid=f.sample_uid
)
SELECT * FROM producers x WHERE x.producer_workflow_uid IS NOT NULL AND NOT EXISTS
 (SELECT FROM project_workflows p WHERE p.project_id=x.project_id AND p.uid=x.producer_workflow_uid);
```

5. 同步部署前后端与 worker，重新加载浏览器，抽查两个项目、历史结果、智能体链接及导入分享。事务失败会回滚。若已提交后需要回退，停止新版写入，用备份恢复到独立空库并切回对应版本和配套存储。归档表只用于核查与找回数据，无法完整替代备份。

## 数据和外部依赖

- 每个旧关联产生一个新 UID。按 `workflow_archive.uid_map(project_id, old_uid, new_uid)` 查找。只有项目运行而无关联时也建立副本，初始禁用。保留旧启用状态和导入时间，缺失时间使用迁移时刻，版本从 1 开始。未关联且无项目运行的普通图保存在 `workflow_archive.workflows`，包括私有图。原关联表保存在同一 schema。如需找回，可由管理员核对原所有者后将名称、描述、执行范围、图通过项目创建接口导入。不要直接写入公共库。
- 所有旧普通工作流均不自动发布。旧子图按原 UID、所有者和可见性迁至 `subgraphs`，既有嵌入内容保持快照。新 AI 子图默认私有。分享会检查图、工具、常见路径与敏感字段，拒绝本地数据库和冻结路径，去掉嵌入子图来源 UID。代码、备注、文本内容及逻辑资源名仍可能含隐私，必须人工检查。导入后工具与样本、项目资源仍需在目标环境可用。
- 运行 UID、generation、父节点、快照及路径不变。无项目的运行保留快照，原非空引用记入 `workflow_archive.detached_runs`。迁移副本用旧 UID 作为项目内的 `storage_uid`，目录无需改名或移动。项目删除工作流会一并删除该工作流的已结束运行、动态标记和本地结果。
- 结构化工作流 UID 会按项目更新，包括智能体结果、事件及消息。自由文本、历史报告、外部书签、LangGraph 检查点、离线评估 SQLite 和已导出文件不改写，引用旧 UID 时用映射表查找。新建编辑会话，离线评估从新线程开始。
- 公共模板使用新的 Milvus 集合 `WorkflowTemplateCollection`，首次发布时创建。子图继续使用 `WorkflowCollection` 且仅检索 `wf_type == 0`。旧普通图向量不会进入模板搜索。旧集合仍可能含历史私有描述，请限制访问，备份后按 `wf_type == 1` 单独核对和清理。不要清空整个集合。SQL 不会连接向量服务。
