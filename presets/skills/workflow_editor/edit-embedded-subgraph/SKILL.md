---
name: edit-embedded-subgraph
description: 修改已有普通子图或 ForEach 节点内部的节点、连线与端口映射。新建或添加可复用子图时使用 subgraph_node_manager。
---

# 编辑嵌入子图

`subgraph_node_manager` 编辑当前工作流里的嵌入副本。保留端口的 ID、名称和数量，避免破坏父图连线。它不会同步修改可复用子图源或其他实例。

1. 用 `view_workflow`、`view_node` 核对子图节点及父图中的连接，再调用 `subgraph_node_manager(action="load", params={"node_id": "..."})`。嵌套时逐层进入。只在主面板换算打开工作流时给出的 ID 映射，进入子图后以该层实际 ID 为准。
2. 进入后，节点管理器操作当前子图面板。用 `subgraph_node_manager(action="view_interface", params={})` 查看端口。外部输入在面板中由虚拟节点 `@subgraph_inputs` 提供，来源句柄是对应的输入端口 ID。用 `fix_edge` 调整连接，保留仍需使用的边和输入端口，不删除虚拟节点。
3. 替换输出来源时先准备新来源，再用 `subgraph_node_manager(action="set_output", params={"port_id": "...", "source_node": "...", "source_handle": "..."})` 把原输出端口指向新的内部输出。检查旧来源是否还有其他消费者，再决定是否删除。
4. 用 `subgraph_node_manager(action="save", params={})` 将本层写回上一级工作流，或用 `cancel` 放弃本层修改。若校验失败，仍停留在当前层，按反馈修正。逐层返回主面板并复核连线后，才可切换工作流或统一提交数据库。
