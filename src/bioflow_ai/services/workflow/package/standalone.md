# {name}

需要 uv、Python 3.12+ 和本机 Docker 或 Podman。请先审阅 bundle/code、工具命令和镜像。
工程包含定义，不包含输入数据、镜像层或数据库。首次拉取镜像和安装依赖可能需要联网。

```sh
uv sync
cp samples.example.tsv samples.tsv
cp resources.example.yaml resources.yaml
# 填写两个文件后
uv run python run.py --dry-run
uv run python run.py --samples samples.tsv --resources resources.yaml --output results --runtime auto
```

- samples.tsv 使用制表符分隔，每个样本一行。sample_name 必须唯一且可作目录名。
  文件列填写本地路径，元数据列填写原文。同名时元数据列使用 `metadata:<键>`。
  外部样本集合列可留空，但至少一个样本须提供文件或非空目录。
- resources.yaml 中 project_files 和 databases 分别按项目键和数据库 resource_ref 填写路径。
  数据库对应关系见 bundle/dependencies/resources.json。相对路径以各自的配置文件所在目录为准。
  genomes 下填写所用的序列、注释和索引路径，required_index 列出必需索引。
  NCBI 请将 ncbi_genome 键替换为输入的物种名或加引号的 TaxID，可复制多份。
  code_images 可替换为提供 bash、uv + Python、Rscript 的镜像。
- auto 优先使用 docker，也可指定 docker 或 podman。dry-run 只检查计划与静态输入，不启动容器。
  --workflow 接受下列 UID 或唯一名称，自动包含其依赖阶段。每次执行应使用空输出目录。
- 按以下顺序串行执行。sample_level 逐样本运行，project_level 运行一次。
  results/runs 下按阶段、样本、节点保存产物和日志，CODE 结果在 output/。
  ForEach 节点目录内的 results/<端口>/<条目>/ 保存汇总产物。样本标记在 results/collections/<标记>/<样本>/，
  项目标记的实际路径见 results/project_marks.json。共享工作空间中的工具可以原地修改上游产物。

{stages}
