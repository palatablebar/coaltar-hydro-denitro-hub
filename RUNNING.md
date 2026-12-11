# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`、`bench`、`fault-replay`、`coking-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

`coking-replay` 是题目工况的一键验收：结焦底床 + 氢分压大偏移 + 空速恒定，自动完成“污染提交与落盘权重核查 → 回滚到 genesis 栅栏 → 分组分批重放 → 与整批精确比对（权重/摘要/预测零差）→ 好床法定人数裁定回执 → 满载 300/15 耗时与峰值内存预算”，全部通过时退出码为 0。
