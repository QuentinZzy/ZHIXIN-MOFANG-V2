# 智信魔方 V2 专题二

版本 `ZXMF-V2-T02-V1.0-20261208`。专题研究压力期的市场运行机制，并为后续投资操作研究积累证据。L01–L18 提供辅助分析，L19–L24 系统检查市场机制与反例，L25 为人工编制的操作方法论初版。

## 本地运行

需要 Python 3.13 和授权使用的原始冻结数据。运行入口接收独立数据路径，可以指向授权的共享数据位置。安装依赖和运行均在专题目录执行。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_topic2_research.py --data-dir "<授权快照目录>"
```

七步依次生成基础流动性、同类匹配、辅助识别、个券画像、L17 低损失变现、L18 时间损失和 L19–L24 机制实验产物。每次运行创建独立的 `04_results/rerun_*/`，可用 `--output-dir` 指定本地输出位置。运行目录包含输入 CSV 的临时工作副本、派生结果及日志，应保存在受控位置。

完整复算依赖冻结样本，机制阶段包含历史样本断言。每日增量更新、真实资金变现和下一轮实操验证均待验收。

## 公开版本验收

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试临时生成虚构成交记录，验证第一至第六步及预期产物。第七步测试固定样本断言对合成数据的拒绝行为。机制指标和完整七步的结果一致性使用授权冻结快照验收。

## 协作约定

改动限定于 `research/topic02/`，从最新 `main` 创建独立分支，审查后通过 Draft Pull Request 协作。提交前按 `.gitignore` 中的白名单逐文件暂存并检查 staged diff 和待推送提交。真实成交、候选名单、内部报告、凭据和运行产物在授权存储中管理。对研究报告及汇总结果单独确认公开发布权限。
