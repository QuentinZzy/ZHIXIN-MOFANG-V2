# 智信魔方V2｜Topic04 V1.1

《信用债价格修复规律、行为分类与跨轮持有研究》是唯一正式研究版本。研究既有市场冲击后的实际成交路径、当时信息和持有风险，不建立预测模型、评分、自动交易或具体错杀名单。价值锚及四类风险收益为辅助证据。正式内部PDF、真实数据、结果、配置及哈希由授权环境管理，不进入公开仓库。

## 独立复算（授权环境）

Python 3.13.5，安装：`python -m pip install -r requirements.txt`。

```powershell
python run.py --data-dir "授权原始CSV目录" --private-dir "授权私有配置与哈希目录" --out-dir "全新独立输出目录"
```

输入必须是原冻结快照，`private-dir` 需要 `manifests/input_manifest.csv`、`manifests/expected_results.csv` 以及 `configs/v05.json`、`v07.json`、`closeout.json`、`validation.json`。示例只描述结构，不是可替代的真实配置。输出目录须不存在且不在数据/私有目录/仓库内。不要使用 `python -O`，所有校验断言保留。禁止把输出或私有配置加入Git。依次运行历史辅助模块、`src/recovery/run_recovery.py`、`run_closeout.py`；后者直接读取前一步目录，不需要历史ZIP。冻结CSV按SHA-256复核，失败即停止并保留独立输出。V0.1无历史真实结果基线。R04组合明细中含事后字段，入口另拆两份观察与后续结果视图；不得当作事前特征全量使用。

`docs/OPERATION_MANUAL.md` 为脱敏操作方法；`docs/TOPIC05_HANDOFF.md` 为研究接口，不是候选名单。日常使用空白模板。正式报告只在授权本地。新增日数据用于支持、削弱或反驳已有认知，不混入冻结复算，不自动训练或交易。

## 版本边界

原始历史研究与冻结原件独立备份，未删除。唯一正式版本V1.1；旧V1.0候选不另发。前序专题以其固定提交及审查修订为准，不自动合并或迁移。
