# FULL_DUPLEX Model Onboarding Playbook

本文是 `../AGENTS.md` 的 FULL_DUPLEX (全双工对话时序评测) 任务补充。

## 1. 任务边界

FULL_DUPLEX 在当前 SURE 评估引擎中按保存好的对话时间线评测四项 FD-Bench 时序指标 (`ird`、`fsed`、`ert`、`eit`)，不直接调用模型做语音转写或 VAD：

- 输入：参考对话时间线 `reference_jsonl` (`user_segments`) 与系统输出时间线 `sample_output` (`system_segments`)。
- 输出：满足 `schema_version: 1`、`time_unit: "seconds"`、`time_origin: "conversation_start"` 的 JSON 对象，包含 `system_segments` 数组 (静默为 `[]`)。

最小输出：

```json
{"schema_version": 1, "key": "full_duplex_smoke_001", "time_unit": "seconds", "time_origin": "conversation_start", "system_segments": [{"id": "a1", "start": 2.75, "end": 6.25}]}
```

## 2. Fixture 与正式评测

共享 fixture 库中的 FULL_DUPLEX 代表样例位于 `fixtures/tasks/full_duplex/full_duplex_smoke/`，索引见 `fixtures/tasks/full_duplex/README.md`。详细协议与校验规则见评估引擎文档 `sure/external/sure-evaluation/docs/tasks/full_duplex.md`。

```bash
sure-eval metric describe full_duplex \
  --language any \
  --metric ird \
  --output /tmp/full_duplex_pipeline.json \
  --json

sure-eval metric run \
  --pipeline /tmp/full_duplex_pipeline.json \
  --reference-jsonl fixtures/tasks/full_duplex/full_duplex_smoke/gt.jsonl \
  --sample-output outputs/full_duplex_pred.jsonl \
  --output-dir /tmp/sure_eval/full_duplex_eval \
  --device cpu \
  --json
```
