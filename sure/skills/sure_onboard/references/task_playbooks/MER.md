# MER Model Onboarding Playbook

本文是 `../AGENTS.md` 的 MER (Music Emotion Recognition，音乐情感识别) 任务补充。

## 1. 任务边界

MER 在当前 SURE harness 中按音频片段或 0.5 秒滑窗的连续情感回归处理，输出二维连续情绪坐标 `valence` (愉悦度) 与 `arousal` (唤醒度)：

- 输入：`audio_path`，音乐或副歌音频片段。
- 输出：包含有限数值 `valence` 和 `arousal` 的 JSON 对象；动态序列任务需额外携带 `music_id` 与 `frame_time`。

最小静态输出：

```json
{"valence": 0.72, "arousal": 0.65}
```

最小动态输出：

```json
{"music_id": "1", "frame_time": 15.5, "valence": 0.68, "arousal": 0.71}
```

`model.spec.yaml` 推荐：

```yaml
task_type: "mer"
io_contract:
  input_type: "audio_path"
  output_type: "json"
  primary_field: "valence"
  required_fields: ["valence", "arousal"]
  nonempty_fields: ["valence", "arousal"]
  json_serializable: true
```

若模型内部输出刻度与参考集标注刻度不同 (例如 `[-1, 1]` 对比 `[0, 1]`)，必须在 wrapper 中显式对齐到评测集约定刻度，禁止静默缩放或截断。

## 2. Fixture

共享 fixture 库中的 MER 代表样例位于：

```text
fixtures/tasks/mer/mer_smoke/
```

索引见 `fixtures/tasks/mer/README.md`。该 fixture 为两段合成和弦静态契约样例，`gt.jsonl` 给出 `music_id`、`audio`、`valence` 与 `arousal`。接入新模型时复制该目录到模型目录，不要修改共享 fixture。

MER metric namespace：

```text
src/sure_eval/evaluation/tasks/mer/
```

## 3. 正式评测

MER 引擎 manifest 声明 10 条原子路由，覆盖静态与 0.5 秒动态回归，全部走 `mer_jsonl` 输入契约 (`reference_jsonl` 与 `sample_output`)：

- 静态片段级 (对齐键 `music_id`)：`rmse` (默认)、`mae`、`pcc`、`r2`、`ccc`。
- 动态 0.5 秒帧级 (对齐键 `music_id` 与 `frame_time`)：`dynamic_rmse`、`dynamic_mae`、`dynamic_pcc`、`dynamic_r2`、`dynamic_ccc`。

推荐入口：

```bash
sure-eval metric describe mer \
  --language any \
  --metric rmse \
  --output /tmp/mer_pipeline.json \
  --json
```

```bash
sure-eval metric run \
  --pipeline /tmp/mer_pipeline.json \
  --reference-jsonl fixtures/tasks/mer/mer_smoke/gt.jsonl \
  --sample-output outputs/mer_pred.jsonl \
  --output-dir /tmp/sure_eval/mer_eval \
  --device cpu \
  --json
```

动态评测时将 `--metric` 替换为 `dynamic_rmse` 等动态指标，并可按需指定 `--aggregation micro` 或 `--aggregation macro_song`。

## 4. 新 MER 模型接入检查表

- [ ] 已读 `../AGENTS.md` 和本文。
- [ ] wrapper 输出有限数值 `valence` 与 `arousal`，拒绝布尔值、NaN 或无穷值。
- [ ] 预测与参考的 `music_id` (动态任务含 `frame_time`) 集合完全对齐。
- [ ] 正式指标通过 `sure-eval metric describe/run` 计算，未用自写回归指标替代。
