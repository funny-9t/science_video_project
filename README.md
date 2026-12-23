# 科普短视频质量评价

主模型：main_v3-D3 / KEEP_P2_S2 / T0。以下命令从仓库根目录运行。

```powershell
.\.venv\Scripts\python.exe src/training/run_progressive_training.py --experiments P2 --smoke --stop-after stage2 --output-dir outputs/smoke_new
.\.venv\Scripts\python.exe src/inference/score_main_v3.py --feature-pt data/inference_bundle/features/main_v3/7641519671203630363.pt
.\.venv\Scripts\python.exe src/inference/score_main_v3.py --video "F:\Data\172.16.29.65\202607062225\0521\douyin.wtf_douyin_7641519671203630363.mp4"
```

正式训练去掉 --smoke，使用新的 --output-dir。排序分数是 logit，上榜概率不是绝对质量分。
新视频需提供 --title 和 --category。默认离线，缺少知识缓存时需配置 DEEPSEEK_API_KEY 并显式开启 --llm-online-enroll。

| 目录 | 内容 |
|---|---|
| configs | 路径和超参数 |
| src/preprocessing、src/encoders | 标注处理与特征提取 |
| src/models、src/training、src/inference | 模型、训练与评分 |
| experiments | scientific、technical、aesthetic、fusion、progressive、external_validation 和历史 A2 结果 |
| tools、tests | 诊断、补齐和回归测试 |
| data/inference_bundle | [本地推理资产](docs/project/README_INFERENCE_BUNDLE.md)，不入 Git |
| outputs、cache、resources | 实验结果、研究缓存、团标 |
| frontend | 前端静态页面 |
| docs、archive/staging | 推理说明；实验总表和历史中间稿仅保存在本地 |

GitHub 分支不含原始数据、实验输出、模型权重、特征及缓存。新环境需先按推理资产说明准备本地文件，并替换示例中的视频路径。
