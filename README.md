# 回答清晰度与跨场景迁移

在 QEvasion 上比较直接三分类、九类策略硬映射和同一父类的概率求和，并在 GLUE QNLI 上比较直接迁移与重训二分类器。代码使用 Python 3.12。报告中的原任务和迁移结果来自同一组留存预测。新增的标签层级实验由 `代码/hierarchy.py` 完成。

## 复核已有结果

从仓库根目录执行以下命令。复核只需要 numpy、pandas 和 scikit-learn，无需下载训练语料。

```bash
python -m pip install numpy pandas scikit-learn
python -X utf8 代码/scorecard.py
python -X utf8 代码/hierarchy.py
```

| QEvasion 的判定方法 | 样本数 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| 直接预测三个清晰度类别 | 308 | 0.5682 | 0.4792 |
| 取最高概率策略再映射 | 308 | 0.6299 | 0.5035 |
| 对同一父类的概率求和 | 308 | 0.6721 | 0.4656 |

`结果/predictions.csv` 用任务、模型和样本编号定位预测。fine 行中 33 个空白 gold 表示细类无多数意见，三分类仍以对应 qe 行的标签为准。结果目录保留数值、标签、模型和行号，未上传原问答、姓名、原始语料、个人报告或模型权重。data_info.json 只保留抽样和标注统计。hierarchy_rows.csv 中的三个概率列均来自九分类概率的汇总。

## 从头训练

建议在独立环境中安装依赖，首次运行会下载数据及模型。完整流程会重新生成结果文件，建议先复制仓库。Windows 中文图使用微软雅黑或黑体。

```bash
python -m pip install -r 代码/requirements.txt
python -B -X utf8 代码/run_all.py
```

种子为 42。QEvasion 按访谈网址隔离，重拟合 2,858 条。QNLI 按问题分组取 10,000 条训练数据，用带标签的 5,463 条验证数据评估。超参数见 `代码/config.json`。固定数据版本、文件校验值和模型版本分别见 prepare.py、model_files.py。结果文件夹由程序自动创建。

## 数据和方法来源

- [Thomas et al., Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.300/) · [QEvasion 数据卡](https://huggingface.co/datasets/ailsntua/QEvasion)
- [GLUE](https://aclanthology.org/W18-5446/) · [QNLI 数据卡](https://huggingface.co/datasets/nyu-mll/glue/viewer/qnli)
- [Sentence-BERT](https://aclanthology.org/D19-1410/) · [all-MiniLM-L6-v2 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
