# 基于智能手机多传感器数据的人体活动识别与行为特征分析

本项目对 UCI HAR 的窗口级特征进行六类活动分类，比较不同分类器、降维方法和传感器特征组合在未见受试者上的表现。

## 运行实验

使用 Python 3.13。项目目录与工作区的 `dataset/` 同级时，可直接运行。也可以从原[Kaggle 数据集](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones)下载 `train.csv`、`test.csv`，再用 `--data-dir` 指定两个文件所在目录。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiments.py --data-dir ../dataset --output-dir results
```

`--jobs` 控制随机森林使用的线程数，默认 4。CSV 以 UTF-8 BOM 保存，比例类指标用 0–1 小数记录。随机种子、输入文件 SHA-256、环境版本和每折受试者名单都随结果保存。结果解读见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 代码结构

`run_experiments.py` 是命令行入口，负责解析参数和按顺序调用实验。实验代码位于 `smartphone_har/`。

| 模块 | 职责 |
| --- | --- |
| `data.py` | 读取并审计训练和测试数据，汇总活动样本数 |
| `features.py` | 活动特征可视化、传感器分组、相关性、ANOVA 和 PCA |
| `models.py` | 受试者分组交叉验证、模型选参、全量训练和特征组合训练 |
| `evaluation.py` | 测试指标、逐窗口预测、混淆矩阵和误判方向 |
| `ablation.py` | 特征组合评估、传感器融合增益和按受试者重抽样 |
| `artifacts.py` | 统一写出 CSV、JSON 和实验图件 |
| `constants.py` | 统一活动标签顺序和随机种子 |

## 六项任务与产物

| 作业任务 | `results/` 内的实验记录 |
| --- | --- |
| 1. 数据理解与预处理 | `data_audit.json`、`activity_counts.csv` |
| 2. 人体活动特征分析 | `activity_profiles.csv`、`figures/activity_profiles.png` |
| 3. 特征选择与降维 | `top_correlations.csv`、`cross_sensor_correlations.csv`、`feature_structure.json`、`anova_ranking.csv`、`selected_features.csv`、`pca_variance.csv`、`figures/pca.png` |
| 4. 人体活动识别模型构建 | `cv_partitions.json`、`cv_grid.csv`、`model_validation.csv`、`primary_model.json` |
| 5. 模型评估与对比 | `test_metrics.csv`、`class_metrics.csv`、`test_predictions.csv`、`confusion_matrix.csv`、`figures/confusion_matrix.png` |
| 6. 特征贡献与误差分析 | `feature_groups.json`、`feature_ablation.csv`、`ablation_predictions.csv`、`sensor_gain_bootstrap.csv`、`error_pairs.csv`、`subject_metrics.csv`、`figures/sensor_comparison.png` |

验证划分以受试者为单位，标准化和降维在每折拟合。CSV 的数值为数据发布者已提取的统计量。传感器消融将带时域或频域前缀的字段按来源划分，七个角度字段单列，详见 `feature_groups.json`。逐窗口预测表的 `test_row_zero_based` 为测试 CSV 数据行的零基编号。

## 数据来源

- Anguita D, Ghio A, Oneto L, et al. A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN, 2013, 437–442. [论文](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)
- Human Activity Recognition Using Smartphones. UCI Machine Learning Repository. [数据集](https://doi.org/10.24432/C54S4K)
