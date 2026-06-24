# MachineLearning-final
Final homework for Machine Learning course authored by Luyao Xiao
# Dry Bean Dataset 多分类机器学习项目

## 1. 项目简介

本项目基于 Dry Bean Dataset 数据集完成多分类机器学习任务。项目围绕“数据分析、数据清洗、特征处理、多算法实验、鲁棒性分析、loss 曲线分析、系统展示”等内容展开，目标是根据豆子的形态学特征预测其所属类别。

本项目使用的数据集为教师提供的 Dirty 版本数据，包含训练集、验证集和测试集。原始数据中存在缺失值、异常值、重复样本、标签污染、字符串污染等问题，因此本项目重点设计了完整的数据清洗、模型训练和实验分析流程。

本项目实现了从原始数据读取、数据清洗、数据分析、模型训练、模型评估、鲁棒性实验到结果可视化展示的完整机器学习工程流程。

---

## 2. 项目结构

```text
MachineLearning/
├── app/
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   │   ├── Dry_Bean_Dataset_Dirty_train.csv
│   │   ├── Dry_Bean_Dataset_Dirty_val.csv
│   │   └── Dry_Bean_Dataset_Dirty_test.csv
│   │
│   └── processed/
│       ├── train_clean.csv
│       ├── val_clean.csv
│       └── test_clean.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── knn.pkl
│   ├── svm.pkl
│   └── hist_gradient_boosting.pkl
│
├── results/
│   ├── figures/
│   │   ├── accuracy_comparison.png
│   │   ├── f1_comparison.png
│   │   ├── inference_speed_comparison.png
│   │   ├── overfitting_gap_comparison.png
│   │   ├── loss_curve_comparison.png
│   │   ├── accuracy_curve_comparison.png
│   │   ├── robustness_gaussian_feature_noise.png
│   │   ├── robustness_missing_feature_noise.png
│   │   ├── robustness_label_noise.png
│   │   ├── accuracy_drop_gaussian_feature_noise.png
│   │   ├── accuracy_drop_missing_feature_noise.png
│   │   ├── accuracy_drop_label_noise.png
│   │   └── confusion_matrix_*.png
│   │
│   ├── metrics.csv
│   ├── evaluation_summary.csv
│   ├── robustness_results.csv
│   ├── loss_curve_results.csv
│   ├── class_distribution.csv
│   ├── dataset_overview.csv
│   ├── duplicate_summary.csv
│   ├── feature_correlation.csv
│   └── missing_value_summary.csv
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── data_analysis.py
│   ├── train.py
│   ├── evaluate.py
│   ├── robustness.py
│   └── loss_curve.py
│
├── report/
├── main.py
├── requirements.txt
└── README.md
```

---

## 3. 数据集说明

Dry Bean Dataset 是一个多分类数据集，每条样本表示一颗豆子的形态学特征，模型需要根据这些特征预测豆子的类别。

本项目数据集被划分为：

| 数据集                                | 说明    |
| ---------------------------------- | ----- |
| `Dry_Bean_Dataset_Dirty_train.csv` | 原始训练集 |
| `Dry_Bean_Dataset_Dirty_val.csv`   | 原始验证集 |
| `Dry_Bean_Dataset_Dirty_test.csv`  | 原始测试集 |

数据标签列为：

```text
Class
```

类别包括：

```text
SEKER
BARBUNYA
BOMBAY
CALI
DERMASON
HOROZ
SIRA
```

---

## 4. 原始数据污染情况

教师提供的数据为 Dirty 版本，原始数据中存在多种污染问题，主要包括：

| 污染类型  | 说明                      |
| ----- | ----------------------- |
| 缺失值   | 部分特征列存在空值               |
| 非法字符  | 部分数值位置出现 `?`            |
| 单位污染  | 部分数值字段中混入 `cm` 等单位字符串   |
| 标签污染  | 标签存在大小写不统一、空格、数字替代字母等问题 |
| 重复样本  | 训练集中存在重复行               |
| 异常值   | 部分特征出现负数或极端异常值          |
| 类别不均衡 | 不同类别样本数量存在差异            |

例如，标签中可能出现：

```text
dermason
DERMASON 
D3RMAS0N
```

这些都需要统一清洗为：

```text
DERMASON
```

---

## 5. 数据处理流程

本项目的数据处理代码位于：

```text
src/preprocessing.py
```

主要处理流程如下。

### 5.1 标签清洗

对 `Class` 标签进行统一处理：

* 去除前后空格；
* 统一转换为大写；
* 修复数字字符污染；
* 将污染标签映射为标准类别。

示例：

```text
D3RMAS0N → DERMASON
S3K3R → SEKER
H0R0Z → HOROZ
B0MBAY → BOMBAY
```

### 5.2 数值字段清洗

对所有特征列进行数值化处理：

* 将带单位字符串转为数值；
* 将 `?`、空字符串、非法字符转为缺失值；
* 保留合法数值。

示例：

```text
0.929 cm → 0.929
? → NaN
```

### 5.3 缺失值处理

为了避免数据泄露，本项目只使用训练集统计量处理缺失值：

```text
使用训练集的中位数填充 train、val、test 中的缺失值
```

即：

* 在训练集上计算每个特征的中位数；
* 用训练集的中位数填充训练集、验证集和测试集；
* 不使用验证集和测试集自身统计量。

### 5.4 异常值处理

本项目使用训练集的 1% 和 99% 分位数进行异常值裁剪：

```text
低于 1% 分位数的值裁剪到 1% 分位数
高于 99% 分位数的值裁剪到 99% 分位数
```

验证集和测试集使用相同的裁剪边界，避免数据泄露。

### 5.5 重复样本处理

对训练集进行重复行删除，减少重复样本对模型训练的影响。

---

## 6. 数据分析

数据分析代码位于：

```text
src/data_analysis.py
```

本项目生成了多种数据分析结果和图表，包括：

| 文件                                                | 说明       |
| ------------------------------------------------- | -------- |
| `results/dataset_overview.csv`                    | 数据集规模统计  |
| `results/missing_value_summary.csv`               | 缺失值统计    |
| `results/duplicate_summary.csv`                   | 重复样本统计   |
| `results/class_distribution.csv`                  | 类别分布统计   |
| `results/feature_correlation.csv`                 | 特征相关性矩阵  |
| `results/figures/class_distribution_train.png`    | 训练集类别分布图 |
| `results/figures/missing_values.png`              | 缺失值统计图   |
| `results/figures/feature_correlation_heatmap.png` | 特征相关性热力图 |
| `results/figures/feature_boxplot.png`             | 特征箱线图    |

---

## 7. 使用的模型

本项目实现了四种多分类算法：

| 模型                   | 类型        | 是否课堂算法 | 说明               |
| -------------------- | --------- | ------ | ---------------- |
| Logistic Regression  | 线性分类模型    | 是      | 基础对照模型           |
| KNN                  | 惰性学习模型    | 是      | 基于距离的分类模型        |
| SVM                  | 间隔最大化分类模型 | 是      | 使用 RBF 核处理非线性分类  |
| HistGradientBoosting | 集成学习模型    | 否      | 课堂外自学算法，作为重点扩展模型 |

其中，`Logistic Regression`、`KNN`、`SVM` 是课堂中讲过的算法，用于构建基础对照组。

`HistGradientBoostingClassifier` 是本项目选用的课堂外算法。该模型属于梯度提升树集成学习方法，通过逐步训练多个弱学习器来提升整体分类性能，适合处理非线性分类问题。

---

## 8. 模型训练与评估

模型训练代码位于：

```text
src/train.py
```

模型评估代码位于：

```text
src/evaluate.py
```

训练完成后，模型文件会保存到：

```text
models/
```

包括：

```text
models/logistic_regression.pkl
models/knn.pkl
models/svm.pkl
models/hist_gradient_boosting.pkl
```

模型指标会保存到：

```text
results/metrics.csv
results/evaluation_summary.csv
```

---

## 9. 当前实验结果

当前四种模型的实验结果如下：

| 模型                   | Train Accuracy | Val Accuracy | Test Accuracy | Overfitting Gap | Inference Time ms/sample |
| -------------------- | -------------: | -----------: | ------------: | --------------: | -----------------------: |
| Logistic Regression  |         0.9253 |       0.9302 |        0.9233 |          0.0020 |                   0.0014 |
| KNN                  |         1.0000 |       0.9124 |        0.9255 |          0.0745 |                   0.0183 |
| SVM                  |         0.9365 |       0.9310 |        0.9368 |         -0.0002 |                   0.1039 |
| HistGradientBoosting |         1.0000 |       0.9154 |        0.9288 |          0.0712 |                   0.0253 |

实验结果说明：

1. **SVM 在测试集上取得最高准确率**，Test Accuracy 为 0.9368。
2. **Logistic Regression 的过拟合差距最小**，训练集和测试集表现接近，模型稳定性较好。
3. **KNN 和 HistGradientBoosting 的训练集准确率达到 1.0000**，说明二者存在一定过拟合现象。
4. **Logistic Regression 推理速度最快**，适合作为高效率基线模型。
5. **SVM 的推理速度相对较慢**，但测试集准确率最高。
6. **HistGradientBoosting 作为课堂外算法**，取得了较好的测试集表现，并且具备较强的非线性建模能力。

---

## 10. 混淆矩阵与分类报告

本项目为每个模型生成了混淆矩阵和分类报告。

混淆矩阵图保存在：

```text
results/figures/confusion_matrix_logistic_regression.png
results/figures/confusion_matrix_knn.png
results/figures/confusion_matrix_svm.png
results/figures/confusion_matrix_hist_gradient_boosting.png
```

分类报告保存在：

```text
results/classification_report_logistic_regression.csv
results/classification_report_knn.csv
results/classification_report_svm.csv
results/classification_report_hist_gradient_boosting.csv
```

分类报告中包含：

* precision；
* recall；
* f1-score；
* support。

---

## 11. 推理速度与过拟合分析

本项目比较了不同模型的推理速度和过拟合程度。

相关图表包括：

```text
results/figures/inference_speed_comparison.png
results/figures/overfitting_gap_comparison.png
```

其中，过拟合差距定义为：

```text
Overfitting Gap = Train Accuracy - Test Accuracy
```

如果该值较大，说明模型在训练集上表现明显优于测试集，可能存在过拟合。

---

## 12. 鲁棒性实验

鲁棒性实验代码位于：

```text
src/robustness.py
```

本项目设计了三类噪声实验，用于分析不同模型在脏数据环境下的稳定性。

### 12.1 高斯特征噪声

在训练集特征上加入不同强度的高斯噪声：

```text
0
0.01
0.05
0.10
```

### 12.2 随机缺失特征噪声

随机将训练集部分特征置为空，再使用中位数填充：

```text
0
0.05
0.10
0.20
```

### 12.3 标签噪声

随机修改训练集中的部分类别标签：

```text
0
0.05
0.10
0.20
```

鲁棒性实验结果保存于：

```text
results/robustness_results.csv
```

鲁棒性分析图保存于：

```text
results/figures/robustness_gaussian_feature_noise.png
results/figures/robustness_missing_feature_noise.png
results/figures/robustness_label_noise.png
```

精度下降图保存于：

```text
results/figures/accuracy_drop_gaussian_feature_noise.png
results/figures/accuracy_drop_missing_feature_noise.png
results/figures/accuracy_drop_label_noise.png
```

鲁棒性实验用于分析：

* 不同模型面对特征扰动时是否稳定；
* 不同模型面对缺失数据时性能下降程度；
* 不同模型面对标签污染时的敏感程度；
* 哪类算法更适合脏数据环境。

---

## 13. Loss 曲线分析

Loss 曲线分析代码位于：

```text
src/loss_curve.py
```

由于不同算法训练机制不同，并不是所有模型都适合绘制 loss 曲线。

对于 KNN 这类惰性学习算法，不存在传统意义上的迭代训练过程，因此不绘制 loss 曲线。

对于 sklearn 封装的 SVM 模型，也不直接输出标准训练 loss 曲线。

本项目额外使用 Logistic 类模型和 MLP 神经网络模型记录训练过程中的 loss 和 accuracy 变化，用于观察模型收敛情况。

Loss 曲线结果保存于：

```text
results/loss_curve_results.csv
```

相关图表保存于：

```text
results/figures/loss_curve_comparison.png
results/figures/accuracy_curve_comparison.png
```

---

## 14. 运行方法

### 14.1 安装依赖

```bash
pip install -r requirements.txt
```

### 14.2 数据预处理

```bash
python main.py --step preprocess
```

### 14.3 数据分析

```bash
python main.py --step analysis
```

### 14.4 模型训练

```bash
python main.py --step train
```

### 14.5 模型评估

```bash
python main.py --step evaluate
```

### 14.6 鲁棒性实验

```bash
python main.py --step robustness
```

### 14.7 Loss 曲线分析

```bash
python main.py --step loss
```

### 14.8 一键运行完整流程

```bash
python main.py --step all
```

注意：完整流程会重新运行鲁棒性实验，耗时相对较长。

---

## 15. 主要输出文件

| 文件                               | 说明        |
| -------------------------------- | --------- |
| `data/processed/train_clean.csv` | 清洗后的训练集   |
| `data/processed/val_clean.csv`   | 清洗后的验证集   |
| `data/processed/test_clean.csv`  | 清洗后的测试集   |
| `models/*.pkl`                   | 保存后的模型文件  |
| `results/metrics.csv`            | 模型训练与测试指标 |
| `results/evaluation_summary.csv` | 模型评估汇总    |
| `results/robustness_results.csv` | 鲁棒性实验结果   |
| `results/loss_curve_results.csv` | Loss 曲线数据 |
| `results/figures/*.png`          | 实验图表      |

---

## 16. 系统展示页面

本项目预留了系统展示页面目录：

```text
app/
```

展示页面文件为：

```text
app/dashboard.py
```

展示页面计划包括：

1. 项目简介；
2. 数据集说明；
3. 数据污染情况；
4. 数据清洗流程；
5. 模型说明；
6. 模型准确率对比；
7. 推理速度对比；
8. 过拟合分析；
9. 鲁棒性实验；
10. Loss 曲线；
11. 混淆矩阵；
12. 项目总结。

运行展示页面：

```bash
python -m streamlit run app/dashboard.py
```

---

## 17. 项目总结

本项目完成了从 Dirty 数据清洗到多模型实验分析的完整机器学习流程。通过对比 Logistic Regression、KNN、SVM 和 HistGradientBoosting 四种模型，可以观察不同算法在准确率、推理速度、过拟合程度和鲁棒性方面的差异。

实验结果表明，数据清洗对模型表现具有重要影响。对于存在缺失值、异常值、标签污染和字符串污染的数据集，合理的数据预处理流程能够显著提高模型训练的稳定性和结果可信度。

从当前实验结果来看，SVM 在测试集上取得了最高准确率，Logistic Regression 具有较快的推理速度和较小的过拟合差距，HistGradientBoosting 作为课堂外算法也取得了较好的分类效果。通过鲁棒性实验，可以进一步分析不同算法在不同噪声环境下的性能变化，为模型选择提供更全面的依据。

---

## 18. 后续改进方向

后续可以从以下方向进一步优化项目：

1. 对模型进行更系统的参数搜索；
2. 引入更多课堂外算法，例如 Random Forest、XGBoost、LightGBM；
3. 使用交叉验证进一步提高实验可信度；
4. 增加特征选择或特征降维实验；
5. 优化系统展示页面；
6. 将项目上传至 GitHub 并完善项目页面；
7. 在论文中补充更多实验图表和分析说明。
