import os
import pandas as pd
import streamlit as st


# ==============================
# 基础路径设置
# ==============================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


# ==============================
# 页面基础设置
# ==============================

st.set_page_config(
    page_title="Dry Bean Classification Project",
    page_icon="🫘",
    layout="wide"
)


# ==============================
# 工具函数
# ==============================

def read_csv_if_exists(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def show_image_if_exists(filename, caption=None):
    path = os.path.join(FIGURES_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.warning(f"未找到图表：{filename}")


def show_csv_if_exists(filename, title=None):
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        df = pd.read_csv(path)
        if title:
            st.subheader(title)
        st.dataframe(df, use_container_width=True)
        return df
    else:
        st.warning(f"未找到文件：{filename}")
        return None


def format_metric(value):
    try:
        return f"{float(value):.4f}"
    except Exception:
        return value


# ==============================
# 侧边栏
# ==============================

st.sidebar.title("🫘 Dry Bean ML Project")

st.sidebar.markdown(
    """
    本系统用于展示 Dry Bean Dataset 多分类机器学习项目结果。

    **主要模块：**
    - 数据分析
    - 数据清洗
    - 多算法实验
    - 鲁棒性分析
    - Loss 曲线分析
    - 工程化展示
    """
)

st.sidebar.divider()

page = st.sidebar.radio(
    "选择展示页面",
    [
        "项目首页",
        "数据分析",
        "数据处理",
        "模型实验",
        "鲁棒性分析",
        "Loss 曲线",
        "混淆矩阵",
        "工程说明",
        "课程总结"
    ]
)


# ==============================
# 页面 1：项目首页
# ==============================

if page == "项目首页":
    st.title("🫘 Dry Bean Dataset 多分类机器学习项目")

    st.markdown(
        """
        本项目基于教师提供的 **Dry Bean Dataset Dirty 版本数据** 完成多分类机器学习任务。
        项目围绕 **数据分析、数据清洗、特征处理、多算法实验、鲁棒性分析、系统展示**
        等内容展开，目标是根据豆子的形态学特征预测其所属类别。
        """
    )

    st.divider()

    st.subheader("项目任务")

    st.markdown(
        """
        本项目主要完成以下任务：

        1. 对原始 Dirty 数据进行观察和分析；
        2. 处理缺失值、异常值、标签污染、字符串污染和重复样本；
        3. 实现多种多分类算法；
        4. 对比不同模型的测试集精度、推理速度和过拟合情况；
        5. 设计鲁棒性实验，观察不同噪声强度下模型性能下降情况；
        6. 通过 Streamlit 页面进行系统化展示。
        """
    )

    st.subheader("使用的模型")

    model_info = pd.DataFrame(
        {
            "模型": [
                "Logistic Regression",
                "KNN",
                "SVM",
                "HistGradientBoosting"
            ],
            "类型": [
                "线性分类模型",
                "基于距离的惰性学习模型",
                "间隔最大化分类模型",
                "梯度提升树集成模型"
            ],
            "是否课堂算法": [
                "是",
                "是",
                "是",
                "否"
            ],
            "作用": [
                "基础对照模型",
                "距离分类对照模型",
                "高准确率对照模型",
                "课堂外自学算法，重点扩展模型"
            ]
        }
    )

    st.dataframe(model_info, use_container_width=True)

    st.info(
        "其中 HistGradientBoostingClassifier 是本项目选用的课堂外算法，用于满足并扩展多算法实验要求。"
    )

    st.subheader("当前模型总体结果")

    metrics_df = read_csv_if_exists(os.path.join(RESULTS_DIR, "metrics.csv"))

    if metrics_df is not None:
        best_model_row = metrics_df.sort_values(
            by="test_accuracy",
            ascending=False
        ).iloc[0]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("最佳模型", best_model_row["model"])
        col2.metric("最高测试集准确率", format_metric(best_model_row["test_accuracy"]))
        col3.metric("最快推理模型", metrics_df.sort_values(by="inference_time_ms_per_sample").iloc[0]["model"])
        col4.metric("模型数量", len(metrics_df))

        st.dataframe(metrics_df, use_container_width=True)
    else:
        st.warning("未找到 results/metrics.csv，请先运行模型训练。")


# ==============================
# 页面 2：数据分析
# ==============================

elif page == "数据分析":
    st.title("📊 数据分析")

    st.markdown(
        """
        本部分展示原始数据和清洗后数据的基本情况，包括数据集规模、类别分布、
        缺失值情况、特征相关性和特征分布。
        """
    )

    st.subheader("数据集规模")

    show_csv_if_exists("dataset_overview.csv")

    st.subheader("类别分布")

    show_csv_if_exists("class_distribution.csv")
    show_image_if_exists(
        "class_distribution_train.png",
        "Training Set Class Distribution"
    )

    st.subheader("缺失值统计")

    show_csv_if_exists("missing_value_summary.csv")
    show_image_if_exists(
        "missing_values.png",
        "Missing Values After Numeric Cleaning"
    )

    st.subheader("重复样本统计")

    show_csv_if_exists("duplicate_summary.csv")

    st.subheader("特征相关性热力图")

    show_image_if_exists(
        "feature_correlation_heatmap.png",
        "Feature Correlation Heatmap"
    )

    st.subheader("特征箱线图")

    show_image_if_exists(
        "feature_boxplot.png",
        "Feature Boxplot After Preprocessing"
    )


# ==============================
# 页面 3：数据处理
# ==============================

elif page == "数据处理":
    st.title("🧹 数据处理流程")

    st.markdown(
        """
        原始 Dirty 数据中存在多种污染问题，因此数据处理是本项目的重要部分。
        本项目的数据处理流程位于 `src/preprocessing.py`。
        """
    )

    st.subheader("主要污染类型")

    pollution_df = pd.DataFrame(
        {
            "污染类型": [
                "缺失值",
                "非法字符",
                "单位污染",
                "标签污染",
                "重复样本",
                "异常值",
                "类别不均衡"
            ],
            "说明": [
                "部分特征列存在空值",
                "部分数值位置出现 ?",
                "部分数值字段中混入 cm 等单位字符串",
                "标签存在大小写、空格、数字替代字母等问题",
                "训练集中存在重复行",
                "部分特征出现负数或极端异常值",
                "不同类别样本数量存在差异"
            ],
            "处理方法": [
                "使用训练集中位数填充",
                "转为 NaN 后统一填充",
                "提取数字部分并转为 float",
                "统一大小写、去空格、修复污染字符",
                "仅对训练集删除重复行",
                "使用训练集 1% 和 99% 分位数裁剪",
                "在实验分析中观察类别表现"
            ]
        }
    )

    st.dataframe(pollution_df, use_container_width=True)

    st.subheader("数据清洗原则")

    st.markdown(
        """
        为了避免数据泄露，本项目严格遵循以下原则：

        - 缺失值填充只使用训练集统计量；
        - 异常值裁剪边界只由训练集计算；
        - 验证集和测试集不参与任何统计量拟合；
        - 训练集去重，验证集和测试集保持原评测结构。
        """
    )

    st.subheader("清洗后数据预览")

    train_clean_path = os.path.join(PROCESSED_DIR, "train_clean.csv")

    if os.path.exists(train_clean_path):
        train_df = pd.read_csv(train_clean_path)
        st.dataframe(train_df.head(20), use_container_width=True)

        col1, col2, col3 = st.columns(3)

        col1.metric("清洗后训练集样本数", train_df.shape[0])
        col2.metric("特征数量", train_df.shape[1] - 1)
        col3.metric("类别数量", train_df["Class"].nunique())
    else:
        st.warning("未找到清洗后的训练集，请先运行 python main.py --step preprocess")


# ==============================
# 页面 4：模型实验
# ==============================

elif page == "模型实验":
    st.title("🤖 多算法实验分析")

    st.markdown(
        """
        本项目实现了 Logistic Regression、KNN、SVM 和 HistGradientBoosting 四种多分类算法。
        其中 HistGradientBoosting 是课堂外自学算法。
        """
    )

    st.subheader("模型指标对比")

    metrics_df = show_csv_if_exists("metrics.csv")

    if metrics_df is not None:
        st.subheader("测试集准确率对比")
        show_image_if_exists("accuracy_comparison.png")

        st.subheader("Macro F1-score 对比")
        show_image_if_exists("f1_comparison.png")

        st.subheader("推理速度对比")
        show_image_if_exists("inference_speed_comparison.png")

        st.subheader("过拟合差距对比")
        show_image_if_exists("overfitting_gap_comparison.png")

        best_model = metrics_df.sort_values(
            by="test_accuracy",
            ascending=False
        ).iloc[0]

        fastest_model = metrics_df.sort_values(
            by="inference_time_ms_per_sample",
            ascending=True
        ).iloc[0]

        st.success(
            f"当前测试集准确率最高的模型是：{best_model['model']}，"
            f"Test Accuracy = {best_model['test_accuracy']:.4f}"
        )

        st.info(
            f"当前推理速度最快的模型是：{fastest_model['model']}，"
            f"Inference Time = {fastest_model['inference_time_ms_per_sample']:.6f} ms/sample"
        )


# ==============================
# 页面 5：鲁棒性分析
# ==============================

elif page == "鲁棒性分析":
    st.title("🛡️ 鲁棒性分析")

    st.markdown(
        """
        鲁棒性实验用于测试不同模型在脏数据环境下的稳定性。
        本项目分别设计了三类噪声：高斯特征噪声、随机缺失特征噪声和标签噪声。
        """
    )

    st.subheader("鲁棒性实验结果表")

    show_csv_if_exists("robustness_results.csv")

    st.subheader("高斯特征噪声")

    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(
            "robustness_gaussian_feature_noise.png",
            "Accuracy under Gaussian Feature Noise"
        )
    with col2:
        show_image_if_exists(
            "accuracy_drop_gaussian_feature_noise.png",
            "Accuracy Drop under Gaussian Feature Noise"
        )

    st.subheader("随机缺失特征噪声")

    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(
            "robustness_missing_feature_noise.png",
            "Accuracy under Missing Feature Noise"
        )
    with col2:
        show_image_if_exists(
            "accuracy_drop_missing_feature_noise.png",
            "Accuracy Drop under Missing Feature Noise"
        )

    st.subheader("标签噪声")

    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(
            "robustness_label_noise.png",
            "Accuracy under Label Noise"
        )
    with col2:
        show_image_if_exists(
            "accuracy_drop_label_noise.png",
            "Accuracy Drop under Label Noise"
        )


# ==============================
# 页面 6：Loss 曲线
# ==============================

elif page == "Loss 曲线":
    st.title("📉 Loss 曲线分析")

    st.markdown(
        """
        由于不同算法的训练机制不同，并不是所有模型都适合绘制 loss 曲线。

        - KNN 属于惰性学习算法，没有传统意义上的迭代训练 loss；
        - sklearn 封装的 SVM 不直接输出标准训练 loss；
        - 本项目额外使用 Logistic 类模型和 MLP 神经网络模型记录训练过程中的 loss 和 accuracy 变化。
        """
    )

    st.subheader("Loss 曲线结果")

    show_csv_if_exists("loss_curve_results.csv")

    st.subheader("训练集与验证集 Loss 曲线")

    show_image_if_exists(
        "loss_curve_comparison.png",
        "Training and Validation Loss Curves"
    )

    st.subheader("训练集与验证集 Accuracy 曲线")

    show_image_if_exists(
        "accuracy_curve_comparison.png",
        "Training and Validation Accuracy Curves"
    )


# ==============================
# 页面 7：混淆矩阵
# ==============================

elif page == "混淆矩阵":
    st.title("🔍 混淆矩阵与分类报告")

    st.markdown(
        """
        混淆矩阵用于观察模型在不同类别上的分类错误情况。
        分类报告包含 precision、recall、f1-score 和 support。
        """
    )

    model_names = [
        "logistic_regression",
        "knn",
        "svm",
        "hist_gradient_boosting"
    ]

    selected_model = st.selectbox(
        "选择模型",
        model_names
    )

    st.subheader(f"混淆矩阵：{selected_model}")

    show_image_if_exists(
        f"confusion_matrix_{selected_model}.png",
        f"Confusion Matrix - {selected_model}"
    )

    st.subheader(f"分类报告：{selected_model}")

    show_csv_if_exists(f"classification_report_{selected_model}.csv")


# ==============================
# 页面 8：工程说明
# ==============================

elif page == "工程说明":
    st.title("🧱 工程结构与运行说明")

    st.subheader("项目结构")

    st.code(
        """
MachineLearning/
├── app/
│   └── dashboard.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── results/
│   └── figures/
├── src/
│   ├── preprocessing.py
│   ├── data_analysis.py
│   ├── train.py
│   ├── evaluate.py
│   ├── robustness.py
│   └── loss_curve.py
├── report/
├── main.py
├── requirements.txt
└── README.md
        """,
        language="text"
    )

    st.subheader("统一命令行入口")

    st.markdown(
        """
        本项目通过 `main.py` 提供统一命令行入口，可以运行不同阶段任务。
        """
    )

    st.code("python main.py --step preprocess", language="bash")
    st.code("python main.py --step analysis", language="bash")
    st.code("python main.py --step train", language="bash")
    st.code("python main.py --step evaluate", language="bash")
    st.code("python main.py --step robustness", language="bash")
    st.code("python main.py --step loss", language="bash")
    st.code("python main.py --step all", language="bash")

    st.subheader("展示页面运行方式")

    st.code("streamlit run app/dashboard.py", language="bash")

    st.info(
        "训练、测试、鲁棒性实验均通过命令行运行；Streamlit 页面只负责展示已保存的结果，不在算法运行阶段弹出 UI。"
    )


# ==============================
# 页面 9：课程总结
# ==============================

elif page == "课程总结":
    st.title("📚 课程总结")

    st.markdown(
        """
        通过本次期末项目，我对机器学习项目的完整流程有了更系统的理解。

        在数据层面，我认识到真实数据往往并不是干净、规则、可以直接训练的。
        本项目中的 Dirty 数据包含缺失值、异常值、标签污染、字符串污染和重复样本，
        因此数据清洗和特征处理对最终模型表现有非常重要的影响。

        在算法层面，我复习并实践了 Logistic Regression、KNN 和 SVM 等课堂算法，
        同时自学并使用了 HistGradientBoosting 这一课堂外集成学习算法。
        通过实验对比，我更加直观地理解了不同算法在准确率、推理速度、
        过拟合程度和鲁棒性方面的差异。

        在工程层面，本项目不只是单独训练一个模型，而是将数据处理、模型训练、
        模型评估、鲁棒性实验、loss 曲线分析和系统展示整合到统一项目结构中。
        这让我对机器学习工程化实践有了更深入的认识。

        总体来说，本项目帮助我把课堂中学习的算法知识与实际项目流程结合起来，
        也让我认识到机器学习项目中数据质量、实验设计和结果解释同样重要。
        """
    )