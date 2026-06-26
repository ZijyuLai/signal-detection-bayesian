# 信号检测与估计——多维贝叶斯检测

## 大作业信息

| 项目 | 内容 |
|------|------|
| **课程** | 信号检测与估计 |
| **题目** | 多维贝叶斯检测（二维 H0, H1） |
| **数据集** | MNIST 手写数字数据库 |
| **分类数字** | 0 和 1（学号后两位） |
| **方法** | 贝叶斯检测 + 核密度估计（KDE） |
| **特征** | 16 区域像素和（28×28 → 4×4 网格） |

---

## 项目结构

```
.
├── main.py                 # 主程序入口
├── data_loader.py          # 数据加载与预处理
├── feature_extraction.py   # 特征提取（16区域划分 + KDE）
├── bayesian_detector.py    # 贝叶斯检测器
├── visualization.py        # 可视化工具
├── noise_test.py           # 噪声鲁棒性测试
├── results/                # 输出结果
│   ├── pdf_plots/          # 16个区域PDF图
│   ├── confusion_matrix/   # 混淆矩阵、ROC曲线、似然比分布
│   ├── test_results/       # 测试结果
│   └── noise_test/         # 噪声测试结果
├── 信号检测与估计课程设计报告.docx   # 完整报告
└── README.md
```

---

## 环境配置

### 创建 Conda 虚拟环境

```bash
conda create -n signal_detection python=3.10
conda activate signal_detection
pip install numpy matplotlib tensorflow scikit-learn seaborn opencv-python
```

### 运行

```bash
# 运行主程序（完整流程）
python main.py

# 运行噪声鲁棒性测试
python noise_test.py
```

---

## 算法原理

### 贝叶斯检测

对于二分类问题，给定观测特征向量 **X**：

- **H₀**：数字为 0
- **H₁**：数字为 1

判决规则（最小错误概率准则）：

$$
\frac{P(\mathbf{X} \mid H_1)}{P(\mathbf{X} \mid H_0)} \underset{H_0}{\overset{H_1}{\gtrless}} \frac{P(H_0)}{P(H_1)}
$$

### 核密度估计（KDE）

采用非参数方法估计各特征维度的概率密度函数：

$$
\hat{f}(x) = \frac{1}{nh} \sum_{i=1}^{n} K\left(\frac{x - x_i}{h}\right)
$$

其中 $K(\cdot)$ 为高斯核函数，$h$ 为带宽（Scott 法则自动选择）。

### 特征提取

将 28×28 像素图像均匀划分为 4×4 共 16 个区域，每个区域 7×7 像素，以区域像素和作为特征向量。

---

## 实验结果

### 无噪声条件

| 指标 | 数值 |
|------|------|
| 准确率 | 91.73% |
| 错误率 | 8.27% |
| 精确率 | 86.92% |
| 召回率 | 99.56% |
| AUC | 0.9937 |

### 噪声鲁棒性

| 噪声类型 | 强度 | 准确率 |
|----------|------|--------|
| 无噪声 | — | 91.73% |
| 椒盐噪声 | 2% | 89.50% |
| 椒盐噪声 | 5% | 55.74% |
| 椒盐噪声 | 10% | 47.19% |
| 高斯模糊 | σ=1.0 | 95.37% |
| 高斯模糊 | σ=1.5 | **95.70%** |

### 手写测试（20 样本：10 个 0 + 10 个 1）

- 正确：16 个
- 错误：4 个（均为数字 0 误判为数字 1）
- 准确率：80.00%

---

## 代码说明

所有 Python 源代码均包含**逐行中文注释**，关键算法步骤有详细说明。

| 模块 | 功能 |
|------|------|
| `data_loader.py` | 加载 MNIST 数据集，筛选数字 0 和 1，数据归一化 |
| `feature_extraction.py` | 28×28 → 16 区域特征提取，KDE 概率密度估计 |
| `bayesian_detector.py` | 贝叶斯检测器：训练、预测、似然比计算、性能评估 |
| `visualization.py` | 绘制 PDF 图、混淆矩阵、ROC 曲线、测试结果等 |
| `noise_test.py` | 椒盐噪声 & 高斯模糊条件下的鲁棒性测试 |
| `main.py` | 主程序，整合全部流程 |

---

## 附录

- 16 个区域的概率密度函数图 → `results/pdf_plots/`
- 混淆矩阵、ROC 曲线 → `results/confusion_matrix/`
- 测试样本预测结果 → `results/test_results/`
- 噪声测试结果 → `results/noise_test/`
- 完整实验报告 → `信号检测与估计课程设计报告.docx`
