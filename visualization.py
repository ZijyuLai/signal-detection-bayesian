# -*- coding: utf-8 -*-
"""
可视化模块
功能：绘制PDF图、混淆矩阵、ROC曲线等
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import os


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_region_pdf(pdf_data, region_idx, save_path=None):
    """
    绘制单个区域的PDF图

    参数:
        pdf_data: PDF数据字典
        region_idx: 区域索引
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # 获取该区域的PDF数据
    region_data = pdf_data[region_idx]

    # 绘制H0的PDF
    if 0 in region_data:
        data_h0 = region_data[0]
        ax.plot(data_h0['x'], data_h0['pdf'], 'b-', linewidth=2, label='H0 (数字0)')
        ax.fill_between(data_h0['x'], data_h0['pdf'], alpha=0.3, color='blue')

    # 绘制H1的PDF
    if 1 in region_data:
        data_h1 = region_data[1]
        ax.plot(data_h1['x'], data_h1['pdf'], 'r-', linewidth=2, label='H1 (数字1)')
        ax.fill_between(data_h1['x'], data_h1['pdf'], alpha=0.3, color='red')

    ax.set_xlabel('特征值', fontsize=12)
    ax.set_ylabel('概率密度', fontsize=12)
    ax.set_title(f'区域 {region_idx + 1} 的概率密度函数', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_all_region_pdfs(pdf_data, save_dir=None):
    """
    绘制所有16个区域的PDF图

    参数:
        pdf_data: PDF数据字典
        save_dir: 保存目录
    """
    # 创建4×4的子图布局
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.flatten()

    # 绘制每个区域的PDF
    for region_idx in range(16):
        ax = axes[region_idx]
        region_data = pdf_data[region_idx]

        # 绘制H0的PDF
        if 0 in region_data:
            data_h0 = region_data[0]
            ax.plot(data_h0['x'], data_h0['pdf'], 'b-', linewidth=1.5, label='H0')
            ax.fill_between(data_h0['x'], data_h0['pdf'], alpha=0.3, color='blue')

        # 绘制H1的PDF
        if 1 in region_data:
            data_h1 = region_data[1]
            ax.plot(data_h1['x'], data_h1['pdf'], 'r-', linewidth=1.5, label='H1')
            ax.fill_between(data_h1['x'], data_h1['pdf'], alpha=0.3, color='red')

        ax.set_title(f'区域 {region_idx + 1}', fontsize=10)
        ax.set_xlabel('特征值', fontsize=8)
        ax.set_ylabel('PDF', fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('16个区域的概率密度函数', fontsize=16, y=1.02)
    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'all_region_pdfs.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"PDF图已保存到: {save_path}")
    else:
        plt.show()


def plot_confusion_matrix(confusion_matrix, save_path=None):
    """
    绘制混淆矩阵

    参数:
        confusion_matrix: 混淆矩阵
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # 使用seaborn绘制热力图
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=['预测为0', '预测为1'],
                yticklabels=['实际为0', '实际为1'],
                ax=ax)

    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title('混淆矩阵', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_roc_curve(detector, features, labels, save_path=None):
    """
    绘制ROC曲线

    参数:
        detector: 贝叶斯检测器
        features: 测试特征
        labels: 真实标签
        save_path: 保存路径
    """
    # 获取后验概率
    proba = detector.predict_proba(features)

    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(labels, proba[:, 1])
    roc_auc = auc(fpr, tpr)

    # 绘制ROC曲线
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC曲线 (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='随机分类器')

    ax.set_xlabel('假阳性率 (FPR)', fontsize=12)
    ax.set_ylabel('真阳性率 (TPR)', fontsize=12)
    ax.set_title('ROC曲线', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # 设置坐标轴范围
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_likelihood_ratio(detector, features, labels, save_path=None):
    """
    绘制似然比分布图

    参数:
        detector: 贝叶斯检测器
        features: 测试特征
        labels: 真实标签
        save_path: 保存路径
    """
    # 计算似然比
    lr = detector.compute_likelihood_ratio(features)

    # 分离H0和H1的似然比
    lr_h0 = lr[labels == 0]
    lr_h1 = lr[labels == 1]

    # 绘制似然比分布
    fig, ax = plt.subplots(figsize=(10, 6))

    # 绘制直方图
    bins = np.linspace(0, np.percentile(lr, 99), 50)
    ax.hist(lr_h0, bins=bins, alpha=0.5, color='blue', label='H0 (数字0)', density=True)
    ax.hist(lr_h1, bins=bins, alpha=0.5, color='red', label='H1 (数字1)', density=True)

    # 绘制判决阈值
    threshold = detector.prior_h0 / detector.prior_h1
    ax.axvline(x=threshold, color='green', linestyle='--', linewidth=2, label=f'阈值 = {threshold:.2f}')

    ax.set_xlabel('似然比 L(x)', fontsize=12)
    ax.set_ylabel('概率密度', fontsize=12)
    ax.set_title('似然比分布', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_test_samples(images, true_labels, predictions, save_path=None):
    """
    绘制测试样本及预测结果

    参数:
        images: 图像数组
        true_labels: 真实标签
        predictions: 预测标签
        save_path: 保存路径
    """
    n_samples = len(images)
    n_cols = 10
    n_rows = (n_samples + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3 * n_rows))

    # 确保axes是二维数组
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_samples):
        row = i // n_cols
        col = i % n_cols

        ax = axes[row, col]
        ax.imshow(images[i], cmap='gray')
        ax.axis('off')

        # 设置标题：真实标签和预测标签
        true_label = 'H0' if true_labels[i] == 0 else 'H1'
        pred_label = 'H0' if predictions[i] == 0 else 'H1'

        # 如果预测正确，显示绿色；否则显示红色
        color = 'green' if true_labels[i] == predictions[i] else 'red'
        ax.set_title(f'T:{true_label}\nP:{pred_label}', fontsize=8, color=color)

    # 隐藏多余的子图
    for i in range(n_samples, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')

    plt.suptitle('测试样本及预测结果（T:真实标签, P:预测标签）', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_sample_images(images, labels, n_samples=10, save_path=None):
    """
    绘制样本图像

    参数:
        images: 图像数组
        labels: 标签数组
        n_samples: 每类显示的样本数
        save_path: 保存路径
    """
    # 获取H0和H1的样本
    h0_images = images[labels == 0][:n_samples]
    h1_images = images[labels == 1][:n_samples]

    fig, axes = plt.subplots(2, n_samples, figsize=(15, 4))

    # 绘制H0样本
    for i in range(n_samples):
        axes[0, i].imshow(h0_images[i], cmap='gray')
        axes[0, i].axis('off')
        axes[0, i].set_title(f'H0-{i+1}', fontsize=8)

    # 绘制H1样本
    for i in range(n_samples):
        axes[1, i].imshow(h1_images[i], cmap='gray')
        axes[1, i].axis('off')
        axes[1, i].set_title(f'H1-{i+1}', fontsize=8)

    axes[0, 0].set_ylabel('数字0', fontsize=12)
    axes[1, 0].set_ylabel('数字1', fontsize=12)

    plt.suptitle('样本图像展示', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    # 测试可视化模块
    print("测试可视化模块...")

    # 创建测试数据
    np.random.seed(42)
    n_samples = 100
    n_regions = 16

    # 模拟PDF数据
    pdf_data = {}
    for region_idx in range(n_regions):
        pdf_data[region_idx] = {
            0: {
                'x': np.linspace(0, 10, 200),
                'pdf': np.exp(-0.5 * (np.linspace(0, 10, 200) - 3)**2),
                'data': np.random.randn(n_samples) + 3
            },
            1: {
                'x': np.linspace(0, 10, 200),
                'pdf': np.exp(-0.5 * (np.linspace(0, 10, 200) - 6)**2),
                'data': np.random.randn(n_samples) + 6
            }
        }

    # 测试绘制单个区域PDF
    plot_region_pdf(pdf_data, 0)
    print("单个区域PDF图测试完成")
