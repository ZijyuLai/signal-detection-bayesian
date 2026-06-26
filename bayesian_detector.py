# -*- coding: utf-8 -*-
"""
贝叶斯检测器模块
功能：实现基于核密度估计的贝叶斯检测
"""

import numpy as np
from scipy.stats import gaussian_kde


class BayesianDetector:
    """
    贝叶斯检测器类

    实现最小错误率贝叶斯检测：
    - H0: 数字为digit1（标签0）
    - H1: 数字为digit2（标签1）
    - 判决规则：选择后验概率更大的假设
    """

    def __init__(self):
        """初始化贝叶斯检测器"""
        # 存储每个区域的KDE估计器
        self.kde_h0 = []  # H0假设的KDE
        self.kde_h1 = []  # H1假设的KDE

        # 先验概率
        self.prior_h0 = 0.5  # P(H0)
        self.prior_h1 = 0.5  # P(H1)

        # 区域数量
        self.n_regions = 16

    def fit(self, features, labels):
        """
        训练贝叶斯检测器

        参数:
            features: 训练特征，形状为 (n_samples, 16)
            labels: 训练标签，形状为 (n_samples,)，0表示H0，1表示H1
        """
        # 分离H0和H1的数据
        features_h0 = features[labels == 0]
        features_h1 = features[labels == 1]

        # 计算先验概率
        n_h0 = len(features_h0)
        n_h1 = len(features_h1)
        self.prior_h0 = n_h0 / (n_h0 + n_h1)
        self.prior_h1 = n_h1 / (n_h0 + n_h1)

        # 对每个区域训练KDE
        self.kde_h0 = []
        self.kde_h1 = []

        for region_idx in range(self.n_regions):
            # 获取该区域的特征
            region_h0 = features_h0[:, region_idx]
            region_h1 = features_h1[:, region_idx]

            # 使用核密度估计
            kde_h0 = gaussian_kde(region_h0)
            kde_h1 = gaussian_kde(region_h1)

            self.kde_h0.append(kde_h0)
            self.kde_h1.append(kde_h1)

    def compute_likelihood_ratio(self, features):
        """
        计算似然比

        参数:
            features: 测试特征，形状为 (n_samples, 16)

        返回:
            likelihood_ratio: 似然比，形状为 (n_samples,)
        """
        n_samples = features.shape[0]

        # 初始化似然比
        likelihood_ratio = np.ones(n_samples)

        # 对每个区域累加对数似然比
        for region_idx in range(self.n_regions):
            # 获取该区域的特征
            region_features = features[:, region_idx]

            # 计算似然函数值
            pdf_h0 = self.kde_h0[region_idx](region_features)
            pdf_h1 = self.kde_h1[region_idx](region_features)

            # 避免除零错误
            pdf_h0 = np.maximum(pdf_h0, 1e-10)
            pdf_h1 = np.maximum(pdf_h1, 1e-10)

            # 累加对数似然比
            likelihood_ratio *= pdf_h1 / pdf_h0

        return likelihood_ratio

    def predict(self, features):
        """
        进行贝叶斯判决

        参数:
            features: 测试特征，形状为 (n_samples, 16)

        返回:
            predictions: 预测结果，0表示H0，1表示H1
        """
        # 计算似然比
        likelihood_ratio = self.compute_likelihood_ratio(features)

        # 计算判决阈值（等先验时为1）
        threshold = self.prior_h0 / self.prior_h1

        # 贝叶斯判决：似然比 > 阈值时选择H1
        predictions = (likelihood_ratio > threshold).astype(int)

        return predictions

    def predict_proba(self, features):
        """
        计算后验概率

        参数:
            features: 测试特征，形状为 (n_samples, 16)

        返回:
            probabilities: 后验概率，形状为 (n_samples, 2)
        """
        # 计算似然比
        likelihood_ratio = self.compute_likelihood_ratio(features)

        # 计算后验概率
        # P(H1|x) = L(x) * P(H1) / (L(x) * P(H1) + P(H0))
        posterior_h1 = (likelihood_ratio * self.prior_h1) / \
                       (likelihood_ratio * self.prior_h1 + self.prior_h0)
        posterior_h0 = 1 - posterior_h1

        # 组合为概率数组
        probabilities = np.column_stack([posterior_h0, posterior_h1])

        return probabilities

    def evaluate(self, features, labels):
        """
        评估检测器性能

        参数:
            features: 测试特征
            labels: 真实标签

        返回:
            metrics: 性能指标字典
        """
        # 进行预测
        predictions = self.predict(features)

        # 计算混淆矩阵
        tp = np.sum((predictions == 1) & (labels == 1))  # 真阳性
        tn = np.sum((predictions == 0) & (labels == 0))  # 真阴性
        fp = np.sum((predictions == 1) & (labels == 0))  # 假阳性
        fn = np.sum((predictions == 0) & (labels == 1))  # 假阴性

        # 计算性能指标
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # 错误率
        error_rate = 1 - accuracy

        metrics = {
            'accuracy': accuracy,
            'error_rate': error_rate,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': np.array([[tn, fp], [fn, tp]]),
            'predictions': predictions,
            'true_labels': labels
        }

        return metrics


if __name__ == "__main__":
    # 测试贝叶斯检测器
    print("测试贝叶斯检测器...")

    # 创建测试数据
    np.random.seed(42)
    n_samples = 100
    n_regions = 16

    # 模拟H0和H1的特征
    features_h0 = np.random.randn(n_samples, n_regions) + 2
    features_h1 = np.random.randn(n_samples, n_regions) + 4

    features = np.vstack([features_h0, features_h1])
    labels = np.array([0] * n_samples + [1] * n_samples)

    # 创建并训练检测器
    detector = BayesianDetector()
    detector.fit(features, labels)

    # 进行预测
    predictions = detector.predict(features)

    # 评估性能
    metrics = detector.evaluate(features, labels)
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"错误率: {metrics['error_rate']:.4f}")
    print(f"混淆矩阵:\n{metrics['confusion_matrix']}")
