# -*- coding: utf-8 -*-
"""
特征提取模块
功能：将28×28图像划分为4×4=16个区域（每个区域7×7像素），提取特征
"""

import numpy as np


def get_region_indices(grid_rows=4, grid_cols=4, image_size=28):
    """
    获取16个区域的索引

    参数:
        grid_rows: 行方向的格子数（4表示4行）
        grid_cols: 列方向的格子数（4表示4列）
        image_size: 图像大小（28表示28×28像素）

    返回:
        regions: 包含16个区域的列表，每个区域是(row_start, row_end, col_start, col_end)
    """
    # 计算每个格子的像素大小
    cell_height = image_size // grid_rows  # 28 // 4 = 7
    cell_width = image_size // grid_cols   # 28 // 4 = 7

    # 存储所有区域
    regions = []

    # 遍历4×4格子
    for i in range(grid_rows):
        for j in range(grid_cols):
            # 计算每个格子的像素范围
            row_start = i * cell_height
            row_end = (i + 1) * cell_height
            col_start = j * cell_width
            col_end = (j + 1) * cell_width

            regions.append((row_start, row_end, col_start, col_end))

    return regions


def extract_features(images):
    """
    提取图像的16区域特征

    参数:
        images: 图像数据，形状为 (n_samples, 28, 28)

    返回:
        features: 特征矩阵，形状为 (n_samples, 16)
    """
    # 获取区域索引
    regions = get_region_indices(grid_rows=4, grid_cols=4, image_size=28)

    n_samples = images.shape[0]
    n_regions = len(regions)

    # 初始化特征矩阵
    features = np.zeros((n_samples, n_regions))

    # 对每个样本提取特征
    for i in range(n_samples):
        # 对每个区域计算像素和
        for j, (row_start, row_end, col_start, col_end) in enumerate(regions):
            # 提取区域内的像素
            region_pixels = images[i, row_start:row_end, col_start:col_end]

            # 计算区域像素和作为特征
            features[i, j] = np.sum(region_pixels)

    return features


def get_region_labels():
    """
    获取16个区域的标签（用于可视化）

    返回:
        labels: 区域标签列表
    """
    # 获取区域索引
    regions = get_region_indices(grid_rows=4, grid_cols=4, image_size=28)

    # 生成标签
    labels = []
    for i, (row_start, row_end, col_start, col_end) in enumerate(regions):
        # 计算区域中心的格子坐标
        grid_row = row_start // 7
        grid_col = col_start // 7
        labels.append(f"R{i+1}({grid_row},{grid_col})")

    return labels


def compute_region_pdf(features, labels=None, n_points=200):
    """
    计算每个区域的概率密度函数（使用核密度估计）

    参数:
        features: 特征矩阵，形状为 (n_samples, 16)
        labels: 标签数组，形状为 (n_samples,)
        n_points: PDF采样点数

    返回:
        pdf_data: 字典，包含每个区域的PDF数据
    """
    from scipy.stats import gaussian_kde

    n_regions = features.shape[1]

    # 如果没有提供标签，假设全部为同一类
    if labels is None:
        labels = np.zeros(features.shape[0], dtype=int)

    # 获取唯一标签
    unique_labels = np.unique(labels)

    # 存储PDF数据
    pdf_data = {}

    # 对每个区域计算PDF
    for region_idx in range(n_regions):
        region_data = {}

        # 对每个类别分别计算PDF
        for label in unique_labels:
            # 获取该类别的特征数据
            mask = labels == label
            region_features = features[mask, region_idx]

            # 使用核密度估计计算PDF
            kde = gaussian_kde(region_features)

            # 生成采样点
            x_min = np.min(region_features)
            x_max = np.max(region_features)
            x_range = x_max - x_min
            x_points = np.linspace(x_min - 0.1 * x_range, x_max + 0.1 * x_range, n_points)

            # 计算PDF值
            pdf_values = kde(x_points)

            region_data[label] = {
                'x': x_points,
                'pdf': pdf_values,
                'data': region_features
            }

        pdf_data[region_idx] = region_data

    return pdf_data


if __name__ == "__main__":
    # 测试特征提取功能
    print("测试特征提取模块...")

    # 创建测试图像
    test_images = np.random.rand(10, 28, 28)

    # 提取特征
    features = extract_features(test_images)
    print(f"特征矩阵形状: {features.shape}")

    # 获取区域标签
    labels = get_region_labels()
    print(f"区域标签: {labels}")

    # 测试PDF计算
    pdf_data = compute_region_pdf(features)
    print(f"PDF数据包含 {len(pdf_data)} 个区域")
