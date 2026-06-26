# -*- coding: utf-8 -*-
"""
数据加载与预处理模块
功能：加载MNIST数据集，筛选数字0和1，划分训练集和测试集
"""

import numpy as np
from tensorflow.keras.datasets import mnist


def load_mnist_data():
    """
    加载MNIST数据集

    返回:
        (x_train, y_train): 训练集图像和标签
        (x_test, y_test): 测试集图像和标签
    """
    # 加载MNIST数据集
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    return (x_train, y_train), (x_test, y_test)


def filter_digits(x, y, digit1, digit2):
    """
    筛选指定数字的数据

    参数:
        x: 图像数据
        y: 标签数据
        digit1: 第一个数字
        digit2: 第二个数字

    返回:
        x_filtered: 筛选后的图像
        y_filtered: 筛选后的标签
    """
    # 创建布尔掩码，选择digit1或digit2的数据
    mask = (y == digit1) | (y == digit2)

    # 应用掩码筛选数据
    x_filtered = x[mask]
    y_filtered = y[mask]

    return x_filtered, y_filtered


def normalize_data(x):
    """
    数据归一化处理

    参数:
        x: 图像数据，形状为 (n_samples, 28, 28)

    返回:
        x_normalized: 归一化后的数据，范围[0, 1]
    """
    # 将像素值从[0, 255]归一化到[0, 1]
    x_normalized = x.astype(np.float32) / 255.0

    return x_normalized


def prepare_data(digit1=0, digit2=1):
    """
    准备训练和测试数据

    参数:
        digit1: 第一个数字（默认0）
        digit2: 第二个数字（默认1）

    返回:
        train_data: (x_train, y_train) 训练数据
        test_data: (x_test, y_test) 测试数据
    """
    # 加载原始MNIST数据
    (x_train, y_train), (x_test, y_test) = load_mnist_data()

    # 筛选指定数字
    x_train, y_train = filter_digits(x_train, y_train, digit1, digit2)
    x_test, y_test = filter_digits(x_test, y_test, digit1, digit2)

    # 数据归一化
    x_train = normalize_data(x_train)
    x_test = normalize_data(x_test)

    # 将标签转换为二分类标签：digit1 -> 0, digit2 -> 1
    y_train = (y_train == digit2).astype(np.int32)
    y_test = (y_test == digit2).astype(np.int32)

    return (x_train, y_train), (x_test, y_test)


def select_test_samples(x_test, y_test, n_samples=10):
    """
    从测试集中选择指定数量的样本用于手写测试

    参数:
        x_test: 测试集图像
        y_test: 测试集标签
        n_samples: 每个数字选择的样本数

    返回:
        x_selected: 选择的图像
        y_selected: 选择的标签
        indices: 选择的索引
    """
    # 分别获取数字0和1的索引
    indices_0 = np.where(y_test == 0)[0]
    indices_1 = np.where(y_test == 1)[0]

    # 随机选择指定数量的样本
    np.random.seed(42)  # 设置随机种子以保证可重复性
    selected_0 = np.random.choice(indices_0, n_samples, replace=False)
    selected_1 = np.random.choice(indices_1, n_samples, replace=False)

    # 合并索引
    indices = np.concatenate([selected_0, selected_1])

    # 获取对应的图像和标签
    x_selected = x_test[indices]
    y_selected = y_test[indices]

    return x_selected, y_selected, indices


if __name__ == "__main__":
    # 测试数据加载功能
    print("正在加载MNIST数据集...")
    (x_train, y_train), (x_test, y_test) = prepare_data(digit1=0, digit2=1)

    print(f"训练集大小: {x_train.shape[0]}")
    print(f"测试集大小: {x_test.shape[0]}")
    print(f"图像形状: {x_train.shape[1:]}")
    print(f"训练集标签分布: 0={np.sum(y_train==0)}, 1={np.sum(y_train==1)}")
    print(f"测试集标签分布: 0={np.sum(y_test==0)}, 1={np.sum(y_test==1)}")

    # 测试样本选择
    x_sel, y_sel, idx = select_test_samples(x_test, y_test, n_samples=10)
    print(f"\n选择的测试样本数: {len(x_sel)}")
    print(f"选择的标签: {y_sel}")
