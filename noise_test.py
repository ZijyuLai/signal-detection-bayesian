# -*- coding: utf-8 -*-
"""
噪声测试模块
功能：在椒盐噪声和模糊噪声条件下测试检测器性能
"""

import numpy as np
import cv2
from data_loader import prepare_data, select_test_samples
from feature_extraction import extract_features, compute_region_pdf, get_region_labels
from bayesian_detector import BayesianDetector
from visualization import (
    plot_confusion_matrix, plot_test_samples, plot_all_region_pdfs
)
import os
import sys


def add_salt_pepper_noise(image, amount=0.02, salt_vs_pepper=0.5):
    """
    添加椒盐噪声

    参数:
        image: 输入图像 (28, 28)，值范围 [0, 1]
        amount: 噪声比例
        salt_vs_pepper: 盐噪声占比

    返回:
        noisy_image: 添加噪声后的图像
    """
    # 复制图像
    noisy = np.copy(image)

    # 盐噪声（白色）：置为最大值1
    num_salt = int(np.ceil(amount * image.size * salt_vs_pepper))
    salt_coords = [np.random.randint(0, i, num_salt) for i in image.shape]
    noisy[tuple(salt_coords)] = 1.0

    # 椒噪声（黑色）：置为0
    num_pepper = int(np.ceil(amount * image.size * (1 - salt_vs_pepper)))
    pepper_coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
    noisy[tuple(pepper_coords)] = 0.0

    return noisy


def add_gaussian_blur(image, kernel_size=3, sigma=1.0):
    """
    添加高斯模糊

    参数:
        image: 输入图像 (28, 28)，值范围 [0, 1]
        kernel_size: 核大小
        sigma: 标准差

    返回:
        blurred: 模糊后的图像
    """
    # 使用OpenCV进行高斯模糊
    blurred = cv2.GaussianBlur(image.astype(np.float32), (kernel_size, kernel_size), sigma)

    return blurred


def test_with_noise(detector, x_test, y_test, noise_type='salt_pepper', noise_params=None):
    """
    在噪声条件下测试检测器

    参数:
        detector: 训练好的检测器
        x_test: 测试图像
        y_test: 测试标签
        noise_type: 噪声类型
        noise_params: 噪声参数

    返回:
        metrics: 性能指标
        noisy_images: 噪声图像
        predictions: 预测结果
    """
    # 默认参数
    if noise_params is None:
        if noise_type == 'salt_pepper':
            noise_params = {'amount': 0.05, 'salt_vs_pepper': 0.5}
        elif noise_type == 'gaussian_blur':
            noise_params = {'kernel_size': 3, 'sigma': 1.0}

    # 添加噪声
    noisy_images = np.zeros_like(x_test)
    for i in range(len(x_test)):
        if noise_type == 'salt_pepper':
            noisy_images[i] = add_salt_pepper_noise(x_test[i], **noise_params)
        elif noise_type == 'gaussian_blur':
            noisy_images[i] = add_gaussian_blur(x_test[i], **noise_params)
        else:
            noisy_images[i] = x_test[i]

    # 提取特征
    noisy_features = extract_features(noisy_images)

    # 预测
    predictions = detector.predict(noisy_features)

    # 评估
    metrics = detector.evaluate(noisy_features, y_test)

    return metrics, noisy_images, predictions


def main():
    """
    主函数：运行噪声测试
    """
    print("=" * 60)
    print("噪声鲁棒性测试")
    print("=" * 60)

    # 加载数据
    print("\n加载MNIST数据集...")
    (x_train, y_train), (x_test, y_test) = prepare_data(digit1=0, digit2=1)

    # 提取训练特征并训练检测器
    print("训练贝叶斯检测器...")
    train_features = extract_features(x_train)
    detector = BayesianDetector()
    detector.fit(train_features, y_train)

    # 创建结果目录
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    noise_dir = os.path.join(results_dir, "noise_test")
    os.makedirs(noise_dir, exist_ok=True)

    # 原数据集基线性能
    print("\n基线性能（无噪声）：")
    test_features = extract_features(x_test)
    base_metrics = detector.evaluate(test_features, y_test)
    print(f"准确率: {base_metrics['accuracy']:.4f}")

    # 选取测试样本
    x_selected, y_selected, _ = select_test_samples(x_test, y_test, n_samples=10)

    # ============================================
    # 椒盐噪声测试
    # ============================================
    print("\n" + "=" * 40)
    print("椒盐噪声测试")
    print("=" * 40)

    sp_amounts = [0.02, 0.05, 0.1, 0.15]

    for amount in sp_amounts:
        # 测试
        noise_params = {'amount': amount, 'salt_vs_pepper': 0.5}
        metrics, noisy_imgs, preds = test_with_noise(
            detector, x_test, y_test, 'salt_pepper', noise_params
        )

        print(f"椒盐噪声比例={amount:.2f}: 准确率={metrics['accuracy']:.4f}, "
              f"错误率={metrics['error_rate']:.4f}")

        # 保存混淆矩阵
        save_path = os.path.join(noise_dir, f"sp_{amount:.2f}_confusion.png")
        plot_confusion_matrix(metrics['confusion_matrix'], save_path=save_path)

    # 对选定样本做椒盐噪声测试
    sp_noisy_selected = np.zeros_like(x_selected)
    for i in range(len(x_selected)):
        sp_noisy_selected[i] = add_salt_pepper_noise(
            x_selected[i], amount=0.05, salt_vs_pepper=0.5
        )

    sp_features = extract_features(sp_noisy_selected)
    sp_preds = detector.predict(sp_features)

    sp_correct = np.sum(sp_preds == y_selected)
    print(f"选定样本（椒盐0.05）：正确{sp_correct}/20个")

    # 保存噪声样本图
    save_path = os.path.join(noise_dir, "salt_pepper_samples.png")
    plot_test_samples(sp_noisy_selected, y_selected, sp_preds, save_path=save_path)

    # ============================================
    # 高斯模糊测试
    # ============================================
    print("\n" + "=" * 40)
    print("高斯模糊测试")
    print("=" * 40)

    blur_sigmas = [0.5, 1.0, 1.5, 2.0]

    for sigma in blur_sigmas:
        # 测试
        noise_params = {'kernel_size': 3, 'sigma': sigma}
        metrics, noisy_imgs, preds = test_with_noise(
            detector, x_test, y_test, 'gaussian_blur', noise_params
        )

        print(f"高斯模糊 sigma={sigma:.1f}: 准确率={metrics['accuracy']:.4f}, "
              f"错误率={metrics['error_rate']:.4f}")

        # 保存混淆矩阵
        save_path = os.path.join(noise_dir, f"blur_{sigma:.1f}_confusion.png")
        plot_confusion_matrix(metrics['confusion_matrix'], save_path=save_path)

    # 对选定样本做高斯模糊测试
    blur_noisy_selected = np.zeros_like(x_selected)
    for i in range(len(x_selected)):
        blur_noisy_selected[i] = add_gaussian_blur(
            x_selected[i], kernel_size=3, sigma=1.5
        )

    blur_features = extract_features(blur_noisy_selected)
    blur_preds = detector.predict(blur_features)

    blur_correct = np.sum(blur_preds == y_selected)
    print(f"选定样本（高斯模糊σ=1.5）：正确{blur_correct}/20个")

    # 保存噪声样本图
    save_path = os.path.join(noise_dir, "gaussian_blur_samples.png")
    plot_test_samples(blur_noisy_selected, y_selected, blur_preds, save_path=save_path)

    # ============================================
    # 生成噪声测试报告
    # ============================================
    print("\n生成噪声测试报告...")

    report_path = os.path.join(noise_dir, "noise_test_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("噪声鲁棒性测试报告\n")
        f.write("=" * 60 + "\n\n")

        f.write("一、椒盐噪声测试结果\n")
        f.write("-" * 30 + "\n")
        for amount in sp_amounts:
            noise_params = {'amount': amount, 'salt_vs_pepper': 0.5}
            metrics, _, _ = test_with_noise(
                detector, x_test, y_test, 'salt_pepper', noise_params
            )
            f.write(f"噪声比例={amount:.2f}:\n")
            f.write(f"  准确率: {metrics['accuracy']:.4f}\n")
            f.write(f"  错误率: {metrics['error_rate']:.4f}\n")
            f.write(f"  TN={metrics['confusion_matrix'][0,0]}, "
                    f"FP={metrics['confusion_matrix'][0,1]}, "
                    f"FN={metrics['confusion_matrix'][1,0]}, "
                    f"TP={metrics['confusion_matrix'][1,1]}\n\n")

        f.write("\n二、高斯模糊测试结果\n")
        f.write("-" * 30 + "\n")
        for sigma in blur_sigmas:
            noise_params = {'kernel_size': 3, 'sigma': sigma}
            metrics, _, _ = test_with_noise(
                detector, x_test, y_test, 'gaussian_blur', noise_params
            )
            f.write(f"模糊标准差={sigma:.1f}:\n")
            f.write(f"  准确率: {metrics['accuracy']:.4f}\n")
            f.write(f"  错误率: {metrics['error_rate']:.4f}\n")
            f.write(f"  TN={metrics['confusion_matrix'][0,0]}, "
                    f"FP={metrics['confusion_matrix'][0,1]}, "
                    f"FN={metrics['confusion_matrix'][1,0]}, "
                    f"TP={metrics['confusion_matrix'][1,1]}\n\n")

    print(f"噪声测试报告已保存到: {report_path}")
    print("\n所有噪声测试完成！")


if __name__ == "__main__":
    main()
