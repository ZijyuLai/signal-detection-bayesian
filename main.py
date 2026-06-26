# -*- coding: utf-8 -*-
"""
主程序模块
功能：整合所有模块，运行完整的贝叶斯检测流程
"""

import numpy as np
import os
import sys

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import prepare_data, select_test_samples
from feature_extraction import extract_features, compute_region_pdf, get_region_labels
from bayesian_detector import BayesianDetector
from visualization import (
    plot_all_region_pdfs, plot_confusion_matrix, plot_roc_curve,
    plot_likelihood_ratio, plot_test_samples, plot_sample_images, plot_region_pdf
)


def main():
    """
    主函数：运行完整的贝叶斯检测流程
    """
    print("=" * 60)
    print("信号检测与估计大作业：多维贝叶斯检测")
    print("学号后两位：1 和 0")
    print("=" * 60)

    # 创建结果目录
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'pdf_plots'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'confusion_matrix'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'test_results'), exist_ok=True)

    # ============================================
    # 步骤1：加载数据
    # ============================================
    print("\n[步骤1] 加载MNIST数据集...")
    (x_train, y_train), (x_test, y_test) = prepare_data(digit1=0, digit2=1)

    print(f"训练集大小: {x_train.shape[0]}")
    print(f"测试集大小: {x_test.shape[0]}")
    print(f"图像形状: {x_train.shape[1:]}")

    # 保存样本图像
    save_path = os.path.join(results_dir, 'test_results', 'sample_images.png')
    plot_sample_images(x_train, y_train, n_samples=10, save_path=save_path)
    print(f"样本图像已保存到: {save_path}")

    # ============================================
    # 步骤2：特征提取
    # ============================================
    print("\n[步骤2] 特征提取（16区域划分）...")

    # 提取训练集特征
    print("提取训练集特征...")
    train_features = extract_features(x_train)
    print(f"训练集特征形状: {train_features.shape}")

    # 提取测试集特征
    print("提取测试集特征...")
    test_features = extract_features(x_test)
    print(f"测试集特征形状: {test_features.shape}")

    # 获取区域标签
    region_labels = get_region_labels()
    print(f"区域标签: {region_labels[:5]}...（共{len(region_labels)}个区域）")

    # ============================================
    # 步骤3：计算PDF
    # ============================================
    print("\n[步骤3] 计算概率密度函数（PDF）...")

    # 计算训练集的PDF
    pdf_data = compute_region_pdf(train_features, y_train)

    # 绘制所有区域的PDF图
    save_dir = os.path.join(results_dir, 'pdf_plots')
    plot_all_region_pdfs(pdf_data, save_dir=save_dir)

    # 保存每个区域的单独PDF图
    for region_idx in range(16):
        save_path = os.path.join(save_dir, f'region_{region_idx + 1}_pdf.png')
        plot_region_pdf(pdf_data, region_idx, save_path=save_path)
    print(f"所有PDF图已保存到: {save_dir}")

    # ============================================
    # 步骤4：训练贝叶斯检测器
    # ============================================
    print("\n[步骤4] 训练贝叶斯检测器...")

    # 创建检测器
    detector = BayesianDetector()

    # 训练检测器
    detector.fit(train_features, y_train)
    print("检测器训练完成")

    # 输出先验概率
    print(f"先验概率 P(H0) = {detector.prior_h0:.4f}")
    print(f"先验概率 P(H1) = {detector.prior_h1:.4f}")

    # ============================================
    # 步骤5：测试集评估
    # ============================================
    print("\n[步骤5] 测试集评估...")

    # 评估检测器性能
    metrics = detector.evaluate(test_features, y_test)

    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"错误率: {metrics['error_rate']:.4f}")
    print(f"精确率: {metrics['precision']:.4f}")
    print(f"召回率: {metrics['recall']:.4f}")
    print(f"F1分数: {metrics['f1']:.4f}")

    # 绘制混淆矩阵
    save_path = os.path.join(results_dir, 'confusion_matrix', 'confusion_matrix.png')
    plot_confusion_matrix(metrics['confusion_matrix'], save_path=save_path)
    print(f"混淆矩阵已保存到: {save_path}")

    # 绘制ROC曲线
    save_path = os.path.join(results_dir, 'confusion_matrix', 'roc_curve.png')
    plot_roc_curve(detector, test_features, y_test, save_path=save_path)
    print(f"ROC曲线已保存到: {save_path}")

    # 绘制似然比分布
    save_path = os.path.join(results_dir, 'confusion_matrix', 'likelihood_ratio.png')
    plot_likelihood_ratio(detector, test_features, y_test, save_path=save_path)
    print(f"似然比分布图已保存到: {save_path}")

    # ============================================
    # 步骤6：手写数字测试
    # ============================================
    print("\n[步骤6] 手写数字测试（从测试集选取20个样本）...")

    # 选取测试样本
    x_selected, y_selected, indices = select_test_samples(x_test, y_test, n_samples=10)

    # 提取特征
    selected_features = extract_features(x_selected)

    # 进行预测
    predictions = detector.predict(selected_features)

    # 计算测试结果
    correct = np.sum(predictions == y_selected)
    wrong = len(predictions) - correct

    print(f"测试样本数: {len(predictions)}")
    print(f"正确分类: {correct}")
    print(f"错误分类: {wrong}")
    print(f"准确率: {correct / len(predictions):.4f}")

    # 绘制测试样本及预测结果
    save_path = os.path.join(results_dir, 'test_results', 'test_predictions.png')
    plot_test_samples(x_selected, y_selected, predictions, save_path=save_path)
    print(f"测试结果图已保存到: {save_path}")

    # ============================================
    # 步骤7：生成测试报告
    # ============================================
    print("\n[步骤7] 生成测试报告...")

    # 创建测试报告
    report_path = os.path.join(results_dir, 'test_results', 'test_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("信号检测与估计大作业 - 测试报告\n")
        f.write("学号后两位：1 和 0\n")
        f.write("=" * 60 + "\n\n")

        f.write("一、数据集信息\n")
        f.write(f"训练集大小: {x_train.shape[0]}\n")
        f.write(f"测试集大小: {x_test.shape[0]}\n")
        f.write(f"图像尺寸: {x_train.shape[1]}×{x_train.shape[2]}\n\n")

        f.write("二、特征提取\n")
        f.write("区域划分: 28×28图像划分为7×7格子\n")
        f.write("有效区域数: 16个（去除4个角落）\n")
        f.write("特征类型: 每个区域的像素和\n\n")

        f.write("三、检测器性能\n")
        f.write(f"准确率: {metrics['accuracy']:.4f}\n")
        f.write(f"错误率: {metrics['error_rate']:.4f}\n")
        f.write(f"精确率: {metrics['precision']:.4f}\n")
        f.write(f"召回率: {metrics['recall']:.4f}\n")
        f.write(f"F1分数: {metrics['f1']:.4f}\n\n")

        f.write("四、混淆矩阵\n")
        f.write(f"真阴性 (TN): {metrics['confusion_matrix'][0, 0]}\n")
        f.write(f"假阳性 (FP): {metrics['confusion_matrix'][0, 1]}\n")
        f.write(f"假阴性 (FN): {metrics['confusion_matrix'][1, 0]}\n")
        f.write(f"真阳性 (TP): {metrics['confusion_matrix'][1, 1]}\n\n")

        f.write("五、手写数字测试结果\n")
        f.write(f"测试样本数: {len(predictions)}\n")
        f.write(f"正确分类: {correct}\n")
        f.write(f"错误分类: {wrong}\n")
        f.write(f"准确率: {correct / len(predictions):.4f}\n\n")

        f.write("六、详细测试结果\n")
        f.write("序号\t真实标签\t预测标签\t结果\n")
        for i in range(len(predictions)):
            true_label = 'H0' if y_selected[i] == 0 else 'H1'
            pred_label = 'H0' if predictions[i] == 0 else 'H1'
            result = '正确' if y_selected[i] == predictions[i] else '错误'
            f.write(f"{i+1}\t{true_label}\t\t{pred_label}\t\t{result}\n")

    print(f"测试报告已保存到: {report_path}")

    # ============================================
    # 完成
    # ============================================
    print("\n" + "=" * 60)
    print("所有任务完成！")
    print("=" * 60)
    print("\n结果文件位置:")
    print(f"  - PDF图: {os.path.join(results_dir, 'pdf_plots')}")
    print(f"  - 混淆矩阵: {os.path.join(results_dir, 'confusion_matrix')}")
    print(f"  - 测试结果: {os.path.join(results_dir, 'test_results')}")


if __name__ == "__main__":
    main()
