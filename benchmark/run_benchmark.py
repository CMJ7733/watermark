#!/usr/bin/env python3
"""
完整的盲水印系统性能与鲁棒性评估
测试27个场景的攻击鲁棒性
"""
import os
import sys
import time
import numpy as np
import cv2
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from blind_watermark import WaterMark
from blind_watermark.att import *
from benchmark.evaluation import calculate_psnr, calculate_ssim, calculate_ber, calculate_nc

class BenchmarkRunner:
    def __init__(self, test_image_path='examples/output/embedded.png', watermark_text='测试水印2024'):
        self.test_image_path = test_image_path
        self.watermark_text = watermark_text
        self.bwm = WaterMark(password_wm=1, password_img=1)
        self.results = []

    def run_full_benchmark(self):
        """运行完整的27场景测试"""
        print("="*60)
        print("盲水印系统完整评估 - 27场景测试")
        print("="*60)

        # 读取原始图像
        ori_img = cv2.imread(self.test_image_path)
        if ori_img is None:
            print(f"错误：无法读取图像 {self.test_image_path}")
            return

        print(f"测试图像: {self.test_image_path}, 尺寸: {ori_img.shape}")

        # 嵌入水印
        self.bwm.read_wm(self.watermark_text, mode='str')
        print(f"嵌入水印: {self.watermark_text}")

        embed_start = time.time()
        bwm_img = self.bwm.embed(ori_img)
        embed_time = time.time() - embed_start
        print(f"嵌入耗时: {embed_time:.3f}秒")

        # 计算基础指标
        psnr_base = calculate_psnr(ori_img, bwm_img)
        ssim_base = calculate_ssim(ori_img, bwm_img)
        print(f"水印图像质量 - PSNR: {psnr_base:.2f}dB, SSIM: {ssim_base:.4f}")
        print()

        # 定义27个测试场景
        test_scenarios = [
            # 1-4: JPEG压缩
            ('JPEG压缩', 'jpeg_compression_att', {'quality': 90}),
            ('JPEG压缩', 'jpeg_compression_att', {'quality': 75}),
            ('JPEG压缩', 'jpeg_compression_att', {'quality': 50}),
            ('JPEG压缩', 'jpeg_compression_att', {'quality': 25}),

            # 5-7: 高斯噪声
            ('高斯噪声', 'gaussian_att', {'sigma': 5}),
            ('高斯噪声', 'gaussian_att', {'sigma': 10}),
            ('高斯噪声', 'gaussian_att', {'sigma': 20}),

            # 8-10: 椒盐噪声
            ('椒盐噪声', 'salt_pepper_att', {'ratio': 0.01}),
            ('椒盐噪声', 'salt_pepper_att', {'ratio': 0.05}),
            ('椒盐噪声', 'salt_pepper_att', {'ratio': 0.1}),

            # 11-13: 高斯模糊
            ('高斯模糊', 'gaussian_blur_att', {'sigma': 0.5}),
            ('高斯模糊', 'gaussian_blur_att', {'sigma': 1.0}),
            ('高斯模糊', 'gaussian_blur_att', {'sigma': 2.0}),

            # 14-16: 中值滤波
            ('中值滤波', 'median_filter_att', {'kernel_size': 3}),
            ('中值滤波', 'median_filter_att', {'kernel_size': 5}),
            ('中值滤波', 'median_filter_att', {'kernel_size': 7}),

            # 17-20: 缩放
            ('缩放', 'resize_att', {'out_shape': (0.5, 0.5)}),
            ('缩放', 'resize_att', {'out_shape': (0.75, 0.75)}),
            ('缩放', 'resize_att', {'out_shape': (1.5, 1.5)}),
            ('缩放', 'resize_att', {'out_shape': (2.0, 2.0)}),

            # 21-24: 旋转
            ('旋转', 'rot_att', {'angle': 15}),
            ('旋转', 'rot_att', {'angle': 30}),
            ('旋转', 'rot_att', {'angle': 45}),
            ('旋转', 'rot_att', {'angle': 90}),

            # 25: 锐化
            ('锐化', 'sharpen_att', {}),

            # 26: 亮度调整
            ('亮度调整', 'bright_att', {'ratio': 0.8}),

            # 27: 组合攻击
            ('组合攻击', 'combined_attack_chain', {}),
        ]

        print("开始测试...")
        for i, (attack_name, attack_func, attack_params) in enumerate(test_scenarios, 1):
            self.test_single_attack(
                i, attack_name, attack_func, attack_params,
                bwm_img, ori_img
            )

        # 生成报告
        self.generate_report()

    def test_single_attack(self, idx, attack_name, attack_func_name, params, bwm_img, ori_img):
        """测试单个攻击场景"""
        # 获取攻击函数
        attack_func = globals()[attack_func_name]

        # 构造参数字符串
        param_str = ', '.join([f'{k}={v}' for k, v in params.items()])
        test_label = f"{attack_name}({param_str})" if params else attack_name

        try:
            # 应用攻击
            attack_start = time.time()
            attacked_img = attack_func(input_img=bwm_img.copy(), **params)
            attack_time = time.time() - attack_start

            # 提取水印
            extract_start = time.time()
            wm_extract = self.bwm.extract(attacked_img)
            extract_time = time.time() - extract_start

            # 计算指标
            original_wm = np.array(list(self.watermark_text.encode('utf-8')))
            extracted_wm = np.array(list(wm_extract.encode('utf-8'))) if isinstance(wm_extract, str) else wm_extract

            # 确保长度一致
            min_len = min(len(original_wm), len(extracted_wm))
            ber = calculate_ber(original_wm[:min_len], extracted_wm[:min_len])

            # 图像质量
            psnr = calculate_psnr(ori_img, attacked_img)
            ssim = calculate_ssim(ori_img, attacked_img)

            # 记录结果
            result = {
                'index': idx,
                'attack': test_label,
                'ber': ber,
                'psnr': psnr,
                'ssim': ssim,
                'attack_time': attack_time,
                'extract_time': extract_time,
                'success': ber < 0.15  # BER < 15%认为成功
            }
            self.results.append(result)

            # 打印结果
            status = "✓" if result['success'] else "✗"
            print(f"[{idx:2d}/27] {status} {test_label:30s} | BER: {ber:5.1%} | PSNR: {psnr:5.1f}dB | SSIM: {ssim:.3f}")

        except Exception as e:
            print(f"[{idx:2d}/27] ✗ {test_label:30s} | 错误: {str(e)}")
            self.results.append({
                'index': idx,
                'attack': test_label,
                'error': str(e),
                'success': False
            })

    def generate_report(self):
        """生成测试报告"""
        print()
        print("="*60)
        print("测试报告总结")
        print("="*60)

        successful = [r for r in self.results if r.get('success', False)]
        print(f"成功率: {len(successful)}/{len(self.results)} ({len(successful)/len(self.results)*100:.1f}%)")

        # 统计各类攻击
        attack_types = {}
        for r in self.results:
            attack = r['attack'].split('(')[0]
            if attack not in attack_types:
                attack_types[attack] = {'total': 0, 'success': 0, 'ber_sum': 0}
            attack_types[attack]['total'] += 1
            if r.get('success', False):
                attack_types[attack]['success'] += 1
            if 'ber' in r:
                attack_types[attack]['ber_sum'] += r['ber']

        print()
        print("各类攻击统计:")
        for attack, stats in sorted(attack_types.items()):
            avg_ber = stats['ber_sum'] / stats['total'] if stats['total'] > 0 else 0
            print(f"  {attack:12s}: {stats['success']}/{stats['total']} 成功, 平均BER: {avg_ber:5.1%}")

        # 性能统计
        if any('extract_time' in r for r in self.results):
            avg_extract = np.mean([r['extract_time'] for r in self.results if 'extract_time' in r])
            print(f"\n平均提取时间: {avg_extract:.3f}秒")

        print("="*60)

if __name__ == '__main__':
    runner = BenchmarkRunner()
    runner.run_full_benchmark()
