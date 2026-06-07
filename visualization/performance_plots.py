"""
性能对比可视化脚本
Performance Comparison Visualization

生成盲水印算法性能优化前后的对比图表
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib import rcParams
import platform

# 设置中文字体
def setup_chinese_font():
    """配置中文字体支持"""
    system = platform.system()
    if system == 'Darwin':  # macOS
        rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'Heiti SC']
    elif system == 'Windows':
        rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    else:  # Linux
        rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback']
    rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置绘图风格
sns.set_style("whitegrid")
setup_chinese_font()


def generate_speedup_chart(data=None, output_path='speedup_chart.png'):
    """
    生成优化加速比柱状图

    Args:
        data: dict, 格式为 {'操作名称': 加速比}，如 {'嵌入': 3.2, '提取': 2.8}
        output_path: str, 输出文件路径
    """
    if data is None:
        # 默认示例数据
        data = {
            '嵌入水印': 3.5,
            '提取水印': 2.8,
            '抗攻击测试': 4.2,
            '批量处理': 5.1
        }

    fig, ax = plt.subplots(figsize=(10, 6))

    operations = list(data.keys())
    speedups = list(data.values())
    colors = sns.color_palette("viridis", len(operations))

    bars = ax.bar(operations, speedups, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}x',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 添加基准线
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='基准线 (1x)')

    ax.set_xlabel('操作类型', fontsize=14, fontweight='bold')
    ax.set_ylabel('加速比 (倍)', fontsize=14, fontweight='bold')
    ax.set_title('盲水印算法优化加速比对比', fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"加速比图表已保存到: {output_path}")
    plt.close()


def generate_time_comparison(data=None, output_path='time_comparison.png'):
    """
    生成优化前后时间对比图

    Args:
        data: dict, 格式为 {'操作': {'优化前': 时间, '优化后': 时间}}
        output_path: str, 输出文件路径
    """
    if data is None:
        # 默认示例数据 (单位: 秒)
        data = {
            '嵌入水印\n(512x512)': {'优化前': 2.5, '优化后': 0.71},
            '提取水印\n(512x512)': {'优化前': 1.8, '优化后': 0.64},
            '嵌入水印\n(1024x1024)': {'优化前': 9.8, '优化后': 2.8},
            '提取水印\n(1024x1024)': {'优化前': 7.2, '优化后': 2.57}
        }

    fig, ax = plt.subplots(figsize=(12, 7))

    operations = list(data.keys())
    before = [data[op]['优化前'] for op in operations]
    after = [data[op]['优化后'] for op in operations]

    x = np.arange(len(operations))
    width = 0.35

    bars1 = ax.bar(x - width/2, before, width, label='优化前',
                   color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x + width/2, after, width, label='优化后',
                   color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.2)

    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}s',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xlabel('操作类型', fontsize=14, fontweight='bold')
    ax.set_ylabel('执行时间 (秒)', fontsize=14, fontweight='bold')
    ax.set_title('盲水印算法优化前后时间对比', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(operations, fontsize=11)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"时间对比图表已保存到: {output_path}")
    plt.close()


def generate_scalability_curve(data=None, output_path='scalability_curve.png'):
    """
    生成不同图像尺寸的性能曲线

    Args:
        data: dict, 格式为 {'方法名': {'尺寸': [尺寸列表], '时间': [时间列表]}}
        output_path: str, 输出文件路径
    """
    if data is None:
        # 默认示例数据
        sizes = [256, 512, 768, 1024, 1536, 2048]
        data = {
            '优化前': {
                '尺寸': sizes,
                '时间': [0.6, 2.5, 5.6, 9.8, 22.1, 39.2]
            },
            '优化后': {
                '尺寸': sizes,
                '时间': [0.18, 0.71, 1.6, 2.8, 6.3, 11.2]
            }
        }

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#FF6B6B', '#4ECDC4']
    markers = ['o', 's']

    for idx, (method, values) in enumerate(data.items()):
        sizes = values['尺寸']
        times = values['时间']
        ax.plot(sizes, times, marker=markers[idx], linewidth=2.5,
                markersize=8, label=method, color=colors[idx], alpha=0.8)

        # 添加数据点标签
        for x, y in zip(sizes, times):
            ax.annotate(f'{y:.2f}s', (x, y), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=9)

    ax.set_xlabel('图像尺寸 (像素)', fontsize=14, fontweight='bold')
    ax.set_ylabel('执行时间 (秒)', fontsize=14, fontweight='bold')
    ax.set_title('不同图像尺寸下的性能扩展性曲线', fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=12, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f'{s}x{s}' for s in sizes], rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"性能曲线图表已保存到: {output_path}")
    plt.close()


def generate_all_plots(output_dir='./'):
    """
    生成所有性能对比图表

    Args:
        output_dir: str, 输出目录路径
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("开始生成性能对比图表...")

    generate_speedup_chart(output_path=os.path.join(output_dir, 'speedup_chart.png'))
    generate_time_comparison(output_path=os.path.join(output_dir, 'time_comparison.png'))
    generate_scalability_curve(output_path=os.path.join(output_dir, 'scalability_curve.png'))

    print("\n所有图表生成完成!")


if __name__ == '__main__':
    # 生成所有图表到当前目录
    generate_all_plots('./')
