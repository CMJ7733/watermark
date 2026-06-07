"""
鲁棒性热力图可视化脚本
用于生成攻击类型与强度的BER热力图、对比表格和攻击成功率饼图
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def generate_robustness_heatmap(
    data: Dict[str, Dict[str, float]],
    output_path: str,
    title: str = "鲁棒性热力图",
    cmap: str = "RdYlGn_r",
    figsize: Tuple[int, int] = (12, 8),
    annot: bool = True,
    fmt: str = ".3f",
    vmin: float = 0.0,
    vmax: float = 0.5
) -> None:
    """
    生成攻击类型与强度的BER热力图

    参数:
        data: 嵌套字典 {攻击类型: {攻击强度: BER值}}
        output_path: 输出文件路径
        title: 图表标题
        cmap: 颜色映射 (RdYlGn_r: 红色=高BER/脆弱, 绿色=低BER/鲁棒)
        figsize: 图表尺寸
        annot: 是否显示数值标注
        fmt: 数值格式
        vmin: 最小值
        vmax: 最大值
    """
    # 转换为DataFrame
    df = pd.DataFrame(data).T

    # 确保列按数值排序
    try:
        df = df.reindex(sorted(df.columns, key=lambda x: float(x) if isinstance(x, str) and x.replace('.', '').isdigit() else x))
    except:
        pass

    # 创建图表
    plt.figure(figsize=figsize)

    # 生成热力图
    ax = sns.heatmap(
        df,
        annot=annot,
        fmt=fmt,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={'label': 'BER (误码率)'},
        linewidths=0.5,
        linecolor='gray'
    )

    plt.title(title, fontsize=16, pad=20)
    plt.xlabel('攻击强度', fontsize=12)
    plt.ylabel('攻击类型', fontsize=12)
    plt.tight_layout()

    # 保存图表
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"热力图已保存到: {output_path}")


def generate_comparison_table(
    data: Dict[str, Dict[str, float]],
    output_path: str,
    title: str = "水印方法鲁棒性对比",
    figsize: Tuple[int, int] = (14, 6),
    highlight_best: bool = True
) -> None:
    """
    生成与其他方法的对比表格

    参数:
        data: 嵌套字典 {方法名称: {攻击类型: BER值}}
        output_path: 输出文件路径
        title: 表格标题
        figsize: 图表尺寸
        highlight_best: 是否高亮最佳结果
    """
    # 转换为DataFrame
    df = pd.DataFrame(data).T

    # 添加平均值列
    df['平均BER'] = df.mean(axis=1)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('tight')
    ax.axis('off')

    # 创建表格
    table_data = []
    for idx, row in df.iterrows():
        table_data.append([idx] + [f"{val:.4f}" for val in row])

    headers = ['方法'] + list(df.columns)

    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc='center',
        loc='center',
        colWidths=[0.15] + [0.12] * len(df.columns)
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # 样式设置
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 高亮最佳结果
    if highlight_best:
        for col_idx, col in enumerate(df.columns):
            min_val = df[col].min()
            for row_idx, val in enumerate(df[col]):
                if val == min_val:
                    table[(row_idx + 1, col_idx + 1)].set_facecolor('#C8E6C9')

    plt.title(title, fontsize=16, pad=20)
    plt.tight_layout()

    # 保存图表
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"对比表格已保存到: {output_path}")


def generate_attack_success_rate(
    data: Dict[str, int],
    output_path: str,
    title: str = "攻击成功率分布",
    threshold: float = 0.1,
    figsize: Tuple[int, int] = (10, 8),
    colors: Optional[List[str]] = None,
    explode: Optional[List[float]] = None
) -> None:
    """
    生成各类攻击成功率饼图

    参数:
        data: 字典 {攻击类型: 成功次数} 或 {攻击类型: BER值}
        output_path: 输出文件路径
        title: 图表标题
        threshold: BER阈值，超过此值视为攻击成功
        figsize: 图表尺寸
        colors: 自定义颜色列表
        explode: 突出显示的扇区
    """
    # 判断数据类型并转换
    if all(isinstance(v, (int, float)) and v <= 1.0 for v in data.values()):
        # 假设是BER值，转换为成功率
        success_data = {k: 1 if v > threshold else 0 for k, v in data.items()}
        labels = list(success_data.keys())
        sizes = list(success_data.values())
    else:
        # 假设是次数
        labels = list(data.keys())
        sizes = list(data.values())

    # 默认颜色
    if colors is None:
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))

    # 默认突出显示
    if explode is None:
        explode = [0.05] * len(labels)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制饼图
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        explode=explode,
        shadow=True
    )

    # 设置文本样式
    for text in texts:
        text.set_fontsize(12)

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(10)
        autotext.set_weight('bold')

    plt.title(title, fontsize=16, pad=20)
    plt.axis('equal')

    # 添加图例
    plt.legend(
        wedges,
        [f"{label}: {size}" for label, size in zip(labels, sizes)],
        title="攻击类型",
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1),
        fontsize=10
    )

    plt.tight_layout()

    # 保存图表
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"攻击成功率饼图已保存到: {output_path}")


def load_benchmark_data(json_path: str) -> Dict:
    """
    从JSON文件加载基准测试数据

    参数:
        json_path: JSON文件路径

    返回:
        解析后的数据字典
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_heatmap_data(benchmark_data: Dict, metric: str = "ber") -> Dict[str, Dict[str, float]]:
    """
    从基准测试数据中提取热力图所需数据

    参数:
        benchmark_data: 基准测试数据
        metric: 要提取的指标 (ber, psnr, ssim)

    返回:
        {攻击类型: {攻击强度: 指标值}}
    """
    heatmap_data = {}

    for attack_type, results in benchmark_data.items():
        if isinstance(results, dict):
            heatmap_data[attack_type] = {}
            for param, metrics in results.items():
                if isinstance(metrics, dict) and metric in metrics:
                    heatmap_data[attack_type][str(param)] = metrics[metric]

    return heatmap_data


# 示例使用
if __name__ == "__main__":
    # 示例数据：攻击类型 × 强度的BER值
    sample_heatmap_data = {
        "JPEG压缩": {"50": 0.05, "70": 0.03, "90": 0.01},
        "高斯噪声": {"0.01": 0.08, "0.05": 0.15, "0.1": 0.25},
        "椒盐噪声": {"0.01": 0.06, "0.05": 0.12, "0.1": 0.22},
        "旋转": {"5": 0.10, "15": 0.18, "30": 0.35},
        "缩放": {"0.5": 0.12, "0.75": 0.08, "1.5": 0.09},
        "裁剪": {"10%": 0.07, "25%": 0.14, "50%": 0.28},
        "亮度调整": {"0.5": 0.04, "1.5": 0.05, "2.0": 0.11}
    }

    # 示例数据：方法对比
    sample_comparison_data = {
        "本方法(DCT+Arnold)": {
            "JPEG压缩": 0.03, "高斯噪声": 0.08, "旋转": 0.10,
            "缩放": 0.08, "裁剪": 0.14, "亮度": 0.04
        },
        "传统DCT": {
            "JPEG压缩": 0.05, "高斯噪声": 0.12, "旋转": 0.20,
            "缩放": 0.15, "裁剪": 0.25, "亮度": 0.08
        },
        "DWT方法": {
            "JPEG压缩": 0.04, "高斯噪声": 0.10, "旋转": 0.18,
            "缩放": 0.12, "裁剪": 0.20, "亮度": 0.06
        },
        "LSB方法": {
            "JPEG压缩": 0.45, "高斯噪声": 0.38, "旋转": 0.42,
            "缩放": 0.40, "裁剪": 0.48, "亮度": 0.35
        }
    }

    # 示例数据：攻击成功率
    sample_success_data = {
        "JPEG压缩": 2, "高斯噪声": 5, "椒盐噪声": 4,
        "旋转": 6, "缩放": 3, "裁剪": 7, "亮度调整": 1
    }

    # 生成热力图
    generate_robustness_heatmap(
        data=sample_heatmap_data,
        output_path="visualization/output/robustness_heatmap.png",
        title="攻击鲁棒性热力图"
    )

    # 生成对比表格
    generate_comparison_table(
        data=sample_comparison_data,
        output_path="visualization/output/comparison_table.png",
        title="水印方法鲁棒性对比"
    )

    # 生成攻击成功率饼图
    generate_attack_success_rate(
        data=sample_success_data,
        output_path="visualization/output/attack_success_rate.png",
        title="各类攻击成功率分布"
    )

    print("\n所有可视化图表已生成完成！")
