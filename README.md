<div align="center">

# 高性能鲁棒盲水印系统

### 基于 DWT-DCT-SVD 的图像盲水印优化、攻击模拟与量化评估

[![Repository](https://img.shields.io/badge/GitHub-CMJ7733%2Fwatermark-17324d?logo=github)](https://github.com/CMJ7733/watermark)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab?logo=python&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-DWT--DCT--SVD-16856f)
![License](https://img.shields.io/badge/License-MIT-d9a441)

**多媒体信息安全课程项目**

从频域水印算法出发，完成性能优化、攻击扩展、质量评估、可视化分析与实时演示。

[快速开始](#快速开始) · [核心优化](#核心优化) · [实验结果](#水印不可见性实验) · [攻击演示](#攻击效果展示)

</div>

---

## 项目概览

本项目在开源 `blind-watermark` 的 DWT-DCT-SVD 实现基础上进行二次开发，目标不是简单调用水印 API，而是围绕真实工程问题建立一套完整实验链路：

- **性能优化**：使用 NumPy 向量化消除椒盐攻击中的逐像素 Python 循环。
- **算法优化**：实现粗到细的图像金字塔模板匹配，将缩放搜索由约 200 个采样点减少到 35 个。
- **攻击扩展**：新增 JPEG 压缩、高斯模糊、中值滤波、锐化和组合攻击链。
- **量化评估**：实现 PSNR、SSIM、BER、NC 四项指标，并提供多场景 benchmark 框架。
- **工程展示**：提供性能图表、鲁棒性热力图、测试脚本和摄像头实时演示。

| 优化方向 | 项目实现 | 价值 |
|:---:|---|---|
| 像素级性能 | 椒盐攻击 NumPy 向量化 | 避免大量 Python 循环 |
| 几何攻击恢复 | 三级金字塔模板匹配 | 5 + 10 + 20 个缩放采样点 |
| 鲁棒性覆盖 | 5 种新增攻击方式 | 覆盖压缩、滤波、增强与复合处理 |
| 评估体系 | PSNR / SSIM / BER / NC | 同时衡量不可见性与可恢复性 |
| 运行安全 | 输入、核大小和初始化校验 | 将 OpenCV 底层异常转换为明确错误 |

## 水印不可见性实验

实验使用仓库内的 `Lena_512x512.jpg`，嵌入本项目专属文本水印：

```text
CMJ7733 | Multimedia Security
```

<p align="center">
  <img src="docs/readme/comparison.png" width="100%" alt="原图、水印图和十倍差异图对比">
</p>

| 指标 | 实测结果 | 说明 |
|:---:|:---:|---|
| PSNR | **35.70 dB** | 水印图与原图具有较高视觉相似度 |
| SSIM | **0.9436** | 图像主体结构得到较好保持 |
| 水印长度 | **231 bit** | UTF-8 文本转换后的嵌入长度 |
| 提取结果 | **完全一致** | 无攻击条件下成功恢复完整文本 |

右侧差异图将逐像素绝对差放大 **10 倍**。原图和水印图肉眼接近，但放大后可以观察到水印嵌入引起的频域重构变化。

## 算法流程

```mermaid
flowchart LR
    A[输入载体图像] --> B[转换至 YUV]
    B --> C[Haar DWT 分解]
    C --> D[低频子带分块]
    D --> E[DCT 变换]
    E --> F[SVD 分解]
    G[文本 / 图像 / Bit 水印] --> H[密码置乱]
    H --> F
    F --> I[修改奇异值]
    I --> J[逆 SVD 与逆 DCT]
    J --> K[逆 DWT]
    K --> L[含水印图像]

    L --> M[重新分解并提取奇异值特征]
    M --> N[多通道与重复块投票]
    N --> O[密码逆置乱]
    O --> P[恢复水印]
```

### 为什么组合 DWT、DCT 与 SVD

| 技术 | 在本项目中的作用 |
|---|---|
| DWT | 将图像分解到不同频率尺度，在不可见性和鲁棒性之间取得平衡 |
| DCT | 利用能量集中特性，将水印嵌入稳定的频域系数 |
| SVD | 利用奇异值对常见图像处理相对稳定的特点承载水印位 |
| 密码置乱 | 使用独立的图像密码和水印密码打乱嵌入位置与水印顺序 |

## 核心优化

### 1. 椒盐攻击向量化

原实现逐像素生成随机数并修改图像，时间主要消耗在 Python 双层循环。本项目改为一次生成二维随机掩码：

```python
mask = np.random.rand(height, width) < ratio
output_img[mask] = 255
```

该实现保持相同的攻击语义，同时将主要工作交给 NumPy 的底层向量运算。

### 2. 金字塔模板匹配

传统恢复流程会在大量缩放比例上进行全分辨率模板匹配。本项目增加可选的三级搜索：

| 阶段 | 分辨率 | 采样点 | 目的 |
|:---:|:---:|:---:|---|
| 粗搜索 | 1/4 | 5 | 快速定位候选缩放范围 |
| 中间精炼 | 1/2 | 10 | 在粗搜索结果附近缩小范围 |
| 最终匹配 | 原分辨率 | 20 | 输出最终比例、位置和匹配分数 |

```python
from blind_watermark.recover import estimate_crop_parameters

location, image_shape, score, scale = estimate_crop_parameters(
    original_file="examples/output/embedded.png",
    template_file="examples/output/截屏攻击2.png",
    use_pyramid=True,
)
```

### 3. 攻击与输入安全

新增攻击函数会检查输入图像是否有效；高斯模糊和中值滤波要求 `kernel_size` 为正奇数；水印核心在未读取图像时会提示先调用 `read_img`，避免将内部状态问题暴露为难以理解的 OpenCV 或属性异常。

## 性能记录

以下图表由仓库中的可视化脚本生成，用于展示项目优化过程中的性能记录与扩展性分析。

<table>
  <tr>
    <td width="50%"><img src="speedup_chart.png" alt="优化加速比图"></td>
    <td width="50%"><img src="time_comparison.png" alt="优化前后耗时对比"></td>
  </tr>
  <tr>
    <td align="center"><b>不同任务的加速比记录</b></td>
    <td align="center"><b>优化前后执行时间对比</b></td>
  </tr>
</table>

<p align="center">
  <img src="scalability_curve.png" width="76%" alt="不同图像尺寸下的性能扩展性">
</p>

> 图表用于呈现项目性能实验与可视化能力。不同硬件、图像尺寸和参数会产生不同结果，建议在目标环境中重新运行脚本。

## 攻击效果展示

项目覆盖几何变换、像素扰动、图像增强和有损压缩等场景。

<table>
  <tr>
    <td align="center" width="25%"><img src="examples/output/椒盐攻击.png" alt="椒盐攻击"><br><b>椒盐噪声</b></td>
    <td align="center" width="25%"><img src="examples/output/旋转攻击.png" alt="旋转攻击"><br><b>旋转攻击</b></td>
    <td align="center" width="25%"><img src="examples/output/多遮挡攻击.png" alt="多遮挡攻击"><br><b>多区域遮挡</b></td>
    <td align="center" width="25%"><img src="examples/output/亮度攻击.png" alt="亮度攻击"><br><b>亮度变化</b></td>
  </tr>
</table>

新增攻击 API：

```python
from blind_watermark.att import (
    combined_attack_chain,
    gaussian_blur_att,
    jpeg_compression_att,
    median_filter_att,
    sharpen_att,
)

compressed = jpeg_compression_att(input_img=image, quality=75)
blurred = gaussian_blur_att(input_img=image, kernel_size=5, sigma=1.0)
filtered = median_filter_att(input_img=image, kernel_size=3)
sharpened = sharpen_att(input_img=image)
combined = combined_attack_chain(input_img=image)
```

## 快速开始

### 1. 获取项目

```bash
git clone https://github.com/CMJ7733/watermark.git
cd watermark
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. 嵌入文字水印

```python
from blind_watermark import WaterMark

watermark_text = "CMJ7733 | Multimedia Security"

bwm = WaterMark(password_img=2026, password_wm=7733)
bwm.read_img("examples/pic/Lena_512x512.jpg")
bwm.read_wm(watermark_text, mode="str")
bwm.embed("examples/output/my_watermarked.png")

watermark_length = len(bwm.wm_bit)
print("watermark bits:", watermark_length)
```

### 3. 提取文字水印

```python
from blind_watermark import WaterMark

extractor = WaterMark(password_img=2026, password_wm=7733)
result = extractor.extract(
    "examples/output/my_watermarked.png",
    wm_shape=231,
    mode="str",
)
print(result)
```

提取时必须使用与嵌入时相同的两个密码，并提供正确的水印 bit 长度。

### 4. 运行测试

```bash
python3 -m unittest -v test_input_validation.py
python3 test_evaluation_fix.py
python3 test_pyramid_matching.py
```

### 5. 生成可视化图表

```bash
pip install matplotlib seaborn pandas
python3 visualization/performance_plots.py
python3 visualization/robustness_heatmap.py
```

### 6. 启动实时演示

```bash
python3 demo/realtime_demo.py
```

实时演示需要可用摄像头和 OpenCV 图形窗口，详细按键说明见 [demo/README.md](demo/README.md)。

## 评估指标

| 指标 | 关注问题 | 理想方向 |
|:---:|---|:---:|
| PSNR | 嵌入水印后产生多少像素失真 | 越高越好 |
| SSIM | 图像结构和视觉感知是否保持 | 越接近 1 越好 |
| BER | 提取水印与原始水印有多少 bit 不一致 | 越低越好 |
| NC | 原始水印与提取水印的相关程度 | 越接近 1 越好 |

`benchmark/run_benchmark.py` 提供多参数攻击测试框架。当前仓库重点验证了指标实现、输入校验和核心优化；完整场景统计应在修正 benchmark 调用链并重新运行后生成，因此本 README 不使用未被当前输出验证的成功率。

## 项目结构

```text
watermark/
├── blind_watermark/
│   ├── blind_watermark.py       # 对外 WaterMark API
│   ├── bwm_core.py              # DWT-DCT-SVD 核心
│   ├── bwm_core_gpu.py          # GPU / MPS 探索实现
│   ├── att.py                   # 攻击模拟
│   └── recover.py               # 裁剪恢复与金字塔匹配
├── benchmark/
│   ├── evaluation.py            # PSNR / SSIM / BER / NC
│   └── run_benchmark.py         # 多场景评估框架
├── visualization/               # 性能与鲁棒性图表
├── demo/                        # 摄像头实时演示
├── examples/                    # 使用示例与实验输出
├── docs/readme/                 # README 专属实验图
└── test_*.py                    # 回归与性能测试
```

## 当前限制

- 金字塔匹配通过 `use_pyramid=True` 显式启用，默认仍保留原搜索路径以兼容上游行为。
- GPU 版本属于实验性探索。当前核心是大量 `4×4` 小矩阵 SVD，CPU 往往比 GPU 数据搬运更高效。
- 强旋转、大核中值滤波和多阶段组合攻击仍可能显著破坏水印。
- benchmark 框架尚需进一步统一图像尺寸恢复、文字水印长度和攻击参数语义。

## 致谢与许可

本项目基于 [guofei9987/blind_watermark](https://github.com/guofei9987/blind_watermark) 进行课程研究与二次开发。原项目提供了 DWT-DCT-SVD 水印核心、基础攻击和示例代码；本仓库主要增加性能优化、金字塔匹配、现代攻击、评估指标、可视化、实时演示及输入安全修复。

项目沿用 [MIT License](LICENSE)。使用或再分发时请同时遵守原项目的许可证与署名要求。

---

<div align="center">
  <b>CMJ7733 · Multimedia Information Security</b><br>
  <sub>Embed · Attack · Recover · Measure</sub>
</div>
