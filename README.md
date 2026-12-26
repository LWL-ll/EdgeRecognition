# 基于多特征融合与机器学习的复杂场景边缘识别系统

项目聚焦单张静态图像的边缘识别。第一阶段实现公开数据集管理、传统边缘检测、验证集参数选择、测试集边缘匹配评价和实验结果保存。后续阶段将以此为基础加入特征工程、监督学习与边缘优化。

## 1. 环境

使用 Python、OpenCV、NumPy、SciPy 和 Matplotlib。项目专用虚拟环境位于 `.venv/`，复用系统中已有的科学计算库。重新部署时，可在项目根目录执行以下命令。

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. 数据集

请按照数据集许可用于课程研究，并将原始数据解压到项目的 `datasets/` 目录下。

| 数据集 | 用途 | 数据划分 |
| --- | --- | --- |
| BIPEDv2 | 主要训练及测试数据 | 官方训练集 200 张，固定种子划分 160/40，官方测试集 50 张 |
| BSDS500 | 补充轮廓识别及泛化评价 | 官方训练/验证/测试集 200/100/200 张 |

- [BIPED 官方仓库及数据说明](https://github.com/xavysp/MBIPED)
- [BIPEDv2 官方数据入口](https://drive.google.com/drive/folders/1lZuvJxL4dvhVGgiITmZsjUJPBBrFI_bM?usp=sharing)
- [BSDS500 官方数据集与基准](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
- [BSDS500 官方压缩包](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz)

数据加载支持官方目录结构。

```text
datasets/
├── BIPED/
│   └── edges/
│       ├── imgs/{train,test}/
│       └── edge_maps/{train,test}/
└── BSDS500/
    └── BSR/BSDS500/data/
        ├── images/{train,val,test}/
        └── groundTruth/{train,val,test}/
```

BIPED 图像与标注通过相对路径配对，过滤原始划分中的增强副本，避免同一原图跨验证集与训练集。BSDS500 保留每位标注者的 `Boundaries` 边缘掩码。

### 检查数据

```powershell
.\.venv\Scripts\python.exe -B -m experiments.prepare_dataset --dataset biped --root datasets/BIPED
.\.venv\Scripts\python.exe -B -m experiments.prepare_dataset --dataset bsds500 --root datasets/BSDS500
```

检查结果和数据清单位于 `results/metrics/`。

## 3. 第一阶段实验

| 实验 | 方法 |
| --- | --- |
| 预处理对比 | 灰度转换、高斯滤波、中值滤波、CLAHE，固定检测算法参数 |
| 传统算法对比 | Sobel 梯度、LoG 零交叉、Canny 双阈值检测 |
| Canny 参数实验 | 固定低/高阈值比例，改变阈值和高斯尺度 |

统一的参数配置位于 `configs/baseline.json`，其中各检测器的第一组参数用于预处理对比。程序在验证集比较候选方案，按汇总 F1 选择每一种检测器的参数和预处理方法，然后将其应用于完整测试集。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.run_baselines --dataset biped --root datasets/BIPED
.\.venv\Scripts\python.exe -B -m experiments.run_baselines --dataset bsds500 --root datasets/BSDS500
```

可先使用小样本检查流程，`--limit 2` 将分别处理验证集和测试集的前两张图像。没有 Matplotlib 时，可用 `--skip-plots` 运行数据及图像部分。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.run_baselines --dataset biped --root datasets/BIPED --limit 2 --skip-plots
```

### 评价方法

边缘掩码内部以布尔矩阵表示，输出图像采用白底黑线。评价使用允许边界像素轻微位移的一对一匹配，默认容忍距离为图像对角线的 0.75%。多标注图像的预测匹配像素取并集，真实侧匹配和总像素在每位标注者之间累加。

逐图记录 Precision、Recall、F1 与检测耗时，并基于所有图像的原始匹配计数汇总整体 Precision、Recall 与 F1。时间统计包含预处理与检测，排除数据加载、边缘匹配和文件保存。

第一阶段使用自定义容忍边界 F1 与 Canny 验证集 PR 点。完整 BSDS 基准中的 ODS、OIS、AP 将在后续评价阶段依据对应协议开展。

### 输出结果

每次运行创建带有时间戳的独立目录，便于保留各次实验。

- `results/metrics/<run_id>/` 包含验证集和测试集逐图指标、汇总指标、预处理对比、Canny 阈值尺度对比及参数配置。
- `results/images/<run_id>/` 保存每组参数的样例输入、标注、边缘检测结果。
- `results/figures/<run_id>/` 保存传统算法对比、预处理对比、Canny 阈值尺度和 PR 图表。

## 4. 参考资料

- Poma 等，Dense Extreme Inception Network: Towards a Robust CNN Model for Edge Detection，WACV 2020。[论文](https://openaccess.thecvf.com/content_WACV_2020/html/Poma_Dense_Extreme_Inception_Network_Towards_a_Robust_CNN_Model_for_WACV_2020_paper.html)
- Arbelaez 等，Contour Detection and Hierarchical Image Segmentation，TPAMI 2011。[BSDS500 数据集与基准](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
