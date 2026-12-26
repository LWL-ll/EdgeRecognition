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

## 4. 第二阶段，多特征提取与训练样本构建

每个图像像素形成一组固定顺序的数值特征，采用 `float32` 表示，支持按指定特征组提取全图或训练采样位置。

| 特征组 | 特征内容 |
| --- | --- |
| gradient | Sobel 梯度幅值和无向梯度方向编码 |
| color | Lab 三通道梯度幅值 |
| second_order | 高斯平滑后的 Laplacian 响应幅值 |
| texture | Uniform LBP 的局部直方图 |
| statistics | 局部灰度均值与方差 |
| structure | 结构张量的能量和方向一致性 |
| multiscale | 三个高斯尺度的梯度幅值 |
| canny | Canny 二值辅助特征 |

提取器使用固定的灰度、颜色转换和滤波参数，完整配置位于 `configs/features.json`。后续逻辑回归、SVM 和随机森林可共享相同的原始特征。特征标准化和 PCA 将在监督学习阶段基于训练集拟合。

训练样本仅从训练划分提取。BIPED 使用原始标注，BSDS500 使用所有标注者的边缘掩码并集构造正样本，评价时仍保留原始多标注。

默认每张图像采样至多 1000 个正样本，同时按 1:2 的正负比例采集负样本，困难负样本目标占负样本的 50%。负样本应距离任何标注边缘超过 2 个像素。困难负样本从符合条件的非边缘像素中选取非零且处于梯度幅值上四分位的像素，普通负样本和困难负样本使用互斥的候选池。采样采用固定种子、无放回的方式，某类候选数量不足时由另一类补足。

### 构建样本

```powershell
.\.venv\Scripts\python.exe -B -m experiments.build_training_samples --dataset biped --root datasets/BIPED
.\.venv\Scripts\python.exe -B -m experiments.build_training_samples --dataset bsds500 --root datasets/BSDS500
```

可添加 `--limit 2` 先执行两张训练图像的小样本测试。

每次运行独立保存以下内容。

- `datasets/samples/<run_id>/training_samples.npz` 保存原始特征矩阵 `X`、边缘标签 `y`、采样类型、像素坐标、图像索引、图像 ID 和特征名称及组别。文件支持使用 `np.load(path, allow_pickle=False)` 读取。
- `results/metrics/feature_samples/<run_id>/` 保存每张训练图的采样计数、特征分布统计及完整运行配置。
- `results/figures/feature_samples/<run_id>/` 保存代表性图像的多特征可视化、三类采样位置、样本分布和特征分布差异图表。

采样类型编码为 0（正样本）、1（普通负样本）和 2（困难负样本），边缘分类标签中 1 表示边缘、0 表示非边缘。

## 5. 第三阶段，监督学习与模型对比

本阶段使用 BIPEDv2 训练样本拟合逻辑回归、线性 SVM 和随机森林。训练内部按图像 ID 进行固定种子的组级留出，避免同一图像的像素分布在拟合侧和留出侧。调参拟合侧每张图像按类别限制采样数量以控制实验耗时，留出侧使用该划分的全部样本。

| 实验 | 内容 |
| --- | --- |
| 单类特征对比 | 逐类比较梯度、颜色、二阶、纹理、统计、结构、多尺度及 Canny 辅助特征 |
| 多尺度与融合实验 | 比较单尺度、多尺度、梯度颜色融合、完整融合及 Canny 辅助特征 |
| PCA 实验 | 比较 8、12、18 维主成分与完整 25 维特征 |
| 正负样本比例 | 比较 1:0.5、1:1、1:2，保持两类负样本的采样比例 |
| 分类器参数实验 | 比较三种模型的候选超参数，选择图像组级留出 AP 最高的参数 |

标准化和 PCA 通过模型流水线在拟合侧学习。最终三个模型使用完整训练样本重新拟合，线性 SVM 通过训练图像组的交叉验证进行 sigmoid 概率校准。逻辑回归在配置中保留常用的逆正则化强度 C，使用 Scikit-learn 1.10 的等价参数 alpha=1/C 训练，并保持实验标注一致。

### 模型训练

指定第二阶段生成的 BIPEDv2 完整训练样本文件。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.train_models --samples datasets/samples/biped_20261226_143908_415443/training_samples.npz
```

可加入 `--limit-images 8` 在前八张训练图像上检查完整训练流程。实际模型路径由训练程序输出。

### 整图模型评价

在 BIPEDv2 验证集上逐图提取 25 维特征，生成三种模型的边缘概率图并选择各自的阈值。固定模型和阈值后，对 BIPEDv2 50 张测试图及 BSDS500 200 张测试图执行完整边界匹配评价，分别报告两套数据。BSDS500 评价用于检验跨数据集泛化能力。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.evaluate_models --model-dir "checkpoints/model_training/<run_id>" --biped-root datasets/BIPED --bsds-root datasets/BSDS500
```

为小样本模型添加 `--limit 2` 可检查整图推理流程。边缘阈值和候选参数统一由 `configs/models.json` 配置。

### 输出结果

- `checkpoints/model_training/<run_id>/` 保存三种模型及其特征模式、训练配置和参数。
- `results/metrics/model_training/<run_id>/` 保存特征组、PCA、样本比例、超参数的组级留出指标及训练信息。
- `results/metrics/model_evaluation/<run_id>/` 保存完整图像的验证阈值实验、选定阈值和两套独立测试集指标。
- `results/images/model_evaluation/<run_id>/` 保存样例概率图和白底黑线的边缘预测图。
- `results/figures/model_training/<run_id>/` 与 `results/figures/model_evaluation/<run_id>/` 保存相应的实验图表。

训练阶段的 AP、ROC-AUC、Precision、Recall 及 F1 为图像组级留出的像素样本指标。整图评价采用第一阶段的距离容忍边界匹配，推理时间统计包含特征提取与模型概率预测。

## 6. 参考资料

- Poma 等，Dense Extreme Inception Network: Towards a Robust CNN Model for Edge Detection，WACV 2020。[论文](https://openaccess.thecvf.com/content_WACV_2020/html/Poma_Dense_Extreme_Inception_Network_Towards_a_Robust_CNN_Model_for_WACV_2020_paper.html)
- Arbelaez 等，Contour Detection and Hierarchical Image Segmentation，TPAMI 2011。[BSDS500 数据集与基准](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
- Scikit-learn，图像组级留出方法。[GroupShuffleSplit 文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
- Scikit-learn，分类器概率校准方法。[CalibratedClassifierCV 文档](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
