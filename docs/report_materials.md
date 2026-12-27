# 基于多特征融合与机器学习的复杂场景边缘识别系统

## 一、课程报告写作提纲

本文件汇集项目正式实验的配置、数据、图表和结论，可作为约 30 页课程报告的写作素材。所有表中指标来自完整实验，数值按四位小数显示，原始精度和逐图记录保存在对应的实验输出中。

| 章 | 内容 | 页数 | 建议素材 |
| --- | --- | ---: | --- |
| 1 | 绪论与研究背景 | 2 | 复杂自然图像边缘识别的意义、任务目标与研究范围 |
| 2 | 相关算法与理论基础 | 3 | Sobel、LoG、Canny、像素特征、逻辑回归、SVM、随机森林和边界匹配 |
| 3 | 系统总体设计 | 3 | 数据流程图、离线训练模块、单图识别流程和项目目录 |
| 4 | 数据集与图像预处理 | 3 | BIPEDv2、BSDS500 划分及数据统计、不同预处理方法 |
| 5 | 传统边缘检测实验 | 3 | 实验 1–3、传统算法评价、Canny 的阈值和尺度 |
| 6 | 多特征提取与融合 | 4 | 实验 4–7、25 维特征组成、特征图、PCA |
| 7 | 机器学习模型训练与评价 | 4 | 实验 8–10、困难负样本、分组调参、整图模型性能 |
| 8 | 随机森林边缘后处理与消融 | 3 | 实验 11–12、候选搜索、消融、优化前后对比 |
| 9 | 复杂场景鲁棒性评价 | 3 | 实验 13–15、噪声、光照、对比度、模糊及综合速度 |
| 10 | 系统展示、结论与展望 | 2 | Streamlit 单张图像识别、实际系统截图、典型成功与失败案例 |
| | 合计 | **30** | |

## 二、研究目标与总体技术路线

研究目标是在单张静态自然图像中识别具有意义的物体外部轮廓与内部结构边缘，同时降低细碎纹理、非边缘梯度和噪声造成的误识别，最终输出便于查看的白底黑线边缘图。研究采用传统图像处理和监督机器学习，统一比较传统检测器、像素分类器和优化后的随机森林。

```mermaid
flowchart TD
    A[静态图像与训练标注] --> B[数据检查与划分]
    B --> C[传统预处理和检测基线]
    B --> D[25 维像素特征提取]
    D --> E[训练像素采样]
    E --> F[图像组级调参与模型训练]
    F --> G[整图边缘概率预测]
    G --> H[非极大值抑制、双阈值连接和组件过滤]
    C --> I[整图边界评价与干扰实验]
    G --> I
    H --> I
    H --> J[单图可视化与白底黑线输出]
```

离线训练阶段提前完成样本构建、模型拟合和验证集参数选择。在线处理使用已经训练的模型，针对输入图像生成边缘概率图并按选定规则得到二值结果。传统算法和机器学习算法共享图像输入与输出表示。实现细节及复现实验命令见 [README.md](../README.md)。

理论章节可结合以下内容展开。

- Sobel 利用一阶空间导数估计梯度幅值，LoG 利用平滑后的二阶导数零交叉检测边缘，Canny 通过高斯平滑、梯度、非极大值抑制和双阈值连接形成细边缘。
- 逻辑回归输出 Sigmoid 映射的线性分类概率，线性 SVM 依据最大间隔原则构建分类器，随机森林通过多棵随机决策树建模非线性的像素特征与边缘标签关系。
- 多特征融合将局部梯度、颜色、纹理、统计量及多尺度结构共同提供给分类模型，后处理则利用方向和局部连通关系对原始概率图进行几何约束。

## 三、数据准备和评价协议

| 数据集 | 原始图像数 | 训练 | 验证 | 测试 | 训练像素边缘并集占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BIPEDv2 | 250 | 160 | 40 | 50 | 3.3264% |
| BSDS500 | 500 | 200 | 100 | 200 | 6.3876% |

BIPEDv2 的官方训练集 200 张图像按种子 42 划分，排除增强副本以防止原图跨划分泄漏。BSDS500 使用官方划分，三个划分分别含 1087、546、1063 份标注。BIPEDv2 是主要训练数据，BSDS500 用于传统算法对照、训练样本构建和模型跨数据集泛化评价。第三阶段正式训练的三个模型均使用 BIPEDv2 样本。

数据核验依据 [BIPEDv2 清单](../results/metrics/biped_manifest.csv)、[统计](../results/metrics/biped_summary.json)、[BSDS500 清单](../results/metrics/bsds500_manifest.csv)、[统计](../results/metrics/bsds500_summary.json)。

### 评价指标与数据隔离

设预测边缘像素总数为 Np、标注边缘像素总数为 Nr，成功匹配的预测和标注像素数量分别为 Mp、Mr，则 Precision = Mp/Np，Recall = Mr/Nr，F1 = 2PR/(P+R)。

整图评价以图像对角线的 0.75% 为像素匹配容忍距离，与标注进行一对一匹配。BSDS500 多标注图像的成功匹配预测像素取并集，标注侧成功匹配数与标注像素总数按全部标注累加。数据集汇总先累加每张图的匹配计数，再计算 P、R、F1。该评价是本项目统一的距离容忍边界 F1 协议。

模型训练内部按原始图像 ID 做组级拆分，以免同一图像的相邻像素泄漏至训练和留出两侧。该阶段记录的 sampled AP（平均精确率）、ROC-AUC、P、R、F1 属于图像组级留出的采样像素分类评价。整图固定阈值边界 F1 与 sampled AP 的对象、阈值处理和匹配方式均有差异。本项目尚未执行正式 BSDS 基准的 ODS、OIS 和边界 AP 全套协议，应在论文图表中使用上述实际指标名称。

传统 Canny 参数由各自数据集的验证集选择。监督模型阈值与后处理参数均由 BIPEDv2 验证集确定，随后固定配置评价 BIPEDv2 和 BSDS500 测试集。

## 四、阶段一，预处理与传统边缘检测

固定检测器默认参数对比无附加预处理、高斯滤波、中值滤波和 CLAHE。BIPEDv2 验证集上 Sobel 中值滤波较无附加预处理 F1 从 0.4747 提升至 0.5594，LoG 相应从 0.5587 提升至 0.6110。BSDS500 的相应结果由 0.3779、0.4150 提升至 0.4744、0.5215。CLAHE 增强细节同时可能放大非边缘结构，在两套验证集的固定参数测试中均造成 F1 下降。

Canny 的低、高阈值比例固定为 0.4，比较不同高阈值和内部高斯尺度。BIPEDv2 最终选定低阈值 60、高阈值 150、sigma=1.0，验证 F1 为 0.6632。BSDS500 选定低阈值 40、高阈值 100、sigma=2.0，验证 F1 为 0.5599。两者均使用无附加预处理的候选，Canny 自身仍包含高斯平滑。

### 完整测试集对比

| 数据集 | 算法 | Precision | Recall | F1 | 平均检测时间 (ms/图) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BIPEDv2 | Sobel | 0.5045 | 0.6953 | 0.5848 | 6.06 |
| BIPEDv2 | LoG | 0.8451 | 0.5226 | 0.6458 | 67.42 |
| BIPEDv2 | Canny | 0.7369 | 0.6841 | **0.7095** | 2.69 |
| BSDS500 | Sobel | 0.3913 | 0.6114 | 0.4772 | 0.89 |
| BSDS500 | LoG | 0.5510 | 0.4789 | 0.5124 | 4.35 |
| BSDS500 | Canny | 0.5475 | 0.6201 | **0.5815** | 0.78 |

Canny 在两套测试集上均有最高的传统检测 F1。LoG 的精确率较高、召回率偏低，说明部分真实边缘仍未被检测。Sobel 保留了较多候选但误检较多。三种算法的检测时间包括预处理和边缘检测。详见 [BIPEDv2 数据](../results/metrics/biped_20261226_141634_625076/test_summary.csv)、[图表](../results/figures/biped_20261226_141634_625076/algorithm_comparison.png)、[BSDS500 数据](../results/metrics/bsds500_20261226_141547_170594/test_summary.csv)、[图表](../results/figures/bsds500_20261226_141547_170594/algorithm_comparison.png)。

## 五、阶段二和三，多特征工程、采样及监督学习

### 25 维像素特征

| 特征组 | 维数 | 特征及参数 | 主要信息 |
| --- | ---: | --- | --- |
| 梯度 | 3 | Sobel 幅值、sin(2θ)、cos(2θ) | 灰度变化强度及无向边缘方向 |
| 颜色 | 3 | Lab 的 L、a、b 各通道梯度 | 异色区域交界 |
| 二阶 | 1 | sigma=1.0 的高斯平滑及 Laplacian 幅值 | 局部二阶变化 |
| 纹理 | 10 | Uniform LBP，8 邻点、半径 1、7×7 邻域直方图 | 局部纹理结构 |
| 统计 | 2 | 7×7 灰度均值、方差 | 局部强度及离散程度 |
| 结构 | 2 | 结构张量能量、方向一致性，sigma=1.0 | 梯度结构与方向稳定性 |
| 多尺度 | 3 | sigma=1、2、4 的梯度幅值 | 不同尺度上的边缘证据 |
| Canny | 1 | 双阈值 60/150、sigma=1.0 的二值特征 | 传统边缘先验 |
| 合计 | **25** | `float32` | |

完整特征与采样参数见 [features.json](../configs/features.json)。报告可插入 [BIPEDv2 多特征图](../results/figures/feature_samples/biped_20261226_143908_415443/01_rgbr__real__RGB_001_features.png) 和 [BSDS500 多特征图](../results/figures/feature_samples/bsds500_20261226_143908_550344/01_100075_features.png)。

### 采样策略与样本数量

每张训练图采样至多 1000 个真实边缘像素。每个正样本对应 2 个负样本，普通负样本和困难负样本各占负样本的 50%。排除距离标注边缘小于或等于 2 像素的非边缘像素，困难负样本在剩余候选的非零梯度幅值上四分位选取。BSDS500 的训练正标签为各标注边缘的并集。采样仅在训练集内部执行且无放回，采用固定种子。

| 数据集 | 训练图像 | 正样本 | 普通负样本 | 困难负样本 | 总数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BIPEDv2 | 160 | 160,000 | 160,000 | 160,000 | **480,000** |
| BSDS500 | 200 | 200,000 | 200,000 | 200,000 | **600,000** |

训练样本实测统计见 [BIPEDv2](../results/metrics/feature_samples/biped_20261226_143908_415443/summary.json) 和 [BSDS500](../results/metrics/feature_samples/bsds500_20261226_143908_550344/summary.json)，以及 [BIPEDv2 样本分布图](../results/figures/feature_samples/biped_20261226_143908_415443/training_sample_distribution.png)、[BSDS500 样本分布图](../results/figures/feature_samples/bsds500_20261226_143908_550344/training_sample_distribution.png)。

### 单类特征、多尺度及融合对比

使用相同 BIPEDv2 图像组级划分进行逻辑回归特征实验。拟合侧 128 张图、192,000 个调参样本，留出侧 32 张图、96,000 个样本。

| 单类特征组 | 维数 | sampled AP |
| --- | ---: | ---: |
| 梯度 | 3 | 0.6538 |
| 颜色 | 3 | 0.6586 |
| 二阶 | 1 | 0.5364 |
| 纹理 | 10 | 0.5644 |
| 统计 | 2 | 0.6698 |
| 结构 | 2 | **0.7055** |
| 多尺度 | 3 | 0.6814 |
| Canny | 1 | 0.4125 |

| 多尺度或融合方式 | 维数 | sampled AP |
| --- | ---: | ---: |
| 单尺度 sigma=1 | 1 | 0.6780 |
| 单尺度 sigma=2 | 1 | 0.6667 |
| 单尺度 sigma=4 | 1 | 0.5920 |
| 三个尺度融合 | 3 | 0.6814 |
| 梯度与颜色融合 | 6 | 0.6622 |
| 完整融合（去除 Canny 特征） | 24 | 0.7191 |
| 完整融合 | 25 | **0.7207** |

结构张量组表现最佳，三个尺度联合相比最强单尺度增加 0.0034 AP。完整融合比最强单类提高约 0.0152 AP，增加 Canny 特征的增益约为 0.0016。可说明特征互补有价值，同时多尺度和 Canny 在现有组合中的边际改善有限。依据为 [特征实验数据](../results/metrics/model_training/biped_20261226_191659_161694/feature_experiments.csv) 和 [对比图](../results/figures/model_training/biped_20261226_191659_161694/feature_experiments.png)。

### PCA 及正负样本比例

| PCA 维数 | sampled AP | sampled F1 |
| --- | ---: | ---: |
| 8 | 0.7162 | 0.6174 |
| 12 | 0.7179 | 0.6219 |
| 18 | 0.7205 | 0.6269 |
| 25（完整特征） | **0.7207** | **0.6349** |

| 正负比例 | sampled Precision | sampled Recall | sampled F1 | sampled AP |
| --- | ---: | ---: | ---: | ---: |
| 1:0.5 | 0.5253 | 0.8860 | 0.6596 | 0.7158 |
| 1:1 | 0.6107 | 0.7507 | **0.6735** | 0.7180 |
| 1:2 | 0.7017 | 0.5798 | 0.6349 | **0.7207** |

18 维 PCA 保留了接近完整特征的 sampled AP，当前系统基于验证 AP 及后续实验统一性保留完整 25 维特征。正负比例增加时，采样分类精确率上升而召回率下降，1:2 取得最高 AP。若目标为固定 0.5 阈值的 sampled F1，1:1 在该实测比较中更高。第三阶段采用 AP 选择，最终模型仍在独立验证图像上设置整图边缘阈值。详见 [PCA 数据](../results/metrics/model_training/biped_20261226_191659_161694/pca_experiments.csv)、[正负样本比例数据](../results/metrics/model_training/biped_20261226_191659_161694/sampling_ratio_experiments.csv)。

### 监督学习与超参数选择

逻辑回归和线性 SVM 使用拟合侧学习的特征标准化，线性 SVM 最终模型采用训练图像组的三折交叉验证做 sigmoid 概率校准。随机森林直接输入原始特征。对每种模型在相同留出组上依据 sampled AP 选参，随后在全部 160 张 BIPEDv2 训练图的 480,000 个像素样本上重新拟合。

| 模型 | 选定参数 | sampled AP | 最终拟合时间 (s) | 模型大小 (MiB) |
| --- | --- | ---: | ---: | ---: |
| 逻辑回归 | C=1 | 0.7207 | 1.32 | 0.0023 |
| 线性 SVM | C=0.1 | 0.7215 | 6.48 | 2.08 |
| 随机森林 | 树数 64、深度 18、叶节点最少 8 样本、max_samples=0.6 | **0.7829** | 21.51 | 27.15 |

随机森林候选的树数/深度/叶节点最少样本数分别为 48/12/4、48/18/4、64/18/8，对应 AP 0.7784、0.7805、0.7829。逻辑回归与 SVM 在 C=0.1、1、10 之间的 AP 差异较小。结果见 [超参数实验数据](../results/metrics/model_training/biped_20261226_191659_161694/hyperparameter_experiments.csv)、[训练记录](../results/metrics/model_training/biped_20261226_191659_161694/trained_models.csv)、[模型文件目录](../checkpoints/model_training/biped_20261226_191659_161694/)。

### 原始模型整图评价

在 BIPEDv2 全部 40 张验证图上对候选阈值 0.45、0.60、0.75、0.85 选参，三种模型均选定 0.75。固定阈值后记录以下完整测试结果。

| 数据集 | 模型 | Precision | Recall | F1 | 平均推理时间 (ms/图) |
| --- | --- | ---: | ---: | ---: | ---: |
| BIPEDv2 | 逻辑回归 | 0.4529 | 0.6473 | 0.5329 | 445.28 |
| BIPEDv2 | 线性 SVM | 0.4447 | 0.6597 | 0.5312 | 523.05 |
| BIPEDv2 | 原始随机森林 | 0.5232 | 0.7406 | **0.6132** | 4142.78 |
| BSDS500 | 逻辑回归 | 0.2728 | 0.7834 | 0.4047 | 64.06 |
| BSDS500 | 线性 SVM | 0.2778 | 0.7817 | 0.4099 | 77.16 |
| BSDS500 | 原始随机森林 | 0.4137 | 0.5817 | **0.4835** | 649.96 |

随机森林在三种分类器中具有最高 sampled AP 和整图 F1。然而原始随机森林在 BIPEDv2、BSDS500 测试集上均低于 Canny 的边界 F1，且整图推理时间明显更长。说明像素分类效果与输出边缘几何质量需要分别评价，也为后处理提供实验依据。时间包含特征提取与概率预测。详见 [选定阈值](../results/metrics/model_evaluation/biped_models_20261226_191838_764559/selected_thresholds.json)、[测试数据](../results/metrics/model_evaluation/biped_models_20261226_191838_764559/test_summary.csv)、[整图比较图](../results/figures/model_evaluation/biped_models_20261226_191838_764559/test_boundary_comparison.png)。

## 六、阶段四，随机森林边缘后处理

复用第三阶段真实随机森林，缓存 40 张 BIPEDv2 验证图、50 张 BIPEDv2 测试图与 200 张 BSDS500 测试图的 `float32` 边缘概率图。在固定概率图上开展 44 个候选设置（39 个不同设置）及完整消融分析。首先要求 BIPEDv2 验证集上的 Precision、F1 同时高于原始随机森林，再按最高验证 F1 选参。

| 模块 | 作用 | 最终选定配置 |
| --- | --- | --- |
| 非极大值抑制（NMS） | 沿边缘法向寻找概率局部峰值，降低边缘宽度与重复响应 | Lab 结构张量法向 |
| 双阈值连接（Hysteresis） | 通过八邻域连接保留与强边缘相连的弱边缘 | 高阈值 0.75，低阈值 0.4875 |
| 连通域过滤 | 根据组件像素数抑制离散响应 | 最小组件像素数为图像对角线的 0.6% |
| 局部断点连接 | 判断组件端点距离、方向及间隔概率 | 最大连接距离为 0，验证搜索未产生进一步增益 |

### 验证集消融结果

| 设置 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| 原始 RF | 0.5000 | 0.7305 | 0.5937 |
| NMS | 0.8584 | 0.6085 | 0.7122 |
| NMS + 双阈值 | 0.7473 | 0.7929 | 0.7694 |
| NMS + 双阈值 + 过滤（优化 RF） | 0.7927 | 0.7620 | **0.7771** |
| 移除 NMS | 0.2160 | 0.8860 | 0.3473 |
| 移除双阈值 | 0.9160 | 0.4808 | 0.6306 |
| 移除过滤 | 0.7473 | 0.7929 | 0.7694 |
| 移除断点连接 | 0.7927 | 0.7620 | 0.7771 |

NMS 是提升精确率的主要因素，双阈值连接通过恢复部分弱边缘提升召回率，连通域过滤在验证集上进一步平衡 P 与 R。断点连接为已经实现和试验的模块，最终参数下未启用。消融证据见 [验证集数据](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/ablation_validation_summary.csv)、[消融图](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/validation_ablation.png)。

### 完整测试集优化效果

| 数据集 | 算法 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| BIPEDv2 | Canny | 0.7369 | 0.6841 | 0.7095 |
| BIPEDv2 | 原始 RF | 0.5232 | 0.7406 | 0.6132 |
| BIPEDv2 | 优化 RF | **0.8416** | **0.7521** | **0.7944** |
| BSDS500 | Canny | **0.5475** | 0.6201 | 0.5815 |
| BSDS500 | 原始 RF | 0.4137 | 0.5817 | 0.4835 |
| BSDS500 | 优化 RF | 0.5101 | **0.7103** | **0.5937** |

BIPEDv2 优化 RF 相对原始 RF 的 Precision 提升 31.84 个百分点、F1 提升 18.12 个百分点。BSDS500 相应提升 9.64、11.02 个百分点。相对 Canny，优化 RF 在 BIPEDv2 与 BSDS500 上的 F1 分别提高约 8.49、1.22 个百分点，BSDS500 的精确率仍低于 Canny。BIPEDv2 测试集仅使用 NMS 与双阈值的 F1 为 0.7963、Precision 为 0.8053，加入过滤的固定最优配置具有更高 Precision 0.8416，但测试 F1 略低至 0.7944，报告应保留验证集选参结果。

第四阶段同次运行的平均处理时间为 BIPEDv2 4392.65 ms/图（原始 RF）和 4530.02 ms/图（优化 RF），BSDS500 770.44 ms/图和 790.38 ms/图。优化处理相对原始输出增加约 137.37 ms/图与 19.95 ms/图，同次测量的原始模型推理占主要开销。详见 [候选配置](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/validation_candidates.csv)、[所选参数](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/selected_config.json)、[完整测试指标](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/test_summary.csv)、[增益统计](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/outcomes.json)、[测试对照图](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/test_comparison.png)、[典型原图与边缘对照](../results/images/postprocessing/rf_postprocessing_20261226_194841_148083/biped/test/comparison/001_rgbr__RGB_008.png)。

## 七、阶段五，噪声、光照、对比度和模糊干扰

固定前序阶段的 Canny、原始 RF 和优化 RF 参数，以原始图像为对照，针对 BIPEDv2 50 张和 BSDS500 200 张测试图生成四类共 13 个干扰条件，并保留原始标注。每张图像包含原始条件在内共进行 14×3 次算法评价，两套数据集总计 10,500 次。其中原始图像条件的匹配计数与前序正式实验一致。

| 干扰类别 | 强度参数 | 操作说明 |
| --- | --- | --- |
| 高斯噪声 | sigma=5、15、30 | 在 8 位像素强度单位下增加高斯噪声，同一图像不同强度基于同一噪声场 |
| 光照 | -60、-30、+30、+60 | 像素亮度全局偏移 |
| 对比度 | 0.8、0.6、0.4 | 以每个颜色通道均值为中心缩放 |
| 高斯模糊 | sigma=1、2、3 | 使用不同尺度高斯核平滑 |

### 四类干扰的平均边界 F1

| 数据集 | 算法 | 噪声 | 光照 | 对比度 | 模糊 |
| --- | --- | ---: | ---: | ---: | ---: |
| BIPEDv2 | Canny | 0.7069 | 0.6820 | 0.4111 | 0.3751 |
| BIPEDv2 | 原始 RF | 0.5741 | 0.6184 | 0.5035 | 0.2777 |
| BIPEDv2 | 优化 RF | **0.7574** | **0.7762** | **0.6078** | **0.3852** |
| BSDS500 | Canny | **0.5798** | 0.5709 | 0.3945 | **0.4729** |
| BSDS500 | 原始 RF | 0.4581 | 0.4845 | 0.4209 | 0.2667 |
| BSDS500 | 优化 RF | 0.5722 | **0.5897** | **0.5394** | 0.3880 |

### 代表性强干扰条件的边界 F1

| 数据集 | 条件 | Canny | 原始 RF | 优化 RF |
| --- | --- | ---: | ---: | ---: |
| BIPEDv2 | 高斯噪声 sigma=30 | **0.7013** | 0.5048 | 0.6968 |
| BSDS500 | 高斯噪声 sigma=30 | **0.5775** | 0.4232 | 0.5465 |
| BIPEDv2 | 对比度 0.4 | 0.1234 | 0.3322 | **0.4378** |
| BSDS500 | 对比度 0.4 | 0.1769 | 0.3433 | **0.4686** |
| BIPEDv2 | 高斯模糊 sigma=3 | **0.1148** | 0.0052 | 0.0276 |
| BSDS500 | 高斯模糊 sigma=3 | **0.3456** | 0.0152 | 0.0799 |

优化 RF 对低对比度和本实验所设光照变化体现出较大优势，BIPEDv2 噪声平均 F1 也显著高于原始 RF。对两数据集的强噪声以及 BSDS500 全部模糊强度平均值，Canny 表现更好。严重模糊条件下的 RF 性能下降尤其明显，可能与梯度、纹理和局部结构信息衰减及训练数据分布变化有关，值得在结论中讨论。

推荐使用同一图像的两个真实输出说明成功和失败场景。[低对比度效果对照](../results/images/robustness/robustness_20261227_151453_202789/contrast_factor_0p4/biped/comparison/001_rgbr__RGB_008.png)，[严重模糊效果对照](../results/images/robustness/robustness_20261227_151453_202789/blur_sigma_3/biped/comparison/001_rgbr__RGB_008.png)。完整数据见 [条件汇总](../results/metrics/robustness/robustness_20261227_151453_202789/condition_summary.csv)、[家族汇总](../results/metrics/robustness/robustness_20261227_151453_202789/family_summary.csv) 与 [F1 曲线](../results/figures/robustness/robustness_20261227_151453_202789/robustness_f1_curves.png)。

### 综合鲁棒性与运行效率

先在每一干扰类别内对不同强度求平均，再对四类干扰等权平均。F1 保持率为相同测试集受干扰 F1 与原始图像 F1 的比值。下表为四类等权平均的正式指标。

| 数据集 | 算法 | Precision | Recall | F1 | F1 保持率 | 平均时间 (ms/图) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BIPEDv2 | Canny | 0.8219 | 0.4777 | 0.5438 | 76.64% | 1.92 |
| BIPEDv2 | 原始 RF | 0.6918 | 0.4855 | 0.4934 | **80.47%** | 3442.87 |
| BIPEDv2 | 优化 RF | **0.8860** | **0.5469** | **0.6316** | 79.52% | 3577.59 |
| BSDS500 | Canny | **0.6204** | 0.4767 | 0.5045 | 86.75% | 0.67 |
| BSDS500 | 原始 RF | 0.4836 | 0.4195 | 0.4075 | 84.29% | 555.39 |
| BSDS500 | 优化 RF | 0.5704 | **0.5537** | **0.5223** | **87.97%** | 571.36 |

优化 RF 在两数据集上均取得最高四类平均 F1，分别较 Canny 高约 8.79、1.78 个百分点。原始 RF 在 BIPEDv2 的 F1 保持率较高但绝对 F1 偏低，说明保持率需结合原始及干扰指标共同解释。Canny 的处理时间远短于两个 RF 方案。运行时间包括相应算法的预处理、特征提取、推理与后处理，干扰生成、数据读写及匹配评价耗时单独排除。运行时间来自各自实验环境的测量，可反映量级差异，机器、图像尺寸与运行负载也会影响绝对值。

数据见 [整体汇总](../results/metrics/robustness/robustness_20261227_151453_202789/overall_summary.csv)、[逐图记录](../results/metrics/robustness/robustness_20261227_151453_202789/per_image.csv)、[原始条件核对](../results/metrics/robustness/robustness_20261227_151453_202789/clean_comparison.csv) 与 [综合精度速度图](../results/figures/robustness/robustness_20261227_151453_202789/robustness_overall_comparison.png)。

## 八、15 项实验素材索引

每项实验的 CSV 记录候选实际数值，适合导出论文表格。PNG 图表为完整运行生成的成果。链接以本文件所在的 `docs/` 目录为基准，数据集、模型和实验产物由本地正式运行保存。

| 序号 | 实验 | 数据文件 | 图表 |
| ---: | --- | --- | --- |
| 1 | 预处理方法对比 | [BIPEDv2 CSV](../results/metrics/biped_20261226_141634_625076/preprocessing_comparison.csv)、[BSDS500 CSV](../results/metrics/bsds500_20261226_141547_170594/preprocessing_comparison.csv) | [BIPEDv2](../results/figures/biped_20261226_141634_625076/preprocessing_comparison.png)、[BSDS500](../results/figures/bsds500_20261226_141547_170594/preprocessing_comparison.png) |
| 2 | Sobel、LoG、Canny | [BIPEDv2 CSV](../results/metrics/biped_20261226_141634_625076/test_summary.csv)、[BSDS500 CSV](../results/metrics/bsds500_20261226_141547_170594/test_summary.csv) | [BIPEDv2](../results/figures/biped_20261226_141634_625076/algorithm_comparison.png)、[BSDS500](../results/figures/bsds500_20261226_141547_170594/algorithm_comparison.png) |
| 3 | Canny 阈值和尺度 | [BIPEDv2 CSV](../results/metrics/biped_20261226_141634_625076/canny_threshold_scale.csv)、[BSDS500 CSV](../results/metrics/bsds500_20261226_141547_170594/canny_threshold_scale.csv) | [BIPEDv2 阈值尺度](../results/figures/biped_20261226_141634_625076/canny_threshold_scale.png)、[BSDS500 阈值尺度](../results/figures/bsds500_20261226_141547_170594/canny_threshold_scale.png)、[PR 点](../results/figures/biped_20261226_141634_625076/canny_pr.png) |
| 4 | 单类特征比较 | [特征 CSV](../results/metrics/model_training/biped_20261226_191659_161694/feature_experiments.csv)（single_group） | [特征比较](../results/figures/model_training/biped_20261226_191659_161694/feature_experiments.png)、[特征分布](../results/figures/feature_samples/biped_20261226_143908_415443/feature_distribution.png) |
| 5 | 多尺度特征 | [特征 CSV](../results/metrics/model_training/biped_20261226_191659_161694/feature_experiments.csv)（scale） | [特征比较](../results/figures/model_training/biped_20261226_191659_161694/feature_experiments.png) |
| 6 | 多特征融合 | [特征 CSV](../results/metrics/model_training/biped_20261226_191659_161694/feature_experiments.csv)（fusion） | [特征比较](../results/figures/model_training/biped_20261226_191659_161694/feature_experiments.png) |
| 7 | PCA 维数对比 | [PCA CSV](../results/metrics/model_training/biped_20261226_191659_161694/pca_experiments.csv) | [维数比较](../results/figures/model_training/biped_20261226_191659_161694/pca_comparison.png) |
| 8 | 不同机器学习模型 | [训练 CSV](../results/metrics/model_training/biped_20261226_191659_161694/trained_models.csv)、[整图测试 CSV](../results/metrics/model_evaluation/biped_models_20261226_191838_764559/test_summary.csv) | [测试精度](../results/figures/model_evaluation/biped_models_20261226_191838_764559/test_boundary_comparison.png)、[验证阈值](../results/figures/model_evaluation/biped_models_20261226_191838_764559/validation_thresholds.png) |
| 9 | 正负样本比例 | [比例 CSV](../results/metrics/model_training/biped_20261226_191659_161694/sampling_ratio_experiments.csv)、[采样逐图 CSV](../results/metrics/feature_samples/biped_20261226_143908_415443/per_image_samples.csv) | [比例比较](../results/figures/model_training/biped_20261226_191659_161694/sample_ratio_comparison.png)、[训练样本分布](../results/figures/feature_samples/biped_20261226_143908_415443/training_sample_distribution.png) |
| 10 | 模型超参数 | [超参数 CSV](../results/metrics/model_training/biped_20261226_191659_161694/hyperparameter_experiments.csv) | [超参数比较](../results/figures/model_training/biped_20261226_191659_161694/hyperparameter_comparison.png) |
| 11 | RF 后处理 | [参数搜索 CSV](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/validation_candidates.csv)、[对比 CSV](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/baseline_comparison.csv) | [参数搜索](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/validation_search.png)、[模块搜索](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/validation_module_search.png) |
| 12 | 后处理消融 | [验证消融 CSV](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/ablation_validation_summary.csv)、[测试 CSV](../results/metrics/postprocessing/rf_postprocessing_20261226_194841_148083/test_summary.csv) | [验证消融](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/validation_ablation.png)、[BIPEDv2 测试消融](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/biped_test_ablation.png) |
| 13 | 高斯噪声鲁棒性 | [条件 CSV](../results/metrics/robustness/robustness_20261227_151453_202789/condition_summary.csv)（noise） | [F1 曲线](../results/figures/robustness/robustness_20261227_151453_202789/robustness_f1_curves.png)、[保持率](../results/figures/robustness/robustness_20261227_151453_202789/robustness_family_retention.png) |
| 14 | 光照、对比度及模糊鲁棒性 | [条件 CSV](../results/metrics/robustness/robustness_20261227_151453_202789/condition_summary.csv)（lighting、contrast、blur）、[类别 CSV](../results/metrics/robustness/robustness_20261227_151453_202789/family_summary.csv) | [精确率](../results/figures/robustness/robustness_20261227_151453_202789/robustness_precision_curves.png)、[召回率](../results/figures/robustness/robustness_20261227_151453_202789/robustness_recall_curves.png) |
| 15 | 综合场景精度和耗时 | [整体鲁棒性 CSV](../results/metrics/robustness/robustness_20261227_151453_202789/overall_summary.csv)、[原始条件对比 CSV](../results/metrics/robustness/robustness_20261227_151453_202789/clean_comparison.csv) | [综合鲁棒性与速度](../results/figures/robustness/robustness_20261227_151453_202789/robustness_overall_comparison.png)、[后处理耗时](../results/figures/postprocessing/rf_postprocessing_20261226_194841_148083/test_runtime_components.png)、[模型耗时](../results/figures/model_evaluation/biped_models_20261226_191838_764559/test_inference_time.png) |

## 九、系统展示素材

系统通过 [统一识别接口](../src/detectors/system.py) 复用完整随机森林模型、三种检测器和最终边缘后处理参数。[Streamlit 界面](../app.py) 支持单张图像上传、Canny 对照参数选择、原图及概率图展示、三种白底黑线结果、耗时统计与 PNG 下载。[系统配置](../configs/system.json) 固定模型路径和实验参数。

### 真实单图演示结果

| 样例 | 原始尺寸 | Canny (ms) | 原始 RF (ms) | 优化 RF (ms) | 素材 |
| --- | --- | ---: | ---: | ---: | --- |
| BIPEDv2 RGB_008 | 1280 × 720 | 35.61 | 4039.43 | 4176.23 | [三算法效果对照](../results/images/demo/image_20261227_164549_782103/result_comparison.png)、[处理记录](../results/images/demo/image_20261227_164549_782103/summary.json) |
| BSDS500 100007 | 481 × 321 | 30.81 | 844.08 | 862.92 | [三算法效果对照](../results/images/demo/image_20261227_164546_469482/result_comparison.png)、[处理记录](../results/images/demo/image_20261227_164546_469482/summary.json) |

上述耗时为单次系统演示的实测值，综合效率以第五阶段完整测试集汇总为依据。两张图像的三种检测结果和概率图均已与正式实验对应输出逐像素核验，生成的 PNG 保持原始分辨率。

可直接使用 [BIPEDv2 优化边缘图](../results/images/demo/image_20261227_164549_782103/optimized_rf.png)、[BIPEDv2 概率图](../results/images/demo/image_20261227_164549_782103/rf_probability.png)、[BSDS500 优化边缘图](../results/images/demo/image_20261227_164546_469482/optimized_rf.png) 与 [BSDS500 概率图](../results/images/demo/image_20261227_164546_469482/rf_probability.png) 作为报告和演示素材。

### 界面验证情况

Streamlit 1.69.0 的 AppTest 使用上述两张真实图像完成了上传、识别、三种结果及下载控件展示、参数切换和重运行缓存检查。无效文件能够触发错误提示并清除旧识别结果，本地 Streamlit 服务健康检查返回 HTTP 200。

真实浏览器界面截图和点击下载验证因自动审批额度限制尚待补充，完成后可在本节加入实机截图。当前已有的三算法效果对照图为系统单图识别的实际输出。

## 十、结论与展望写作要点

1. 本项目实现了公开数据集检查、传统检测器、25 维特征工程、像素采样、监督学习、后处理和四类复杂干扰评价的完整静态图像边缘识别流程。
2. 随机森林在现有组级留出的三个模型中得到最高 sampled AP，达到 0.7829。原始模型整图边界 F1 分别为 0.6132、0.4835，几何后处理有必要。
3. 以验证集选出的 NMS、双阈值连接及过滤组合处理概率图，BIPEDv2、BSDS500 的完整测试 F1 分别达到 0.7944、0.5937，相对原始随机森林均明显改善。BSDS500 跨数据集 F1 改进幅度有限，标注规则和场景分布差异可能影响泛化。
4. 干扰综合评价中优化模型的四类平均 F1 分别为 0.6316、0.5223。对低对比度和光照变化的适应是其优势，强噪声和严重模糊对当前方法仍有挑战。
5. 受限于整图特征提取和随机森林推理开销，本系统适合单张静态图像处理和实验展示。后续可考虑多尺度特征计算加速，使用模糊、噪声增强的训练样本改善分布鲁棒性，以及采用更多公开数据集和正式 BSDS 基准协议检验结论。

## 十一、参考文献与复现依据

- Canny, J. *A Computational Approach to Edge Detection*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1986.
- Poma 等. *Dense Extreme Inception Network: Towards a Robust CNN Model for Edge Detection*. WACV, 2020. [论文](https://openaccess.thecvf.com/content_WACV_2020/html/Poma_Dense_Extreme_Inception_Network_Towards_a_Robust_CNN_Model_for_WACV_2020_paper.html)
- Arbeláez 等. *Contour Detection and Hierarchical Image Segmentation*. IEEE TPAMI, 2011. [BSDS500 数据集与基准](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
- Breiman, L. *Random Forests*. Machine Learning, 2001.
- BIPED 官方数据及说明。[项目仓库](https://github.com/xavysp/MBIPED)
- Scikit-learn 图像组级留出与概率校准方法。[GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)、[CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)

各阶段正式运行的配置位于 [baseline.json](../configs/baseline.json)、[features.json](../configs/features.json)、[models.json](../configs/models.json)、[postprocessing.json](../configs/postprocessing.json)、[鲁棒性正式运行参数](../results/metrics/robustness/robustness_20261227_151453_202789/run_config.json)。更多命令、目录及数据获得方式见 [项目 README](../README.md)。
