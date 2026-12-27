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

## 6. 第四阶段，随机森林边缘后处理

本阶段复用第三阶段已训练的 BIPEDv2 随机森林模型。原始概率图以无损 `float32` 缓存，避免在不同后处理候选之间反复进行随机森林推理。缓存清单记录模型校验值、图像 ID、尺寸及原始推理耗时。

| 处理模块 | 方法 |
| --- | --- |
| 非极大值抑制 | 基于 Lab 颜色梯度结构张量或概率图 Hessian 脊线法向，沿法向插值比较局部峰值 |
| 双阈值连接 | 按八邻域保留包含强边缘像素的弱边缘连通域 |
| 连通域过滤 | 根据图像对角线比例计算最小组件像素数，去除过小的离散区域 |
| 局部断点连接 | 根据不同组件的端点距离、双端方向及间隔概率证据进行单像素宽度连接 |

参数统一保存于 `configs/postprocessing.json`。验证集依次对原始阈值、NMS 方向与阈值、双阈值比例、组件大小及最大断点距离进行搜索，随后对表现较好的组合进行局部联合搜索。重复设置复用已有的验证结果。

最终优化参数优先从验证集 Precision 和 F1 均高于原始随机森林的候选中选择，以 F1 为主要选择依据。完整消融实验包括逐模块组合和逐模块移除，固定参数后对 BIPEDv2 测试集进行顺序消融评价，并对 BSDS500 测试集进行原始随机森林与优化随机森林的跨数据集对比。

### 运行完整后处理实验

```powershell
.\.venv\Scripts\python.exe -B -m experiments.run_postprocessing --model-dir checkpoints/model_training/biped_20261226_191659_161694 --biped-root datasets/BIPED --bsds-root datasets/BSDS500
```

添加 `--limit 2` 可分别使用两张验证及测试图像检查完整流程。正式实验使用全部 40 张 BIPEDv2 验证图、50 张 BIPEDv2 测试图和 200 张 BSDS500 测试图。

### 实验产物

- `results/cache/postprocessing/<run_id>/` 保存原始随机森林概率图及完整缓存清单。
- `results/metrics/postprocessing/<run_id>/` 保存参数搜索、验证集消融、逐图测试、汇总指标、选定配置及优化增益。
- `results/images/postprocessing/<run_id>/` 保存原图、边缘标注、概率图、各阶段白底黑线结果及效果对照。
- `results/figures/postprocessing/<run_id>/` 保存验证参数、消融、测试指标、组件数量和耗时对比图表。

边缘评价沿用前阶段的距离容忍匹配，时间统计分别记录随机森林特征提取与推理、后处理及两者的合计时间。组件数量与平均组件像素数作为轮廓连通性的描述性统计。

### v0.4.0 选定参数与实验结果

完整验证集搜索选定的参数已记录在 `configs/postprocessing.json` 的 `selected_settings` 字段，来源于正式运行 `rf_postprocessing_20261226_194841_148083`。

最终配置使用 Lab 结构张量法向、高阈值 0.75、低阈值 0.4875、最小连通域长度为图像对角线的 0.6%。断点连接已经实现并经过对照实验，最终选定的最大连接距离为零。

| 数据集 | 原始 RF Precision | 优化后 Precision | 原始 RF F1 | 优化后 F1 |
| --- | ---: | ---: | ---: | ---: |
| BIPEDv2 | 0.5232 | 0.8416 | 0.6132 | 0.7944 |
| BSDS500 | 0.4137 | 0.5101 | 0.4835 | 0.5937 |

后续系统可将上述 `selected_settings` 与完整配置传给 `src.postprocessing.edge_refinement.refine_edges`，在已生成的随机森林概率图上应用固定的优化过程。

## 7. 第五阶段，复杂环境鲁棒性实验

本阶段在 BIPEDv2 全部 50 张测试图及 BSDS500 全部 200 张测试图上评价 Canny、原始随机森林与优化随机森林。每张图像使用原始图像对照及 13 种干扰条件，共 10,500 次完整图像算法评价。

| 干扰 | 参数 |
| --- | --- |
| 高斯噪声 | 标准差 5、15、30，8 位像素强度单位 |
| 光照 | 亮度偏移 -60、-30、+30、+60 |
| 对比度 | 以每通道均值为中心，按 0.8、0.6、0.4 倍调整 |
| 高斯模糊 | 标准差 1、2、3 像素 |

每张图像使用确定性的图像级随机种子，三个噪声级别共用同一标准高斯噪声场。所有检测器使用相同的受干扰图像及原始边缘标注。Canny 采用第一阶段各数据集验证集选出的参数，原始随机森林和优化随机森林沿用第三、第四阶段确定的配置。

原始图像的随机森林概率图复用第四阶段无损缓存，受干扰图像的概率在每次评价时计算一次，供原始和优化随机森林共享。

### 运行鲁棒性实验

```powershell
.\.venv\Scripts\python.exe -B -m experiments.run_robustness --model-dir checkpoints/model_training/biped_20261226_191659_161694 --clean-cache results/cache/postprocessing/rf_postprocessing_20261226_194841_148083 --biped-root datasets/BIPED --bsds-root datasets/BSDS500
```

添加 `--limit 2` 可在两个数据集各两张图像上进行小样本检查。每项数据集与干扰组合完成后独立保存指标，长时间运行中若出现中断，可使用原始运行命令并添加 `--resume-run <run_id>` 继续执行。恢复时程序核对数据集、模型校验值和实验参数。

### 评价与输出

- `results/metrics/robustness/<run_id>/conditions/` 保存各个数据集与干扰条件的逐图指标和汇总数据，`progress.json` 记录进度。
- `condition_summary.csv` 保存所有干扰条件的边界 Precision、Recall、F1、相对原始图像的变化及 F1 保持率。
- `family_summary.csv` 保存四类干扰分别在不同强度下的平均指标，`overall_summary.csv` 对四个干扰家族等权平均。
- `results/images/robustness/<run_id>/` 保存原图、干扰图、边缘标注、样例概率图和三种检测器的二值结果及对照图。
- `results/figures/robustness/<run_id>/` 保存各项精度曲线、F1 保持率、整体鲁棒性及处理时间对比。

F1 保持率为受干扰图像集的汇总 F1 除以同一测试图像集在原始条件下的汇总 F1。运行效率统计包含特征提取、模型推理及后处理，干扰生成耗时单独记录。原始随机森林概率图沿用第四阶段缓存所记录的推理时间。

### v0.5.0 完整鲁棒性实验结果

正式运行 `robustness_20261227_151453_202789` 完成全部 28 个数据集与条件组合，共 10,500 次算法评价。以下为四类干扰等权平均的边界 F1。

| 数据集 | Canny | 原始随机森林 | 优化随机森林 |
| --- | ---: | ---: | ---: |
| BIPEDv2 | 0.5438 | 0.4934 | **0.6316** |
| BSDS500 | 0.5045 | 0.4075 | **0.5223** |

低对比度是优化算法的主要优势之一。在对比度降低至 0.4 倍时，BIPEDv2 和 BSDS500 上的优化随机森林 F1 分别为 0.4378 和 0.4686。严重高斯模糊仍是当前方案的薄弱场景，sigma=3 时的 F1 分别降至 0.0276 和 0.0799。

详细数据与图表分别位于 `results/metrics/robustness/robustness_20261227_151453_202789/` 和 `results/figures/robustness/robustness_20261227_151453_202789/`。

## 8. 第六阶段，静态图像边缘识别系统

系统集成使用已验收的随机森林模型和第四阶段选定的后处理参数。单张图像只需生成一次随机森林概率图，即可同时输出 Canny、原始随机森林与优化随机森林的边缘图像。

### 启动可视化界面

在项目根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app.py --server.address 127.0.0.1
```

在浏览器中访问 `http://127.0.0.1:8501`，上传单张图像并开始识别。界面展示原图、随机森林概率图、三种算法的边缘识别结果和检测耗时，可下载原始分辨率的白底黑线 PNG。

系统配置位于 `configs/system.json`。默认使用 BIPEDv2 的 Canny 对照参数，界面也支持选择 BSDS500 参数方案。

### 命令行单图识别

```powershell
.\.venv\Scripts\python.exe -B -m experiments.run_single_image --image "path/to/image.jpg"
```

可添加 `--canny-profile bsds500` 选择另一组 Canny 验证参数。运行结果独立保存在 `results/images/demo/<run_id>/`，包括原图、概率图、三种二值边缘图及处理时间记录。

前五阶段的完整实验素材、结果索引和 30 页报告结构见 [项目报告素材](docs/report_materials.md)。

## 9. 参考资料

- Poma 等，Dense Extreme Inception Network: Towards a Robust CNN Model for Edge Detection，WACV 2020。[论文](https://openaccess.thecvf.com/content_WACV_2020/html/Poma_Dense_Extreme_Inception_Network_Towards_a_Robust_CNN_Model_for_WACV_2020_paper.html)
- Arbelaez 等，Contour Detection and Hierarchical Image Segmentation，TPAMI 2011。[BSDS500 数据集与基准](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
- Scikit-learn，图像组级留出方法。[GroupShuffleSplit 文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
- Scikit-learn，分类器概率校准方法。[CalibratedClassifierCV 文档](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
- Streamlit，交互式应用及测试接口。[App testing 文档](https://docs.streamlit.io/develop/api-reference/app-testing)
