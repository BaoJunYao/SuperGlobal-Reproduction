# SuperGlobal 图像检索与重排序论文复现

本项目是 Multimedia Data Analysis and Retrieval 课程的论文复现实验。使用基于 ResNet-50 的全局特征提取方法和 SuperGlobal 重排序算法，在 Revisited Oxford 5k（ROxford5k）建筑图片数据集上完成图像检索实验。

- **论文** [Global Features are All You Need for Image Retrieval and Reranking](https://arxiv.org/abs/2308.06954)，ICCV 2023
- **官方代码** [SuperGlobal](https://github.com/ShihaoShao-GH/SuperGlobal)，复现使用的提交为 [8694696](https://github.com/ShihaoShao-GH/SuperGlobal/tree/86946964b907e6f28a7264add2c15640fae30009)
- **复现范围** 论文表 1 的 RN50、标准 ROxford5k、关闭重排序与 Top 400 重排序两组设置

本次在 AutoDL 上完成实测。Medium mAP 从 **83.83% 提升至 88.21%**，Hard mAP 从 **67.65% 提升至 75.58%**，分别提高 4.38 和 7.93 个百分点。

## 1. 项目背景

### 图像检索（Image Retrieval）

假设用户提供一张牛津大学建筑照片，系统需要从 4993 张图库图片中搜索同一栋建筑的其他照片。拍摄角度、距离、光照和遮挡会改变建筑的外观，而不同建筑也可能拥有相似的柱子、窗户和屋顶。这个任务称为实例级图像检索（Instance-level Image Retrieval）。

| 任务 | 输入 | 输出 |
| --- | --- | --- |
| 图像分类 | 一张建筑照片 | 建筑类别 |
| 图像检索 | 一张查询照片 | 按相关程度排列的图库图片列表 |

图像检索希望相关图片尽可能排在前面，因此评价时需要考虑检索顺序。

### 为什么需要重排序（Reranking）？

初始检索可以快速按照图像特征相似度生成排名，外观相似的错误图片有时也会出现在前几名。重排序进一步分析这些高排名候选图片，改善检索结果。传统两阶段系统常用全局特征完成初始检索，再通过局部特征匹配完成重排序。局部特征匹配通常需要更多的计算和存储。

SuperGlobal 的主要改进包括以下两项。

- 改进全局特征的聚合方式，提高图像描述符的表达能力。
- 使用全局特征完成重排序，通过候选图片之间的相似关系增强描述符，并改善初始排名。

## 2. 项目结构与整体流程

```text
SuperGlobal-Reproduction/
├── run.sh             # 实验启动入口
├── prepare.py         # 输入检查和数据准备
├── evaluate.py        # 评测主程序及实验结果导出
├── upstream/          # 官方 SuperGlobal 源码
│   ├── core/          # 加载权重、图像处理
│   ├── model/         # ResNet-50 特征提取
│   ├── modules/
│   │   ├── coarse_retrieval/  # 全局特征聚合
│   │   └── reranking/         # 特征增强和重排序
│   └── test/          # 数据读取与检索指标计算
├── inputs/            # 原始数据包、标注、模型权重（运行前准备）
├── data/roxford5k/    # 已解压图片与标注（准备后生成）
├── assets/            # 实验过程截图
├── results/           # 实测成绩、日志与 Top 5 检索结果
└── README.md
```

```mermaid
flowchart TD
    A["查询图和图库图"] --> B["图像预处理"]
    B --> C["ResNet-50 与 SuperGlobal 特征聚合"]
    C --> D["L2 归一化的 2048 维向量"]
    D --> E["余弦相似度计算和初始排序"]
    E --> F["初排评估 rerank_off"]
    E --> G["Top 400 候选图特征增强"]
    G --> H["查询特征扩展与重排序"]
    H --> I["重排评估 rerank_top400"]
    F --> J["对照成绩与 Top 5 结果"]
    I --> J
```

主要代码阅读入口如下。

| 文件 | 功能 |
| --- | --- |
| [run.sh](run.sh) | 准备、单图检查与评测的命令入口 |
| [prepare.py](prepare.py) | 校验模型权重、标注及图片 ZIP 并解压 |
| [evaluate.py](evaluate.py) | 两组对照实验的主程序 |
| [resnet.py](upstream/model/resnet.py) | ResNet-50 与 SuperGlobal 特征聚合 |
| [MDescAug.py](upstream/modules/reranking/MDescAug.py) | 候选图描述符增强 |
| [RerankwMDA.py](upstream/modules/reranking/RerankwMDA.py) | 查询描述符扩展与最终重排 |
| [test_utils.py](upstream/test/test_utils.py) | 图像特征提取及评测协议 |
| [evaluate.py（评测函数）](upstream/test/evaluate.py) | AP、mAP 等检索指标的计算 |

## 3. 数据集与预训练模型

本实验使用 [Revisited Oxford 5k](https://cmp.felk.cvut.cz/revisitop/)（ROxford5k）数据集。

| 数据 | 数量 | 用途 |
| --- | ---: | --- |
| Query Images | 70 | 待检索的查询图片 |
| Gallery Images | 4993 | 检索范围 |
| Total | 5063 | 实验使用的图像文件 |

运行前在 `inputs/` 中准备三个文件。`prepare.py` 可以自动下载并检查它们，也支持手动提供已下载的文件。

| 文件名 | 作用 | 来源 |
| --- | --- | --- |
| `oxford5k.zip` | 建筑图片 | [Oxford5k 图片下载](https://www.kaggle.com/datasets/vadimshabashov/oxford5k) |
| `gnd_roxford5k.pkl` | 查询、图库列表、查询裁剪区域及相关性标注 | [RevisitOP 标注](https://cmp.felk.cvut.cz/revisitop/) |
| `CVPR2022_CVNet_R50.pyth` | CVNet 官方预训练权重，141090373 字节 | [作者提供的 R50 权重](https://drive.google.com/file/d/1TNMrFY65ZMre9bWoUvLLKnIYv34h0pLB/view) · [CVNet](https://github.com/sungonce/CVNet) |

大型数据文件及生成的数据目录由 `.gitignore` 管理，复现实验时按以上来源准备；项目中保留了实际实验日志、成绩、Top 5 记录及截图。

以查询 `ashmolean_000005.jpg` 为例，文件尺寸为 1024 × 768，官方标注指定的目标框为 `(398.9, 220.3, 625.1, 456.4)`。数据加载程序根据坐标裁剪查询图，图库图按完整图像处理，然后完成颜色归一化等预处理。[数据读取代码](upstream/test/dataset.py)

CVNet 的预训练权重为 ResNet-50 提供已有的模型参数，本次实验直接进行特征提取和评测。

## 4. SuperGlobal 特征提取

### ResNet-50 与全局特征

ResNet-50 从图像像素中提取能够表达纹理、形状和结构等视觉信息的特征。SuperGlobal 对特征图进行聚合，将每张图片表示为一个 2048 维向量。

最终得到查询特征矩阵 $Q\in\mathbb{R}^{70\times2048}$，图库特征矩阵 $X\in\mathbb{R}^{4993\times2048}$。

全局特征使用一个整体向量描述图像，局部特征则对应图像中的局部区域或关键点。全局向量便于进行大批量相似度计算。

### GeM+

GeM（Generalized Mean Pooling）用于将特征响应聚合到一个整体表示中。

$$
\operatorname{GeM}(x)=\left(\frac{1}{n}\sum_{i=1}^{n}x_i^p\right)^{1/p}
$$

以非负特征响应 $x=[1,1,5]$ 为例，平均池化得到约 2.33，取 $p=2$ 的 GeM 得到 3。较大的响应在聚合结果中占有更大权重。当 $p=1$ 时等价于平均池化。

论文通过 GeM+ 在推理时调整 GeM 的池化参数，以增强具有区分能力的特征。本次官方实现使用 $p=4.6$。[GeM+ 代码](upstream/modules/coarse_retrieval/gemp.py)

### Regional-GeM 与 Scale-GeM

- Regional-GeM 在特征图上进行区域聚合，再与原始特征融合。本次窗口大小为 5 × 5，区域池化参数为 2.5，有助于保留建筑区域的结构信息。[实现](upstream/modules/coarse_retrieval/rgem.py)
- Scale-GeM 使用三个图像尺度（0.7071、1.0、1.4142）提取特征，然后进行最大池化聚合，综合不同分辨率下的视觉信息。[实现](upstream/modules/coarse_retrieval/sgem.py)
- 官方模型还将部分 ReLU 激活层的下限调整为 0.014。[网络实现](upstream/model/resnet.py)

三个 GeM 模块及相关设置在本次的两组检索实验中均启用。[论文第 3 节](https://openaccess.thecvf.com/content/ICCV2023/papers/Shao_Global_Features_are_All_You_Need_for_Image_Retrieval_and_ICCV_2023_paper.pdf#page=4)

## 5. 初始检索（Initial Retrieval）

提取特征后，程序对向量进行 L2 归一化。对于查询向量 $q$ 和图库向量 $x$，余弦相似度为：

$$
\operatorname{sim}(q,x)=\frac{q^\top x}{\lVert q\rVert_2\lVert x\rVert_2}
$$

向量归一化后，余弦相似度可以由点积得到。程序通过矩阵乘法

$$
S=XQ^\top
$$

计算 4993 × 70 的相似度矩阵，共 349510 个相似度分数。接下来按相似度从高到低生成初始排名。

```python
initial = torch.argsort(-(gallery @ queries.T), dim=0)
baseline = score(config, initial)
```

`gallery @ queries.T` 批量计算相似度，`argsort` 返回排序后的图库索引。对相似度取负使升序排序对应原分数的降序。每列代表一个查询。该初始检索设置在结果中命名为 `rerank_off`。

## 6. SuperGlobal 重排序（Reranking）

### Top 400 候选图与特征增强

每个查询从初排中选取前 400 张候选图片。对于每个候选图，程序根据全局特征相似度寻找近邻进行加权聚合。

| 参数 | 含义 | 本次取值 |
| --- | --- | ---: |
| $M$ | 重排序候选数 | 400 |
| $K$ | 候选图近邻数 | 9 |
| $\beta$ | 近邻权重系数 | 0.15 |

候选图自身和 9 个近邻，共 10 个特征向量参与聚合。论文中增强后的描述符可以写为：

$$
\widetilde{x}_i=\frac{x_i+\sum_{j=1}^{K}\beta s_{ij}x_j}{1+\sum_{j=1}^{K}\beta s_{ij}}
$$

$x_i$ 为原始候选描述符，$x_j$ 为近邻描述符，$s_{ij}$ 是二者的相似度。这样可以在保留当前图像信息的同时融入相似候选图的信息。[MDescAug.py](upstream/modules/reranking/MDescAug.py)

### 查询特征扩展与最终重排

程序首先计算原始查询与增强后候选特征的相似度 $S_1$，再从高排名候选图的增强特征中通过最大池化得到扩展查询向量，并计算第二组分数 $S_2$。最终相似度采用平均值。

$$
S_{\text{final}}=\frac{S_1+S_2}{2}
$$

本次使用的官方实现中，两路分数关联已经增强的候选特征。程序按照最终分数重新排列前 400 张图片，并接上后续的原始图库排名。

```python
final = rerank(gallery, queries, initial, rerank_batch_size)
```

该设置在实验结果中称为 `rerank_top400`。[RerankwMDA.py](upstream/modules/reranking/RerankwMDA.py) · [论文第 4 节](https://openaccess.thecvf.com/content/ICCV2023/papers/Shao_Global_Features_are_All_You_Need_for_Image_Retrieval_and_ICCV_2023_paper.pdf#page=5)

## 7. 评测指标

### Precision、Recall、AP 和 mAP

Precision（精确率）衡量返回图片中相关图片的比例，Recall（召回率）衡量全部相关图片中已被检索出的比例。例如，图库一共有 10 张正确图片，系统返回 5 张，其中 4 张正确，此时 Precision 为 80%，Recall 为 40%。

AP（Average Precision）衡量一个查询的排名质量，mAP（Mean Average Precision）是全部有效查询 AP 的平均值。

$$
mAP=\frac{1}{N}\sum_{i=1}^{N}AP_i
$$

假设图库有 3 张相关图片，方法 A 的相关图片排在第 1、3、5 名，方法 B 排在第 1、2、3 名。按本项目采用的 ROxford5k 梯形积分 AP 计算函数，方法 A 的 AP 约为 71.11%，方法 B 为 100%。检索排名的改善会反映在 mAP 中。[实际计算函数](upstream/test/evaluate.py)

### ROxford5k 评测协议

| 协议 | 计为正确的图片 | 评测时忽略的图片 |
| --- | --- | --- |
| Easy | Easy | Hard、Junk |
| Medium | Easy 和 Hard | Junk |
| Hard | Hard | Easy、Junk |

完整图库排名用于计算 mAP，另行导出的 Top 5 结果用于定性分析。

## 8. 实验环境和复现步骤

实际评测在 2026 年 12 月 17 日完成。

| 配置 | 实际值 |
| --- | --- |
| 算力平台 | AutoDL，单张 GPU |
| GPU | NVIDIA RTX 6000D，85651 MiB |
| 操作环境 | Linux、Python 3.12.3 |
| PyTorch / torchvision | 2.8.0+cu128 / 0.23.0+cu128 |
| CUDA 运行时 | 12.8 |
| 模型 | RN50，2048 维全局特征 |
| 重排序 | Top 400，70 个查询一次处理 |
| 评测耗时 | 约 1.8 分钟（包含模型加载、特征提取和评测） |

### 环境配置

准备 Linux GPU 实例，例如安装 CUDA 版 PyTorch、匹配的 torchvision 和 Python 3.12 的 AutoDL 官方镜像。RTX 6000D 等 Blackwell GPU 使用支持其架构的镜像，本次使用 CUDA 12.8。建议数据盘至少预留 8 GB。[AutoDL 镜像](https://www.autodl.com/docs/base_config/) · [PyTorch 安装版本](https://pytorch.org/get-started/previous-versions/)

在实例终端进入数据盘，本例为 AutoDL 的 `/root/autodl-tmp`，克隆仓库后准备数据。

```bash
cd /root/autodl-tmp
git clone https://github.com/BaoJunYao/SuperGlobal-Reproduction.git
cd SuperGlobal-Reproduction
bash run.sh prepare
```

准备脚本会创建虚拟环境，复用镜像预装的 PyTorch，并安装固定版本的 NumPy、OpenCV、yacs、tqdm、gdown。随后校验并准备输入文件。看到“准备完成。已核对 5063 个查询和图库引用的图片文件。”即可继续。

例如，Google Drive 权重或 Kaggle 图片包在云端下载失败时，可以在浏览器下载后通过 JupyterLab 或 SCP 上传到 `inputs/`，使用第 3 节中的三个文件名，再次执行准备命令。

### 单图检查和完整评测

启动 GPU 模式，进入项目目录并顺序执行：

```bash
nvidia-smi
bash run.sh check
bash run.sh evaluate
```

`check` 会加载权重并提取一张查询图的 2048 维特征，看到“检查通过”即可开始评测。完整评测会为新的运行创建一个独立的 `results/<运行编号>/` 目录。

若重排阶段显存不足，可缩小查询的处理批次，同时保持每个查询的 Top 400 候选和全部 70 个查询。

```bash
SG_RERANK_BATCH=8 bash run.sh evaluate
```

如需后台执行长时间评测，可选用以下方式替代前台评测：

```bash
nohup bash run.sh evaluate > evaluation-console.log 2>&1 &
tail -f evaluation-console.log
```

实验完成后下载输出的成绩、日志和 Top 5 文件。按量租用的 AutoDL 实例可在核对结果后关机。[AutoDL VS Code 连接指南](https://www.autodl.com/docs/vscode/) · [数据下载说明](https://api.autodl.com/docs/down/)

## 9. 实验结果与分析

### 定量结果（Quantitative Results）

| 评测协议 | 初排 mAP | Top 400 重排 mAP | 提升（百分点） |
| --- | ---: | ---: | ---: |
| Easy | 94.78% | 96.99% | +2.21 |
| Medium | 83.83% | 88.21% | +4.38 |
| Hard | 67.65% | 75.58% | **+7.93** |

![实际评测终端结果](assets/06_最终分数.png)

两组实验共享同一模型、测试集及已提取的特征，只改变重排序环节。三种评测协议的 mAP 均得到提升，其中 Hard 的提升最大。

### 与原论文的对照

| 评测设置 | 论文 mAP | 实测 mAP | 差值（百分点） |
| --- | ---: | ---: | ---: |
| Medium 初排 | 83.90% | 83.83% | -0.07 |
| Medium 重排 | 88.80% | 88.21% | -0.59 |
| Hard 初排 | 67.70% | 67.65% | -0.05 |
| Hard 重排 | 77.10% | 75.58% | -1.52 |

初排结果与原论文接近，重排序后的提升趋势一致。具体数值偏差的原因尚未通过独立控制实验确认。[原论文表 1](https://openaccess.thecvf.com/content/ICCV2023/papers/Shao_Global_Features_are_All_You_Need_for_Image_Retrieval_and_ICCV_2023_paper.pdf#page=6)

### 定性结果（Qualitative Results）

以实际查询 `ashmolean_000005.jpg` 为例，准备数据后可在 `data/roxford5k/jpg/` 中查看原图及以下候选图片。

| 排名 | 初始检索 | 重排序 |
| ---: | --- | --- |
| 1 | ashmolean_000304（Hard） | ashmolean_000304（Hard） |
| 2 | ashmolean_000097（Easy） | ashmolean_000097（Easy） |
| 3 | ashmolean_000106（Hard） | ashmolean_000302（Hard） |
| 4 | bodleian_000021（Negative） | ashmolean_000028（Easy） |
| 5 | ashmolean_000028（Easy） | ashmolean_000274（Hard） |

重排后，原先位于第 4 名的错误匹配离开 Top 5。对应查询的相关图片数量由 4 张增加至 5 张，其中 Hard 标注的相关图片由 2 张增加至 3 张。这个案例说明排名靠前的实际检索结果得到了改善。

### 结果文件与运行记录

| 文件 | 内容 |
| --- | --- |
| [comparison.csv](results/20261217-230508-cdMk/comparison.csv) | 两组 mAP、增益及论文参考值 |
| [evaluation.log](results/20261217-230508-cdMk/evaluation.log) | 原始完整评测日志 |
| [top5_retrieval.csv](results/20261217-230508-cdMk/top5_retrieval.csv) | 70 个查询在两组设置下的 Top 5 图片，共 700 条记录 |

实验过程截图见 [assets/](assets/)。

- [数据准备](assets/00_数据准备.png)
- [GPU 与脚本检查](assets/01_GPU和脚本.png)
- [单图检查](assets/02_单图检查.png)
- [完整评测启动](assets/03_评测启动.png)
- [查询图特征提取](assets/04_查询特征.png)
- [图库特征和初排](assets/05_图库特征和初排.png)
- [最终成绩](assets/06_最终分数.png)
- [结果文件](assets/07_结果文件.png)

## 10. 复现工作与总结

本次课程项目完成的数据准备、实验环境配置、对照评测流程及结果导出工作，建立在论文作者公开的 SuperGlobal 核心算法和 CVNet 官方预训练权重之上。

项目在标准 ROxford5k 数据集的 RN50 配置下实际验证了 SuperGlobal 重排序的有效性。实验涵盖论文表 1 对应的两项设置，其他骨干网络、Paris 数据集及百万级干扰图库属于后续可继续研究的方向。

### 参考项目与许可

- [SuperGlobal 论文](https://arxiv.org/abs/2308.06954) 与 [官方仓库](https://github.com/ShihaoShao-GH/SuperGlobal)
- [CVNet 官方代码和预训练模型](https://github.com/sungonce/CVNet)
- [Revisiting Oxford and Paris 数据集及评测](https://cmp.felk.cvut.cz/revisitop/)
- `upstream/` 来源于 SuperGlobal 官方仓库，保留了作者版权声明和 [MIT 许可证](upstream/LICENSE)。
