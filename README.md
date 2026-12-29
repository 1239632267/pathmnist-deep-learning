# 深度学习课程期末大作业：MedMNIST 模型设计与对比实验

- 说明：本仓库为公开版本，已删除姓名、学号、邮箱、本机路径和原始 Git 提交历史；数值 2412805 仅作为固定随机种子保留。
- 自选数据集：`pathmnist`（PathMNIST，28×28 彩色组织病理学图像，9 类单标签分类）
- 场景编号：MLP **M5**（带拒判机制的预测）、CNN **C5**（分类依据与背景依赖审查）、Transformer **T5**（自监督预训练与标签效率）
- 操作展示：**D1**（单幅图像预测与概率展示）+ **D3**（Grad-CAM 显著性）

## 1. 选题抽取记录

| 项目 | 内容 |
| --- | --- |
| 随机种子 | 2412805（固定） |
| 候选列表（按说明顺序） | pathmnist, chestmnist, dermamnist, octmnist, pneumoniamnist, retinamnist, breastmnist, bloodmnist, tissuemnist, organamnist, organcmnist, organsmnist |
| 抽取代码 | `random.Random(2412805).choice(candidates)` |
| 抽取结果 | `pathmnist`（候选列表索引 0） |

记录文件：`outputs/tables/draw_record.json`（含 medmnist 版本与 INFO 字段）。

## 2. 运行环境

| 项目 | 版本 / 值 |
| --- | --- |
| Python | 3.12.14 |
| PyTorch | 2.5.1+cu124（CUDA 可用） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB） |
| NumPy | 2.5.5 |
| medmnist | 3.0.2 |
| scikit-learn / matplotlib / torchvision | 见 `requirements.txt` |

本地运行：在项目根目录创建虚拟环境并安装依赖（`requirements.txt` 为完整冻结清单，无需把 `venv/` 放入仓库）：

```powershell
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
# 修改 configs 中需要 GPU/CPU 的逻辑时注意：代码自动选择 cuda（不可用则 cpu）
```

数据会在首次运行时由官方 API 下载到 `data/`（`medmnist` 缓存文件 `pathmnist.npz`，不随仓库提交）；`src/data.py` 的 `load_medmnist()` 默认 `download=True` 并自动创建 `data/`，因此不含数据的克隆副本可直接从 `python -m src.draw_dataset` 开始运行。

## 3. 目录结构

```
dl_final/
├── README.md
├── requirements.txt
├── configs/                  # 每个实验一份 JSON 配置（种子、优化器、超参、权重名）
│   ├── mlp_m5.json           # MLP M5
│   ├── cnn_c5.json           # CNN C5
│   ├── t5_ssl.json           # T5 掩码块重建预训练
│   ├── transformer_t5.json   # T5 预训练后微调（10% 训练标签）
│   └── transformer_t5_scratch.json  # T5 对照：同比例从零训练
├── src/
│   ├── common.py             # 路径、种子、设备、指标（Acc/macro-F1/macro-AUC）、绘图
│   ├── data.py               # 官方 train/val/test、训练集归一化、增强、10% 子集索引
│   ├── models.py             # MLP / SmallCNN / ViT / MaskedPatchAE
│   ├── engine.py             # 训练一步、推理、评估
│   ├── factory.py            # 按配置构建模型与加载预训练编码器
│   ├── train_classifier.py   # 三类分类器统一训练入口
│   ├── train_ssl.py          # T5 自监督预训练入口
│   ├── evaluate.py           # 加载权重，在 val/test 生成预测文件与指标
│   ├── analyze_m5.py         # M5 拒判阈值选择与风险-覆盖率分析
│   ├── analyze_c5.py         # C5 Grad-CAM 与预定义区域遮挡
│   ├── showcase_d1.py        # D1 单幅图像预测概率展示
│   ├── showcase_d3.py        # D3 Grad-CAM 展示
│   ├── draw_dataset.py       # 选题记录、划分表、EDA 与增强示例图
│   └── make_report.py        # 用 python-docx 生成报告 DOCX（PDF 由 LibreOffice 转换）
├── outputs/
│   ├── figures/              # 报告与展示用图
│   ├── logs/                 # 每个 run 的 epoch 日志 CSV 与结果 JSON
│   ├── tables/               # 数据集/划分/比较/阈值等 CSV、JSON 表
│   └── predictions/          # 官方测试顺序的逐样本预测（索引、标签、预测、概率）
├── checkpoints/              # 最佳验证权重（MLP/CNN/Transformer 及 T5 编码器）
└── report/                   # 生成的 PDF 与 DOCX
```

## 4. 数据与划分

- 使用 `medmnist.INFO["pathmnist"]` 获取任务、通道数、标签映射；官方划分直接使用，不重新拆分。
- 训练集 89,996、验证集 10,004、测试集 7,180（训练:验证:测试 ≈ 84.0%:9.3%:6.7%）。
- 归一化统计量（逐通道均值/标准差）**只在训练集**上计算并缓存在 `outputs/tables/normalization.json`；验证/测试仅复用。
- 增强（随机水平翻转 p=0.5 + 旋转 ±10°）**只在训练 batch** 上应用；PathMNIST 为 H&E 组织病理 patch，近似具有方向不敏感性，轻度翻转/旋转用于保持标签语义；验证/测试不增强，也未做重采样。
- 超参数在正式训练前一次性写入 `configs/*.json`（初始提交后未改动），未进行网格搜索或依据测试集调参；逐 epoch 按验证集 Accuracy 选最佳检查点，M5 拒判阈值只在验证集选定。
- T5 的 10% 标签子集：`numpy.random.default_rng(2412805).choice(89996, 9000, replace=False)` 并排序，索引保存为 `outputs/tables/t5_label_indices_frac10.npy/.csv`；预训练与从零对照使用同一子集。
- 统计核对：`outputs/tables/split_summary.csv`、`class_counts.csv`、`dataset_info.json`。

## 5. 运行命令（PowerShell，项目根目录）

```powershell
# 数据记录与 EDA 图
.\venv\Scripts\python -m src.draw_dataset

# 小规模冒烟测试（不覆盖正式权重）
.\venv\Scripts\python -m src.smoke_test

# 训练最佳权重
.\venv\Scripts\python -m src.train_classifier --config configs\mlp_m5.json   # MLP M5
.\venv\Scripts\python -m src.train_classifier --config configs\cnn_c5.json   # CNN C5
.\venv\Scripts\python -m src.train_ssl --config configs\t5_ssl.json          # T5 预训练
.\venv\Scripts\python -m src.train_classifier --config configs\transformer_t5.json         # T5 微调
.\venv\Scripts\python -m src.train_classifier --config configs\transformer_t5_scratch.json # T5 对照（从零）

# 测试集评估（按官方测试顺序保存逐样本预测）
.\venv\Scripts\python -m src.evaluate --config configs\mlp_m5.json
.\venv\Scripts\python -m src.evaluate --config configs\cnn_c5.json
.\venv\Scripts\python -m src.evaluate --config configs\transformer_t5.json
.\venv\Scripts\python -m src.evaluate --config configs\transformer_t5_scratch.json

# 场景分析与两种操作展示
.\venv\Scripts\python -m src.analyze_m5
.\venv\Scripts\python -m src.analyze_c5
.\venv\Scripts\python -m src.showcase_d1
.\venv\Scripts\python -m src.showcase_d3

# 汇总对照表、训练/验证曲线与混淆矩阵
.\venv\Scripts\python -m src.compare_results

# 生成报告
.\venv\Scripts\python -m src.make_report
```

训练入口会保存每个 epoch 的 train/val 曲线日志 `outputs/logs/<run>.csv`（train_loss、val_loss、train_acc、val_acc、val_macro_f1）、结果 `outputs/logs/<run>_result.json` 与验证集最佳权重 `checkpoints/<cfg.checkpoint>`；结果 JSON 记录配置、种子、git commit、设备、参数量与耗时。`compare_results` 生成完整曲线 `outputs/figures/training_curves_full.png`（含 T5 预训练 masked MSE）、单独预训练曲线 `ssl_pretrain_curve.png` 与报告用精简四面板 `training_curves_compact.png`。

## 6. 实验结果摘要

统一在官方测试集（n=7,180）上计算，完整表见 `outputs/tables/comparison.csv` 与报告表 2：

| 模型 / 场景 | 输入 | 训练数据 | 测试 Accuracy | 测试 macro-F1 | 测试 macro-AUC | 参数量 | 训练耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP / M5 | 28×28×3 | 89,996 | 0.6734 | 0.6150 | 0.9362 | 1,370,121 | 37.9 s |
| CNN / C5 | 28×28×3 | 89,996 | 0.8521 | 0.8259 | 0.9818 | 141,225 | 116.2 s |
| ViT / T5（MAE 预训练，10% 标签） | 28×28×3 | 9,000 | 0.7968 | 0.7542 | 0.9736 | 160,233 | 12.2 s + 预训练 112.9 s |
| ViT / T5 对照（从零，10% 标签） | 28×28×3 | 9,000 | 0.7936 | 0.7268 | 0.9698 | 160,233 | 12.1 s |

- M5 拒判：验证集固定阈值 0.7805（5% 目标）在测试集覆盖 44.50%、保留错误率 12.27%、拒判 55.50%；10% 目标阈值 0.6496 时覆盖 60.53%、保留错误率 17.95%。
- C5 遮挡：中心 8×8（8.2% 像素）翻转 1/30（3.33%），边缘 4 px 整圈（49.0% 像素）翻转 14/30（46.67%）；遮挡面积不等，不能直接比较。等面积对照中四角各 4×4（共 64 像素）翻转 0/30、四角各 8×8（共 256 像素）翻转 4/30；8×8 遮挡在 25 个位置滑动翻转 0–3/30。等面积下未显示边缘位置更敏感，不能据此认定模型依赖背景。
- 报告：`report/项目报告.pdf`（6 页，含附录 A 补充图表与逐类召回）与同名 DOCX。

## 7. AI 使用说明与引用

AI 主要用于：环境搭建命令排查、代码结构与接口建议、报告文字组织与排版辅助。所有代码均在本机实际运行，所有指标、图表与日志均由本仓库脚本生成，可复现；AI 生成内容未替代任何实验。

数据集与代码出处：
- MedMNIST v2：Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 2023。
- PathMNIST 原始数据：Kather et al., *Predicting survival from colorectal cancer histology slides using deep learning*, PLoS Medicine 2019（TCGA 结肠癌 H&E 组织病理 patch）。
- 框架：PyTorch、torchvision、scikit-learn、NumPy、Matplotlib。
