# 实验文档：用 AlphaGenome 特征替换 ctPred 的 Enformer 输入

- 负责人：Hairuo Wang
- 导师：Dajiang Liu
- 创建日期：2026-11-21
- 状态：阶段一（跨基因比较）已完成，包括 AlphaGenome 100KB 短序列对照

---

## 1. 背景

scPrediXcan（Zhou et al.）把深度学习和单细胞数据结合进 TWAS 框架。其中的 ctPred 模块以 Enformer 在基因 TSS 处预测出的表观组特征作为输入，预测细胞类型特异的基因表达。

AlphaGenome 是更新一代的序列到功能模型，序列窗口更长（最长 1 Mb），输出的模态和 track 更多。导师建议用 AlphaGenome 的注释替换 Enformer 特征，检验能否提高表达预测精度，并先在自身免疫疾病（血液）数据上验证。

## 2. 研究问题与假设

- **问题**：保持 ctPred 的模型结构、数据划分和超参数搜索都不变，只把输入特征从 Enformer 换成 AlphaGenome，表达预测精度会不会提高？
- **假设**：AlphaGenome 的上下文窗口更长、track 更丰富，ctPred 在留出基因上的预测相关性应该更高。

## 3. 实验设计

比较三组模型，除输入特征以外，其余条件完全相同。

| 组别 | 输入特征 | 输入序列长度 | 说明 |
| --- | --- | --- | --- |
| A | Enformer 的 TSS 特征（全部 track） | 196,608 bp（输出中央 114,688 bp） | baseline，复现原文设定 |
| B | AlphaGenome 的 TSS 特征（全部人类 track） | 1,048,576 bp（1 Mb） | 实验组 |
| C | AlphaGenome 的 TSS 特征（全部人类 track） | 131,072 bp（100KB 档） | 短序列对照，2026-11-23 加入 |

C 组用来把 A 到 B 的两种变化拆开：A 对 C 主要看换模型，C 对 B 只看加长序列。AlphaGenome 只支持 16,384、131,072、524,288、1,048,576 bp 四种长度（`dna_client.SUPPORTED_SEQUENCE_LENGTHS`；“100KB”只是名称，实际是 2^17 bp）。Enformer 的 TF Hub 版本接收 393,216 bp，模型内部裁成中央 196,608 bp 再计算，只对中央 114,688 bp 输出预测。所以 C 组的 131,072 bp 比 Enformer 实际读入的序列短约 66 kb。

各组必须保持一致的条件：

- 基因集合：取两种特征都成功提取的基因的交集。
- 训练、验证、测试集按染色体划分，两组用同一种划分。
- 超参数搜索空间和搜索方法相同。
- 训练目标（每个细胞类型的个体平均 log 表达）相同。

## 4. 数据

### 4.1 表达数据（SLE pseudobulk）

- 路径：`/storage/group/dxl46/default/private/datasets_refs/sle_eqtls/tpm_processed/`
- 来源：Perez et al., *Science* 2022（GSE174188），由组里另一位同学处理。
- 共 11 个细胞类型：B、NK、PB、Progen、Prolif、T4、T8、cDC、cM、ncM、pDC，每个细胞类型一个文件 `<celltype>_tpm.txt`。
- 格式：逗号分隔；前 7 列是基因注释（`gene_name, seqnames, start, end, gene_length, gene_id_full, gene_type`），后面每列是一个个体；每个细胞类型约 1.3 万到 1.7 万个基因。
- 同一目录下还有：`eQTLs_all/`、`eQTLs_dis_cov/`（已回归掉疾病状态、性别、年龄）、`raw_readcount_processed/`、`expression/`。

### 4.2 基因型（阶段二才用到）

- 路径：`/storage/group/dxl46/default/private/datasets_refs/GSE174188_scRNASeq_SLE/plink/filtered_dbgap_merged.{bed,bim,fam}`
- 258 人，1,536,673 个位点。

### 4.3 已知的数据问题

- [ ] 基因型坐标看起来是 hg19（`rs3131972` 位于 752721），AlphaGenome 用的是 hg38，需要 liftover。
- [ ] TPM 文件里的基因坐标也像是 hg19（A1BG 位于 chr19:58856544），需要确认版本，并统一换成 hg38 的 TSS 坐标。
- [ ] 基因型的总分型率只有 0.53（多个芯片合并后缺失较多），可能需要插补，或者问做 eQTL 的同学要插补后的版本。
- [ ] 个体 ID 格式不统一：表达矩阵里有 `HC-546` 和 `1479_1479` 两种，`.fam` 里是 `1004_1004`，需要建立对应关系。

## 5. 计算资源与环境

- 集群：ROAR Collab
  - Slurm 账户 `dxl46_cr_default`，分区 `standard`，GPU 用 `--gres=gpu:a100:1`。
  - 1 Mb 的序列长度建议用 A100，不要用 p100、v100、t4。
- AlphaGenome 有两种调用方式：
  - **API**（`dna_client.create(api_key)`）：有调用配额，适合熟悉接口和小规模测试。
  - **本地 GPU**（`dna_model.create_from_kaggle("all_folds")`）：用于全基因组规模的计算。
- 凭证管理：API key 和 Kaggle token 只放在环境变量里，不写进代码或 notebook。
  - `KAGGLE_API_TOKEN`：已写入 `~/.bashrc`
  - `KAGGLEHUB_CACHE=/storage/work/hvw5476/kagglehub`
- conda 环境：`AlphaGenome`，需要 `alphagenome`、`alphagenome_research`、GPU 版 JAX（cuda12）、`kagglehub`、PyTorch。可以请师兄（Fine）导出他的环境文件来复制。
- 参考代码（只作参考，不直接用）：
  - `02_run_alphagenome.py`：用 `score_variant` 给变异打分，计算 ALT 相对 REF 的 delta；包含按 ontology 筛选 track、按 batch 拆分和 Slurm 任务数组的写法。
  - `Check_Oncology.ipynb`：演示 API 调用和 kagglehub 下载权重。
  - 师兄的项目目录：`/storage/group/dxl46/default/private/fanzhang/Projects/AlphaGenome/`

## 6. 实验步骤

```mermaid
flowchart LR
    TPM[SLE_pseudobulk_TPM] --> Target[每个细胞类型的基因平均表达]
    Ref[hg38参考基因组和TSS] --> Enf[Enformer特征]
    Ref --> AG[AlphaGenome特征_1Mb]
    Ref --> AG100[AlphaGenome特征_100KB]
    Enf --> M1[ctPred_A_Enformer]
    AG --> M2[ctPred_B_AlphaGenome_1Mb]
    AG100 --> M3[ctPred_C_AlphaGenome_100KB]
    Target --> M1
    Target --> M2
    Target --> M3
    M1 --> Cmp[留出染色体上的跨基因相关性]
    M2 --> Cmp
    M3 --> Cmp
```

### 第 0 步：准备环境和账号

- [x] 把 PSU ID 发给老师，开通 ROAR Collab 账号，在组目录下建自己的项目目录。
- [x] 申请 AlphaGenome API key
- [x] 生成 Kaggle API token，存成环境变量
- [x] 在 Kaggle 上同意 AlphaGenome 模型的使用条款
- [x] 建好 conda 环境：`/storage/work/hvw5476/envs/alphagenome`（Python 3.11、JAX 0.10.2 GPU 版、PyTorch 2.6 cu124、`alphagenome` 0.11、`alphagenome_research` 0.1.0）
  - 注意 1：`alphagenome` 2.0 改了包结构，和 `alphagenome_research` 0.1.0 不兼容，必须装 `alphagenome<2`。
  - 注意 2：安装 PyTorch 会把 cuDNN 降到 9.1，JAX 需要 9.8 以上，所以装完要手动升级 `nvidia-cudnn-cu12`。
- [x] 下载权重：`kagglehub.model_download("google/alphagenome/jax/all_folds")`，存在 `/storage/work/hvw5476/kagglehub`（700 MB）
- [x] 在 GPU 节点上测试：A100 40GB 上 JAX 和 PyTorch 都能用
- [x] 下载 hg38 参考序列到本地并建索引：`data/ref/GRCh38.p13.genome.fa`（和 AlphaGenome 默认用的是同一个文件）
- [x] 克隆 scPrediXcan（`rotation/scPrediXcan`），读懂 ctPred：
  - 输入：Enformer 以 TSS 为中心读入 196,608 bp（TF Hub 版本传入 393,216 bp，内部裁到中央 196,608 bp），对中央 114,688 bp 输出 896 个 bin × 5313 条 track，取中央 4 个 bin（512 bp）的均值，得到 5313 维向量。scPrediXcan 教程里写的“128 × 896 bp 作为输入”指的是输出窗口。
  - 训练目标：每个基因在个体间的平均表达，再转成秩百分位（0 到 1）；单细胞数据里没检测到的参考基因填 0。
  - 数据划分：按染色体划分。验证集 chr7、11、14；测试集 chr5、12、20；其余为训练集。
  - 模型：4 层 MLP，隐藏层 64，dropout 0.05，学习率 9e-5，weight decay 5e-4，训练 100 个 epoch，保存验证集损失最低时的权重。原代码的隐藏层共享同一组权重（复用了同一个 `nn.Linear` 对象），复现时保留了这一点。

### 第 1 步：整理数据

- [x] TSS 坐标：直接用原作者的 `coding_gene_biomart_TSS_dictionary.csv`（hg38，已按正负链取 TSS，19,304 个蛋白编码基因），保证 A、B 两组用同一套 TSS。
- [x] 训练目标：脚本 `ctpred_ag/scripts/01_prepare_targets.py`，按原版 `data_prep.py` 的做法（TPM 在个体间取平均，再转成秩百分位；秩变换不受 log 影响，所以不需要先取 log）。
- [x] 输出：`ctpred_ag/targets/<celltype>.csv`。每个细胞类型 217 到 261 人；19,304 个参考基因中有 1.2 万到 1.6 万个在 TPM 中出现，其余按原版填 0。

### 第 2 步：复现 baseline（A 组：Enformer 加 ctPred）

- [x] Enformer 参考特征：原作者 Zenodo 上的 `Gene_epigenomics_v0.csv`（19,304 个基因 × 5313 条 track），存在 `data/scprediXcan_ref/`。
- [x] 训练脚本：`ctpred_ag/scripts/04_train_ctpred.py`（A、B 两组共用）
  - 超参数网格（两组完全相同，共 24 种组合）：预处理 {原始值, log1p 加标准化} × 学习率 {9e-5, 3e-4, 1e-3} × 隐藏层 {64, 256} × dropout {0.05, 0.2}；其余固定为原版设置。原版配置包含在网格里。
  - 按验证集 Pearson 选最优配置，再用 5 个随机种子重训，报告测试集指标的均值和标准差，以及 5 个种子集成预测的结果；同时单独报告原版配置的测试结果。
  - 结果：`ctpred_ag/results/enformer/`（`summary.tsv`、`grid_<celltype>.tsv`、`test_pred_<celltype>.tsv`）
- [x] 初步结果：测试集 Pearson 在 0.75 到 0.79 之间，和原文一致（见第 8 节）。

### 第 3 步：提取 AlphaGenome 的 TSS 特征（B 组）

- [x] 脚本：`ctpred_ag/scripts/02_ag_tss_features.py`
  - 以 TSS 为中心取 1 Mb 参考序列（正链，和 Enformer 流程一致），在 GPU 上直接截取 TSS 中央 512 bp 求均值后再传回内存：1 bp 分辨率的 track 取中央 512 个位置，128 bp 分辨率的 ChIP track 取中央 4 个 bin。这和 Enformer 取中央 4 个 128 bp bin 的窗口完全对应。
  - track 范围：AlphaGenome 全部人类 1D track，共 4,430 条：CHIP_TF 1617、CHIP_HISTONE 1116、RNA_SEQ 667、CAGE 546、DNASE 305、ATAC 167、PROCAP 12。不包括剪接相关输出和接触图（contact map），因为它们不是 TSS 层面的信号。
  - track 信息：`ctpred_ag/features/alphagenome/ag_tracks.tsv`
- [x] 测试：30 个基因全部成功，数值正常。各类 track 量纲差别很大（ChIP 最大约 1.5 万，RNA_SEQ 中位数约 0.007），所以网格里的 log1p 加标准化选项对 B 组比较重要。
- [x] 已提交 Slurm 任务数组（10 个分块，每块约 1,930 个基因，A100 上约 0.8 秒一个基因），每 200 个基因保存一次 checkpoint，失败的基因单独记录。
- [x] 已提交依赖任务（`slurm/submit_merge_and_train_ag.sh`）：数组任务全部成功后，自动合并特征（`03_merge_features_and_gene_list.py`），生成最终共同基因列表，然后训练 B 组；如果基因列表比 baseline 用的少，就在同一份列表上重跑 A 组（结果在 `results/enformer_shared/`）。

### 第 4 步：训练 B 组并和 A 组比较

- [x] 基因集合取 A、B 两种特征都成功提取的基因的交集：19,304 个基因全部成功，和 baseline 用的列表完全一致（`gene_lists/genes_shared_final.txt`）。
- [x] 用同样的染色体划分和超参数搜索训练 B 组，结果在 `results/alphagenome/`。
- [x] 全部 11 个细胞类型都已完成，结果见第 8 节。
- [x] 配对 bootstrap 比较脚本：`scripts/05_compare.py`，结果表保存在 `results/comparison_A_vs_B.tsv`。

### 第 4b 步：C 组（AlphaGenome 100KB 短序列对照）

- [x] `02_ag_tss_features.py` 的 `--sequence_length` 增加 `100KB` 选项（131,072 bp），其余提取方式和 B 组完全相同：同样的 4,430 条 track，同样取 TSS 中央 512 bp。
- [x] Slurm 脚本改为可以传参，默认值仍是 B 组的设置：
  - `submit_ag_features.sh` 读取环境变量 `SEQ_LEN`（默认 `1MB`）和 `OUTDIR`；
  - `submit_merge_and_train_ag.sh` 读取 `AG_DIR`、`RUN_NAME`、`GENE_LIST_NAME`。
- [x] 提交命令：
  ```bash
  OUT=/storage/work/hvw5476/rotation/ctpred_ag/features/alphagenome_100kb
  A=$(sbatch --parsable --job-name=ag_tss_100kb --export=ALL,SEQ_LEN=100KB,OUTDIR=$OUT slurm/submit_ag_features.sh)
  sbatch --dependency=afterok:$A --job-name=alphagenome_100kb \
    --export=ALL,AG_DIR=$OUT,RUN_NAME=alphagenome_100kb,GENE_LIST_NAME=genes_shared_ag100kb.txt \
    slurm/submit_merge_and_train_ag.sh
  ```
- [x] 特征：`features/alphagenome_100kb/ag_tss_features.npz`，19,304 个基因全部成功；基因列表 `gene_lists/genes_shared_ag100kb.txt` 和 `genes_shared_final.txt` 完全一致，所以不需要在新列表上重跑 A 组。
- [x] 训练结果：`results/alphagenome_100kb/`。
- [x] 比较：`05_compare.py --run_a enformer --run_b alphagenome_100kb` 得到 `results/comparison_enformer_vs_ag100kb.tsv`；`--run_a alphagenome_100kb --run_b alphagenome` 得到 `results/comparison_ag100kb_vs_ag1mb.tsv`。
- [x] 作图：`scripts/06_plot_comparison.py` 生成 `figures/three_groups_spearman.png`。

### 第 5 步（阶段二，可选）：跨个体的预测精度

跨个体的预测更接近 TWAS 真正关心的东西，但计算量大。到这一步再和老师讨论选哪条路线：

- **个体化序列路线**：用每个人的单倍型构建个体化序列，跑 AlphaGenome，再输入 ctPred。这是原文做法，成本约为基因数 × 258 人 × 2 条单倍型。
- **变异 delta 线性近似路线**：用 `score_variant` 算出顺式 SNP 的 delta，再用“参考特征 + 剂量 × delta”近似每个人的特征，可以借鉴师兄的脚本。
- 前置工作：基因型 liftover 到 hg38、插补或质控、个体 ID 匹配。

## 7. 评价指标

- 主要指标：每个细胞类型在测试染色体上，预测表达和观测表达的跨基因 Spearman 相关性。
- 次要指标：Pearson 相关性、R²。
- 显著性：在同一批测试基因上做配对比较，或者用 bootstrap 估计 B 减 A 的差值的 95% 置信区间。
- 同时记录计算成本：特征提取用的 GPU 小时数、存储空间。

## 8. 结果记录

共同基因 19,304 个，测试集（chr5、12、20）2,385 个基因，A、B 两组完全相同。表中数值是 5 个种子集成预测的跨基因 Spearman 相关；置信区间来自对测试基因做 1,000 次配对 bootstrap。

| 细胞类型 | 测试基因数 | A：Enformer Spearman | B：AlphaGenome Spearman | B − A（95% CI） |
| --- | --- | --- | --- | --- |
| B | 2385 | 0.759 | 0.791 | 0.032（0.021 到 0.042） |
| NK | 2385 | 0.759 | 0.800 | 0.041（0.029 到 0.053） |
| PB | 2385 | 0.784 | 0.812 | 0.028（0.019 到 0.039） |
| Progen | 2385 | 0.774 | 0.801 | 0.027（0.017 到 0.037） |
| Prolif | 2385 | 0.782 | 0.815 | 0.034（0.023 到 0.045） |
| T4 | 2385 | 0.756 | 0.794 | 0.038（0.027 到 0.050） |
| T8 | 2385 | 0.755 | 0.796 | 0.041（0.028 到 0.055） |
| cDC | 2385 | 0.775 | 0.805 | 0.031（0.021 到 0.041） |
| cM | 2385 | 0.776 | 0.804 | 0.028（0.019 到 0.038） |
| ncM | 2385 | 0.777 | 0.802 | 0.025（0.016 到 0.035） |
| pDC | 2385 | 0.760 | 0.786 | 0.026（0.015 到 0.036） |

主要发现：
- B 组在全部 11 个细胞类型上都高于 A 组，Spearman 平均提高 0.032，所有置信区间都不包含 0。
- 只用原版超参数配置（不做网格搜索）时，A 组测试 Pearson 为 0.751 到 0.782，B 组为 0.767 到 0.794；B 组在 10 个细胞类型上更高，Progen 两组基本持平（0.778 对 0.779）。原版配置不做标准化，而 AlphaGenome 的 track 量纲差别大，所以 B 组在原版配置下吃亏更多。
- 两组选出的最优预处理都是 log1p 加标准化（原版不做标准化）。
- A 组在 cDC 和 cM 上各有 1 个种子训练塌缩（输出常数），已排除；B 组 5 个种子全部正常。
- 计算成本：AlphaGenome 特征提取在 A100 上约 0.7 秒一个基因，10 个分块各约 21 分钟，合计约 3.6 GPU 小时。每组 ctPred 训练（11 个细胞类型 × 24 种配置 + 5 个种子）约 15 分钟。

### 8.1 C 组：AlphaGenome 100KB 短序列对照（2026-11-23）

同样的 19,304 个基因和 2,385 个测试基因，同样是 5 个种子集成预测的 Spearman 和 1,000 次配对 bootstrap。

| 细胞类型 | A：Enformer | C：AG 100KB | B：AG 1 Mb | C − A（95% CI） | B − C（95% CI） |
| --- | --- | --- | --- | --- | --- |
| B | 0.759 | 0.788 | 0.791 | 0.029（0.018 到 0.039） | 0.003（−0.001 到 0.007） |
| NK | 0.759 | 0.794 | 0.800 | 0.035（0.024 到 0.047） | 0.006（0.002 到 0.011） |
| PB | 0.784 | 0.810 | 0.812 | 0.026（0.017 到 0.036） | 0.002（−0.001 到 0.005） |
| Progen | 0.774 | 0.799 | 0.801 | 0.026（0.015 到 0.036） | 0.001（−0.003 到 0.005） |
| Prolif | 0.782 | 0.811 | 0.815 | 0.029（0.019 到 0.041） | 0.004（0.001 到 0.008） |
| T4 | 0.756 | 0.791 | 0.794 | 0.035（0.023 到 0.046） | 0.004（−0.000 到 0.007） |
| T8 | 0.755 | 0.790 | 0.796 | 0.035（0.023 到 0.047） | 0.006（0.002 到 0.011） |
| cDC | 0.775 | 0.800 | 0.805 | 0.025（0.016 到 0.035） | 0.005（0.002 到 0.009） |
| cM | 0.776 | 0.794 | 0.804 | 0.018（0.008 到 0.028） | 0.010（0.006 到 0.014） |
| ncM | 0.777 | 0.800 | 0.802 | 0.022（0.013 到 0.032） | 0.003（−0.001 到 0.006） |
| pDC | 0.760 | 0.782 | 0.786 | 0.021（0.011 到 0.032） | 0.004（0.001 到 0.008） |
| **平均** | **0.769** | **0.796** | **0.801** | **0.027** | **0.004** |

主要发现：
- 换模型（C − A）是提升的主要来源：11 个细胞类型全部显著，平均 +0.027，约占 B − A 总提升（+0.032）的 85%。
- 加长序列（B − C）平均 +0.004，在 NK、Prolif、T8、cDC、cM、pDC 上显著，B、PB、Progen、T4、ncM 上置信区间跨过 0。cM 受益最大（+0.010）。
- C 组最优预处理全部是 log1p 加标准化；5 个种子全部正常。只用原版超参数配置时，C 组测试 Pearson 为 0.765 到 0.786。
- 计算成本：特征提取约 0.11 秒一个基因，10 个分块各约 4 到 5 分钟（含加载模型），合计约 0.7 GPU 小时，约为 B 组的五分之一。ctPred 训练约 16 分钟。

## 9. 实验日志

| 日期 | 内容 | 备注 |
| --- | --- | --- |
| 2026-11-21 | 和导师讨论确定方向；整理数据路径；配置 Kaggle token | |
| 2026-11-21 | 完成第 0 到 3 步：配好环境，整理训练目标，提交 A 组 baseline 训练，提交 AlphaGenome 特征提取（10 个分块）和 B 组训练的依赖任务 | 代码在 `rotation/ctpred_ag/` |
| 2026-11-22 | 全部任务完成。B 组在 11 个细胞类型上都优于 A 组，Spearman 平均高 0.032，所有 95% 置信区间都不包含 0 | Slurm 任务 57579987（A 组）、57579896（特征提取）、57579959（B 组） |
| 2026-11-23 | 加入 C 组（AlphaGenome 100KB）。C 组比 A 组平均高 0.027（11 个细胞类型全部显著），B 组比 C 组平均高 0.004；提升主要来自换模型 | Slurm 任务 57614814（特征提取）、57614815（C 组训练） |

## 10. 待讨论问题

- ~~窗口长度也算比较的一部分~~：已用 C 组（AlphaGenome 100KB）拆开，提升主要来自模型本身，加长到 1 Mb 只多 0.004。
- 阶段二用 100KB 还是 1 Mb？100KB 的特征提取成本约为 1 Mb 的五分之一，跨基因精度平均只低 0.004；但个体间差异可能更依赖远端调控元件，可以先在少量基因上对比两种长度。
- 训练目标里没检测到的基因填 0（原版做法），会在最低百分位产生大量并列值。可以考虑只用检测到的基因做敏感性分析。
- 阶段二走哪条路线？
- 阶段一结果出来后，要不要推进到 l-ctPred 和 SLE 的 TWAS 关联分析？
