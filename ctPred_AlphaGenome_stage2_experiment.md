# 实验文档（阶段二）：SLE 队列跨个体表达预测验证——Enformer-ctPred 对 AlphaGenome 100KB-ctPred

- 负责人：Hairuo Wang
- 导师：Dajiang Liu
- 创建日期：2026-11-23
- 状态：104 个 eGene 子集已完成（2026-11-24），结果见第 9 节；完整 2,385 个基因待做
- 前置：阶段一（跨基因比较）已完成，见 `ctPred_AlphaGenome_experiment.md` 和 `ctPred_AlphaGenome_report.md`

---

## 1. 背景

阶段一比较的是基因之间的差异：在参考基因组上，AlphaGenome 特征训练出的 ctPred 在留出染色体上的跨基因 Spearman 比 Enformer 高约 0.03，其中 100KB 档就能拿到大部分提升（C 组对 A 组 +0.027）。

TWAS 真正需要的是同一个基因在不同个体之间的差异，也就是遗传调控的表达（GReX）。阶段二按 scPrediXcan 原文（Zhou et al., *Cell Genomics* 2025）的个体化预测做法，在 SLE 队列中检验：换成 AlphaGenome 以后，跨个体的预测能力是否也会提高。

### 1.1 原文做法

- **个体化预测**分两步：先以 TSS 为中心构建个人基因组序列，输入 Enformer 得到个体化表观特征；再输入在参考基因组上训练好的 ctPred，得到每个人的表达预测。
- **跨个体评价**：对每个基因，计算预测表达和观测 pseudobulk 表达在个体间的 Pearson 相关。Enformer 一类模型在个体间预测时存在已知的符号不一致问题，所以原文的主要指标是相关性的 p 值，而不是 r。汇总时用 q-value 框架估计 π1，并报告 m1 = π1 × 基因数（原文称为“真阳性基因数”）。
- 原文用 PEN（pseudobulk elastic net，用观测表达和 cis SNP 训练的弹性网络）做对照。本阶段只比较 Enformer 和 AlphaGenome 两种特征，PEN 放在可选扩展里。
- 原文后续还有 l-ctPred 线性化和 S-PrediXcan TWAS，不在本阶段范围内。

## 2. 研究问题与假设

- **问题**：同一套个体化单倍型分别输入 Enformer 和 AlphaGenome 100KB，各自经过对应的 ctPred 后，哪一组和观测表达的跨个体相关性更强？
- **假设**：AlphaGenome 对变异效应的预测更准，因此 C_ind 组的 π1 和 m1 高于 A_ind 组。

## 3. 实验设计

两组只换序列模型和对应的 ctPred，其余条件完全相同。

| 组别 | 序列模型 | 输入序列长度 | 特征 | ctPred |
| --- | --- | --- | --- | --- |
| A_ind | Enformer（TF Hub 版） | 393,216 bp | 中央 4 个 bin（第 447-450 个）均值，5,313 维 | 阶段一 A 组最优配置 |
| C_ind | AlphaGenome 100KB | 131,072 bp | TSS 中央 512 bp 均值，4,430 维 | 阶段一 C 组最优配置 |

两组必须保持一致的条件：

- 基因、个体、单倍型完全相同。
- 观测表达的处理方式相同。
- 评价指标和统计检验相同。
- ctPred 的预处理（log1p 加标准化）一律使用参考基因组训练集上的均值和标准差，不在个体化特征上重新估计。

```mermaid
flowchart LR
    Geno["SLE基因型 hg19 双芯片"] --> Imp["QC + liftover + Beagle定相插补 hg38"]
    Imp --> Hap["每基因每人两条单倍型序列"]
    Ref[hg38_fasta_TSS] --> Hap
    Hap --> EnfF[Enformer个体化特征]
    Hap --> AGF[AG100KB个体化特征]
    EnfF --> PredA["ctPred_A 5种子集成"]
    AGF --> PredC["ctPred_C 5种子集成"]
    TPM["TPM 11细胞类型"] --> Obs["log1p + INT + 回归协变量"]
    PredA --> Eval["逐基因跨个体相关 p值 pi1 m1"]
    PredC --> Eval
    Obs --> Eval
```

## 4. 数据

以下路径的前缀都是 `/storage/group/dxl46/default/private/datasets_refs/`。

### 4.1 观测表达

- 路径：`sle_eqtls/tpm_processed/<celltype>_tpm.txt`，共 11 个细胞类型（B、NK、PB、Progen、Prolif、T4、T8、cDC、cM、ncM、pDC）。
- 表达矩阵的 259 个列名里有 256 个和基因型 `.fam` 中的 IID 直接对上（`HC-xxx`、`FLARExxx`、`IGTBxxx_IGTBxxx` 等都在 `.fam` 里），不需要额外建立 ID 对应表。

### 4.2 基因型

- 路径：`GSE174188_scRNASeq_SLE/plink/filtered_dbgap_merged.{bed,bim,fam}`，hg19，1,536,673 个位点。
- 这份数据由两种芯片（Axiom 和 OmniExpress）合并而成：约 70.8 万个位点缺失约 10%，约 78.8 万个位点缺失约 80%。样本缺失率大多在 0.4 到 0.5 之间，原因是每个人只用其中一种芯片分型。因此要按芯片批次分开插补，再合并。
- 1000G 参考面板（用于定相和插补）：`1000G/hg38/ALL.chr*_GRCh38.genotypes.20170504.vcf.gz`，已定相，2,504 人。队列是混合祖先，所以使用全部人群。

### 4.3 协变量

- `GSE174188_scRNASeq_SLE/phs002812.v1.pht011925.v1.p1.c1.SLE_MuxSeq_Subject_Phenotypes.GRU.txt.gz`：AFFECTION_STATUS、RACE、AGE。
- `.fam` 文件中的性别。
- `GSE174188_scRNASeq_SLE/plink/pca/filtered_dbgap_merged_PCA.eigenvec`：基因型 PC。
- 种族构成：148 名欧洲裔、105 名亚裔、3 名非洲裔美国人、2 名西班牙裔。

### 4.4 参考序列、TSS 和 ctPred 训练数据

- 沿用阶段一：`rotation/data/ref/GRCh38.p13.genome.fa`、`rotation/data/scprediXcan_ref/coding_gene_biomart_TSS_dictionary.csv`、`rotation/data/scprediXcan_ref/Gene_epigenomics_v0.csv`、`rotation/ctpred_ag/targets/`、`rotation/ctpred_ag/features/alphagenome_100kb/`。

### 4.5 可选注释

- `sle_eqtls/eQTLs/<celltype>_ALL_cis_eQTLs.txt`：Perez 的 cis-eQTL 全部检验结果（hg19，含 beta 和 se）。用每个基因最强 SNP 的 p 值定义 eGene，做分层分析。

## 5. 基因子集与计算量

### 5.1 本次（2026-11-23，会前）：104 个已知 eGene

时间预算约 8 小时，所以先只跑一个正对照子集。

- **范围**：测试染色体（chr5、12、20）。ctPred 在训练时没见过这些基因，和阶段一一致。
- **筛选**：Perez 在测试染色体上检验了 177 个基因的 cis-eQTL，其中 164 个在 ctPred 的 19,304 个蛋白编码基因里。从中选出任一细胞类型最强 SNP 达到 p < 1e-5（|z| > 4.42，z = beta / se）的 **104 个基因**。
- **优先级**：按信号强度排队计算，中途没跑完也能用已完成的部分分析。
  - 第一批：66 个 p < 5e-8（|z| > 5.45）的基因。
  - 第二批：其余 38 个基因（5e-8 ≤ p < 1e-5）。
  - 每批内按信号从强到弱排列。
- **测速**：先用 5 个基因实测速度和去重率。如果 Enformer 明显慢于 0.3 秒一条，就只跑第一批。
- **计算量**：104 个基因 × 256 人 × 2 条单倍型，约 5.3 万条序列，这是去重前的上限。
  - AlphaGenome 100KB 按 0.11 秒一条，约 1.6 GPU 小时。
  - Enformer 暂按 0.3 秒一条估计，约 4.4 GPU 小时。
  - 用 4 到 5 张 A100 并行，GPU 部分约 1 到 1.5 小时；去重后还会更少。
- **插补范围**：只插补所选基因 TSS 两侧 ±250 kb 的区间，以缩短时间。
- **时间安排**：基因型处理、Enformer 环境搭建和 ctPred 重训三件事并行进行，各约 0.5 到 1 小时；然后提取特征，最后评估和作图。
- **局限**：这个子集偏向已知 eGene，π1 会高于全基因组水平，不能外推。结论表述为“在已知 eGene 上，两组的检出能力对比”。

### 5.2 会后：完整子集

- 测试染色体上的全部 2,385 个基因，再和各细胞类型中表达的基因取交集。
- 2,385 个基因 × 256 人 × 2 条单倍型，约 122 万条序列。AlphaGenome 100KB 最多约 37 GPU 小时，Enformer 的用时按本次实测速度推算。

## 6. 计算资源与环境

- 集群、Slurm 账户和 AlphaGenome 环境沿用阶段一（`/storage/work/hvw5476/envs/alphagenome`）。
- 需要新建一个 Enformer 环境：TensorFlow 2 加 `tensorflow_hub`，模型用 `deepmind/enformer/1`，和原作者生成 `Gene_epigenomics_v0.csv` 时用的版本一致。
- 基因型处理工具：plink 1.9/2.0、bcftools（含 `+liftover`、`+fixref` 插件）或 CrossMap、Beagle 5.4、hg19 到 hg38 的 chain 文件、Beagle 用的 hg38 遗传图谱。
- π1 的估计用 R 的 `qvalue` 包，或者在 Python 中按 Storey 方法实现。

## 7. 实验步骤

代码统一放在 `rotation/ctpred_ag/`，脚本编号接着阶段一往下排。

### 第 1 步：保存 ctPred 模型

- [x] `04_train_ctpred.py` 加了 `--reuse_grid`（直接用已有 `grid_<ct>.tsv` 的最优配置，不重跑网格）和 `--save_models`。重训 A 组和 C 组的 5 个种子，结果在 `results/enformer_saved/`、`results/alphagenome_100kb_saved/`，模型在其下的 `models/<ct>.pt`（含 state_dict、配置和 log1p_z 的训练集均值、标准差）。
- [x] 核对：11 个细胞类型的测试集 Spearman 和阶段一完全一致（小数点后 4 位），A 组 cDC、cM 同样各有 1 个种子塌缩。

### 第 2 步：处理基因型（`07_genotype_prep.py`）

- [ ] 问做 eQTL 的同学有没有现成的插补版本（本次没等，自己插补）。
- [x] 工具环境：`/storage/work/hvw5476/envs/genotools`（bcftools、plink 1.9/2、Beagle 5.5、pyliftover）。liftover 用 pyliftover 加 UCSC `hg19ToHg38.over.chain.gz`；遗传图谱用 Beagle 的 `plink.GRCh38.map`（`data/ref/maps/no_chr_in_chrom_field/`）。
- [x] 区域：104 个基因 TSS ±250 kb，合并成 77 个区间，共 45 Mb。
- [x] 参考面板：1000G hg38（20170504）中区域内的双等位 SNV，且只保留全部样本已定相、无缺失的位点（`bcftools view -p -g ^miss`；否则 Beagle 报错）。
- [x] 阵列 SNP：liftover 并和面板比对等位基因后保留 26,221 个（去掉回文 SNP 和面板中没有的位点；没有需要翻转链方向的位点）。
- [x] 芯片批次：按“第二种芯片 SNP 上的样本缺失率”分成 207 人和 51 人两批，分布完全二分。两批 QC 后分别剩 9,158 和 9,666 个 SNP。
- [x] Beagle 定相加插补后，两批都保留 DR2 ≥ 0.8 的 SNV，取交集再合并，MAF ≥ 0.01：chr5 35,865 个、chr12 44,144 个、chr20 22,006 个。输出 `genotype/phased_chr{5,12,20}.vcf.gz`，258 人。

### 第 2b 步：生成基因列表（`07b_select_genes.py`）

- [x] 输出 `gene_lists/stage2_egenes104.tsv`：104 个基因（第一批 66 个，第二批 38 个；chr12 49 个、chr5 36 个、chr20 19 个）。

### 第 3 步：构建个体化单倍型（`08_personal_haplotypes.py`）

- [x] 每个基因取 Enformer 窗口（393,216 bp）内的全部定相 SNV，存成单倍型矩阵 `genotype/haplotypes/<gene>.npz`（516 条单倍型）。两个特征脚本各自截取窗口、核对 REF、去重。
- [x] 6 个基因窗口内没有任何 SNV（SLC2A14、CD163、CLEC4D、CLEC4A、SERF1A、PZP），预测在个体间为常数，评价时自动排除。原因待查（可能是这些区域没有阵列 SNP 通过 QC）。

### 第 4 步：提取 AlphaGenome 个体化特征（`09_ag_personal_features.py`）

- [x] 提取方式和阶段一 C 组相同；按优先级轮流分配基因到各任务，批大小 4。
- [x] 104 个基因全部完成，REF 不一致的变异数为 0。窗口内不同的单倍型共 20,877 条（516 条中平均约 200 条）。A100 上约 0.065 秒一条，合计 0.48 GPU 小时（含模型加载）。

### 第 5 步：提取 Enformer 个体化特征（`10_enformer_personal_features.py`）

- [x] 环境：`/storage/work/hvw5476/envs/enformer`（TensorFlow 2.15.1、tensorflow-hub 0.16.1、setuptools < 70）。
- [x] 参考特征核对（`10b_enformer_offset_check.py`）：窗口 0-based 起点取 `tss − 196,608`、取 0-based 第 447-450 个 bin 时，10 个基因和 `Gene_epigenomics_v0.csv` 的相关全部为 1.000000。最初的写法（起点左移 1 bp、bin 446-449）只有 0.956-0.998，已改正后才跑个体化序列。
- [x] 104 个基因全部完成，不同的单倍型共 37,801 条。速度：A100 约 0.33 秒一条，A40 约 0.53 秒一条，合计 3.87 GPU 小时。
- [x] GPU 排队：standard 分区 A100 长时间显示 `Reservation`，组里 A100 专用账户（上限 2 张卡）被占满。最后用 `slurm/submit_personal_worker.sh` 的共享队列 worker（任意 GPU 类型，自动认领没算完的基因）在 A100 和 A40 上一起跑完。

### 第 6 步：预测个体表达（`11_predict_personal.py`）

- [x] 两条单倍型的特征取平均后预测，5 个种子取平均：`results/personal/{enformer,ag100kb}/pred_<ct>.tsv`。
- [ ] 核对原作者 Geuvadis 数据的单倍型汇总方式。
- [x] 敏感性分析的预测已生成（先分别预测两条单倍型再平均，`pred_<ct>_hapavg.tsv`），还没有做评价。

### 第 7 步：处理观测表达（`12_prepare_observed.py`）

- [x] 258 名有基因型的个体都有协变量（性别取自 dbGaP Subject 表，因为 `.fam` 中有 59 人缺性别）。各细胞类型 214-258 人，104 个基因中有 36-103 个表达（PB、Progen、pDC 较少）。
- [x] log1p(TPM)、秩逆正态变换，回归疾病状态、性别、年龄和前 5 个基因型 PC：`results/personal/observed/`。

### 第 8 步：评价和比较（`13_eval_cross_individual.py`）

- [x] π1 用 Storey 方法、λ = 0.5（基因数太少，不做 λ 平滑）。
- [x] 结果：`results/personal/eval/{per_gene,summary,paired}.tsv`。

### 第 9 步：整理结果

- [x] 结果写入第 9 节；图 `ctpred_ag/figures/stage2_cross_individual.png`。
- [ ] 在 `ctPred_AlphaGenome_report.md` 中加入阶段二部分。

## 8. 评价指标

- 主要指标：每个细胞类型的 π1 和 m1，基于每个基因预测和观测在个体间 Pearson 相关的 p 值，不考虑相关方向。
- 次要指标：q 小于 0.05 的基因数、Spearman 相关、|r| 的分布、两组预测方向的一致率。
- 显著性：在同一批基因上做配对比较（Wilcoxon），用 bootstrap 估计 m1 差值（C_ind 减 A_ind）的 95% 置信区间。
- 同时记录计算成本：两组特征提取各用多少 GPU 小时、单倍型去重率、存储空间。

## 9. 结果记录

### 9.1 主结果（104 个 eGene，全部个体，2026-11-24）

评价单位是“基因 × 细胞类型”：只统计在该细胞类型中表达、两组预测都不是常数的基因。π1 和 m1 基于预测和观测在个体间 Pearson 相关的 p 值，不考虑方向。m1 差值是 C_ind 减 A_ind，括号里是对基因做 1,000 次 bootstrap 的 95% 置信区间；Wilcoxon 检验比较两组每个基因的 −log10 p。

| 细胞类型 | 基因数 | A_ind π1 | C_ind π1 | A_ind m1 | C_ind m1 | m1 差值（95% CI） | p < 0.05 的基因数（A / C） | Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 93 | 0.12 | 0.18 | 11 | 17 | +6（−20 到 27） | 7 / 8 | 0.94 |
| NK | 90 | 0.18 | 0.04 | 16 | 4 | −12（−30 到 12） | 8 / 12 | 0.59 |
| PB | 43 | 0.12 | 0.02 | 5 | 1 | −4（−15 到 8） | 1 / 2 | 0.97 |
| Progen | 35 | 0.00 | 0.09 | 0 | 3 | +3（−3 到 13） | 1 / 2 | 0.90 |
| Prolif | 74 | 0.19 | 0.22 | 14 | 16 | +2（−14 到 18） | 6 / 3 | 0.82 |
| T4 | 96 | 0.25 | 0.35 | 24 | 34 | +10（−16 到 36） | 13 / 13 | 0.16 |
| T8 | 95 | 0.24 | 0.35 | 23 | 33 | +10（−16 到 32） | 5 / 15 | 0.02 |
| cDC | 75 | 0.09 | 0.20 | 7 | 15 | +8（−10 到 23） | 9 / 7 | 0.99 |
| cM | 97 | 0.30 | 0.40 | 29 | 39 | +10（−12 到 32） | 12 / 18 | 0.25 |
| ncM | 82 | 0.22 | 0.32 | 18 | 26 | +8（−12 到 28） | 5 / 12 | 0.21 |
| pDC | 48 | 0.17 | 0.13 | 8 | 6 | −2（−18 到 14） | 4 / 5 | 0.87 |
| **合并** | **828** | **0.18** | **0.23** | **150** | **194** | **+44（−22 到 118）** | **71 / 97** | **0.04** |

![阶段二跨个体结果](ctpred_ag/figures/stage2_cross_individual.png)

### 9.2 分层结果（合并全部细胞类型）

| 分层 | A_ind π1 | C_ind π1 | p < 0.05（A / C） |
| --- | --- | --- | --- |
| 第一批（p < 5e-8） | 0.19 | 0.28 | 47 / 65 |
| 第二批 | 0.15 | 0.16 | 24 / 32 |
| 该细胞类型中 eQTL 显著 | 0.14 | 0.31 | 16 / 24 |
| 该细胞类型中 eQTL 不显著 | 0.19 | 0.21 | 55 / 73 |
| 只用欧洲裔（148 人） | 0.09 | 0.08 | 65 / 79 |
| 只用亚裔（105 人） | 0.10 | 0.12 | 76 / 87 |

### 9.3 解读

- AlphaGenome 组在合并后整体更好：p < 0.05 的“基因 × 细胞类型”从 71 个增加到 97 个（差值的 bootstrap 95% CI 为 8 到 47，不包含 0），−log10 p 的配对 Wilcoxon p = 0.04；m1 从 150 增加到 194，但置信区间（−22 到 118）包含 0。
- 优势集中在 T4、T8、cM、ncM、cDC 这些样本量大、表达基因多的细胞类型；单个细胞类型里只有 T8 的 Wilcoxon 检验达到 0.05。NK、PB、pDC 上 Enformer 的 m1 更高，但这些细胞类型基因数少、置信区间都很宽。
- 在 eQTL 本身显著的“基因 × 细胞类型”上，AlphaGenome 的 π1 是 Enformer 的两倍多（0.31 对 0.14），这是最符合预期的一组：已知有 cis 遗传信号的地方，AlphaGenome 更能捕捉到。
- 两组的预测方向一致率只有约 62%，正相关和负相关的比例都接近一半，说明和原文一样，个体间预测的方向不可靠，所以只能用 p 值和 π1。
- 按祖先拆开后两组差别消失，π1 都只有 0.1 左右，主要因为样本量减半后检验力不足。
- 局限：只有 104 个已知 eGene，π1 偏高且不能外推；每个细胞类型只有 35-97 个基因，单个细胞类型的比较都不显著；单倍型汇总方式和观测表达的处理方式还没做敏感性分析。

### 9.4 计算成本

| 项目 | 用量 |
| --- | --- |
| 基因型处理（liftover、两批 Beagle 插补） | CPU 约 10 分钟 |
| AlphaGenome 100KB 个体化特征 | 20,877 条序列，0.48 GPU 小时（A100，约 0.065 秒一条） |
| Enformer 个体化特征 | 37,801 条序列，3.87 GPU 小时（A100 约 0.33 秒一条，A40 约 0.53 秒一条） |
| ctPred 重训（两组）、预测、评价 | 各几分钟 |

## 10. 可选扩展（不在本次主线）

- PEN 对照：用观测表达和 cis SNP 训练弹性网络，比如按 200 人和 56 人划分训练集和测试集，在测试个体上和 ctPred 比较（对应原文 Fig. 3b-d）。
- 用 GTEx 全血 PrediXcan 模型在 SLE 个体上计算 GReX，作为遗传调控表达的代理指标（对应原文 Fig. 3e）。
- 扩展到全部基因，或者加上 AlphaGenome 1 Mb 序列长度。
- l-ctPred 线性化和 SLE 的 S-PrediXcan TWAS。

## 11. 实验日志

| 日期 | 内容 | 备注 |
| --- | --- | --- |
| 2026-11-23 | 确定阶段二方案：只做 SLE 队列跨个体验证，AlphaGenome 用 100KB 档，测试染色体基因子集，Enformer 用相同基因和个体作对照 | |
| 2026-11-23 | 会前时间有限，先只跑 104 个已知 eGene（测试染色体上 Perez cis-eQTL 达到 p < 1e-5），按信号强度分两批排队 | 完整 2,385 个基因留到会后 |
| 2026-11-23 | 重训并保存 ctPred（和阶段一完全一致）；自行插补基因型（两芯片批次分开，Beagle + 1000G）；Enformer 参考特征和原作者完全对上（r = 1.000）后提取个体化特征 | 17:06 两组特征全部完成；GPU 排队是主要耗时 |
| 2026-11-24 | 预测、评价、作图完成。AlphaGenome 组合并后 p < 0.05 的基因 × 细胞类型 97 个对 71 个（CI 不含 0），Wilcoxon p = 0.04；m1 194 对 150（CI 含 0）；eQTL 显著的组合上 π1 0.31 对 0.14 | Slurm 任务 57654557 |

## 12. 待讨论问题

- 6 个基因窗口内没有 SNV，要查一下原因，看是不是插补区域或 QC 出了问题。
- 下一步：扩展到测试染色体全部 2,385 个基因（AlphaGenome 约 10 GPU 小时，Enformer 约 90 GPU 小时，按本次去重率估计），再决定是否加 PEN 对照。
- 基因型有没有现成的插补版本？本次是自己插补的，可以和同学的版本对照。
- 两条单倍型是先平均特征，还是先分别预测表达再平均？以原作者 Geuvadis 数据的约定为准，另一种作为敏感性分析。
- 观测表达是否还需要回归表达 PC 或 PEER 因子？可以作为敏感性分析。
- 混合祖先队列中，主分析用全部个体还是只用欧洲裔？目前计划主分析用全部个体，并按祖先分层报告。
