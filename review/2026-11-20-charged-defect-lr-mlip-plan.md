# 带电缺陷 × 长程 MLIP：问题定位、文献地图与研究计划

> **已被 [2026-11-20-roadmap-charged-defect-mlip.md](2026-11-20-roadmap-charged-defect-mlip.md) 取代。** 本文中"大超胞外推作为主线"的计划不再采用；§1–§4 的分析和文献仍可参考。

日期：2026-11-20
依据：King, Kim, Zhong, Cheng, *Nat. Commun.* 16, 8763 (2025)（LES），以及下列预印本（大多未经同行评审）

---

## 0. 一句话结论

- **MACE 可以用 LES 做长程静电**，已有现成实现（MACE-LES）。多电荷态可以用论文里的 `B_i ⊕ Q` 全局电荷拼接处理。
- **LES 会不会比 Polar 好，不能先验判断**。固定超胞上的拟合误差，LES 很可能更低。但 LES 没有总电荷约束，原文自己也承认全局嵌入"在尺寸变化时有局限"。Polar 用 Fukui 平衡强制总电荷，物理上更适合"同一电荷态、不同超胞"。真正能分出高下的测试是**超胞尺寸迁移**，不是固定超胞的 RMSE。
- **"带电缺陷的可迁移性"是重要问题，但要问窄、问具体**。最值得做、目前也空着的一个问题是：
  > 带电荷感知的 MLIP，能否在小超胞上训练后，正确外推到大超胞和稀释极限，也就是学到 q²/(εL) 这类镜像电荷标度？
  最接近的两篇工作都把它列为 future work，没有做。

---

## 1. LES 论文要点（与我们相关的部分）

| 点 | 内容 | 对带电缺陷的含义 |
|---|---|---|
| 机制 | 局域特征经 MLP 得到潜电荷 q_i，再做 Ewald 求和，只用能量和力训练 | 不需要 Bader 或 Hirshfeld 电荷标签 |
| k=0 项 | 倒空间求和省略 k=0，等价于 tinfoil 加均匀背景 | **和 DFT 带电超胞的 jellium 约定一致**，可以直接拟合未修正的 DFT 能量 |
| 电荷中性 | 不强制中性；残余电荷视为均匀背景 | 总电荷不受控，是潜在隐患 |
| 多电荷态 | 把总电荷 Q 拼到局域特征上（B_i ⊕ Q） | 原文 p.3 明说："有局限，例如带电体系尺寸变化时" |
| 局限 | 局域电荷假设缺少理论保证；长程电荷转移可能失效 | 缺陷电荷局域与离域（如极化子）正是这种边界情形 |
| 证据 | Au₂/MgO 掺杂、Ag₃⁺/⁻、Na₈/₉Cl₈⁺ 上优于 4G-HDNNP；预测电荷更像**响应电荷**，不是 DFT 部分电荷 | 支持用 Δq（掺杂前后差）做电荷审计，而不是绝对 q |

补充：pLES（arXiv 2611.06575）指出，LES 在周期体系中存在**净电荷伪影**和自能项，并且局域潜电荷可能**像导体一样屏蔽**。对带电缺陷（净电荷不为零的周期胞），这一点是必须处理的技术细节。

## 2. LES vs MACE-POLAR（针对带电缺陷）

| 维度 | MACE-LES (+Q 嵌入) | MACE-POLAR-1 |
|---|---|---|
| 总电荷 | 嵌入拼接，不强制 | Fukui 平衡，强制总电荷和自旋 |
| 非局域响应 | 电荷只依赖局域环境 | 非自洽的长程多极更新，感受野 12/18 Å |
| 预训练 | 无材料基础模型（待核实） | OMol25，分子数据，ωB97M-V |
| 固定超胞拟合 | SrTiO3 中：LES 14.8 meV vs POLAR 24.4 meV（中性 Schottky，数字未核实） | 同上 |
| Sb2Se3 带电缺陷 | Walsh 组 SI S5：不如全局嵌入 MACE（固定超胞） | 同左 |
| 介电屏蔽 | 只能在感受野内学到，远场不严格 | 同样非自洽，远场不严格 |

**判断**：在**固定超胞**上，"MACE + 全局嵌入"已经是 SOTA，LES 和 Polar 都没赢（Walsh 组 SI S5）。长程模型的价值只可能体现在**超胞尺寸、缺陷浓度、缺陷间距的外推**上。这也正是全局嵌入在原理上做不到的：它对任意 L 给出相同的电荷贡献。

**量级估计**（需要用实测 ε 重算）：Makov–Payne 首项 q²α_M/(2εL)。取 q=2、L≈12 Å、ε≈15，约为 0.4 eV。这比 Walsh 组宣称的 0.02 eV 转变能级精度**大一个数量级以上**，所以尺寸效应是真问题。如果 ε 很大（例如 Sb2Te3），这一项会被压得很小，长程模型的优势也随之消失。

## 3. 问题重要性：怎样问才算好问题

"MLIP 对带电缺陷的可迁移性"太宽。拆成四个可检验的轴：

1. **超胞尺寸 / 稀释极限**：E_f(q, L) 能否随 L 正确标度？综述（arXiv 2605.16611）把"形成能与超胞无关"列为缺陷 MLIP 物理正确的判据；arXiv 2609.24293 指出高价带电缺陷仅靠小超胞数据不足以外推。**空白最大，优先做。**
2. **电荷态**：留一个 q 不训练，看能否内插或外推。
3. **缺陷类型**：V_Sb → V_Se、反位缺陷、缺陷复合体。
4. **体系**：Sb2Se3 → Sb2Te3。

注意事项：
- **Sb2Te3 带隙小（约 0.2–0.3 eV）、本征简并 p 型、ε 极大**，带电缺陷转变能级的意义和长程静电的重要性都打折扣。适合作为"应用 / 回答审稿人"的部分，不适合作为方法验证的主体系。方法验证建议用 Sb2Se3，带隙约 1.2 eV，数据现成。（带隙数值为文献常识，需核实。）
- 两者都是层状、各向异性材料，FNV 的各向同性假设不成立，参考修正应用 Kumagai–Oba 各向异性版本。

## 4. 文献地图：模仿谁、以谁为 baseline

| 角色 | 文献 | 用法 |
|---|---|---|
| **要超越的 SOTA / 数据来源** | Wang, Mosquera-Lois, Walsh, arXiv 2603.05238 | MACE + 全局电荷嵌入 + 多保真度；固定 59 原子超胞；转变能级误差 ≤0.02 eV。**主 baseline** |
| **benchmark 设计模板** | Wong, Langer, Maurer, Hine, arXiv 2610.00794（SrTiO3） | 相同划分下比较 MACE / LES / POLAR / LOREM，包含超胞尺寸外推测试。但只做了**中性**缺陷，并把非中性超胞列为 future work。**我们正好补上带电部分** |
| 方法：LES | King et al., Nat. Commun. 2025（本文）；Kim et al., arXiv 2507.14302（通用增强框架，含 MACE-LES） | LES 实现、电荷审计方法（Fig. 5g 的 Δq） |
| 方法：周期带电修正 | Ibrahim, arXiv 2611.06575（pLES） | 净电荷伪影、自能、屏蔽行为，带电周期胞必读 |
| 方法：Polar | MACE-POLAR-1, arXiv 2602.19411；MACE 文档 | Fukui 总电荷控制 |
| 材料类极化基础模型 | Gao et al., Nat. Commun. 2025 (10.1038/s41467-025-65496-3) | 另一个带极化长程项的材料基础模型，可作为额外对照 |
| 前序工作 | Mosquera-Lois, Kavanagh, Ganose, Walsh, npj Comput. Mater. 2024 | MLFF 加速缺陷结构搜索（ShakeNBreak） |
| 动机 | arXiv 2609.24293（小超胞训练策略）；综述 arXiv 2605.16611 | 尺寸无关性判据；小超胞不足以外推 |
| DFT 参考修正 | Freysoldt, Neugebauer, Van de Walle, PRL 2009；Kumagai & Oba, PRB 2014 | 有限尺寸修正的参考值 |

## 5. 研究计划

### 阶段 0：理清家底（约 1 周）
- [ ] 和 Yile 确认：数据是否就是 Zenodo 10.5281/zenodo.22756145；哪些模型是下载的，哪些是自己微调的。
- [ ] 确认原数据的超胞尺寸、k 点、是否做过有限尺寸修正、ε 张量（ε∞ 与 ε0）。
- [ ] 用实际 ε 计算 Makov–Payne 量级。**决策门**：如果 q=±1、±2 在可行超胞范围内的尺寸效应都小于 50 meV，长程主线不成立，转向电荷态 / 缺陷迁移或动力学。

### 阶段 1：建尺寸迁移测试集（2–4 周，最耗算力）
- Sb2Se3 中 V_Se(1)、V_Sb(1)，选 2–3 个电荷态（含 ±2），3–4 个超胞尺寸（原 59 原子，再加约 2×、4×、8×）。
- 大超胞先用 PBE 单点和弛豫，再用少量 HSE 校准，沿用多保真度思路。
- 每个点同时保存**未修正 DFT 能量**和**修正后能量**。

### 阶段 2：模型对比（与阶段 1 并行准备）
| 模型 | 说明 |
|---|---|
| A. MACE + 全局 Q 嵌入 | 复现 Walsh 组 baseline |
| B. MACE-LES + Q 嵌入 | 本文方法 |
| C. MACE-POLAR-1 微调 | Fukui 电荷控制 |
| D.（可选）pLES 或 Gao et al. | 修正的周期静电 / 材料极化基础模型 |

训练协议：(i) 只用最小超胞训练；(ii) 小 + 中超胞混合训练。测试集为更大超胞。

核心指标：
1. **E(q, L) 原始能量随 L 的曲线**：正确的长程模型应复现 DFT 未修正能量的 1/L 标度，全局嵌入模型应是一条平线。这是全文的核心图。
2. 外推到 L→∞ 的形成能，对比 DFT + Kumagai 修正。
3. 基态构型 RMSD、转变能级。
4. 电荷审计：LES 和 Polar 预测的 Δq 对比 DFT 电荷密度差（仿本文 Fig. 5g）。

### 阶段 3：其他迁移轴（2–3 周）
- 留一电荷态、V_Sb ↔ V_Se 互迁、少量反位缺陷。
- 带电缺陷 MD（例如有限温度下电荷态相关的结构涨落）。

### 阶段 4：应用 Sb2Te3（回答 Wiley 审稿人）
- 先评估 Sb2Te3 中讨论转变能级是否有意义（小带隙、简并掺杂），再决定写多少。

## 6. 论文增量定位（候选标题方向）

"带电荷感知的 MLIP 能否学到带电缺陷的静电学，还是只记住了固定超胞？"

- 第一次系统测试长程 MLIP 在**带电**缺陷上的超胞尺寸、电荷态、缺陷类型迁移；SrTiO3 工作只做了中性，Walsh 组只用了固定超胞。
- 用 Makov–Payne 标度作为诊断指标，判断模型是否"真的学到了长程物理"。
- 电荷局域审计。
- 风险：如果高 ε 让尺寸效应很小，主结论可能是"长程不必要"。这也是一个有用的负结果，但需要提前和导师 / 合作者对齐预期。

---

### Sources
- [King et al., Nat. Commun. 2025 (LES)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12488997/)
- [Multi-fidelity MLIPs for Charged Point Defects, arXiv 2603.05238](https://arxiv.org/html/2603.05238)
- [Long-Range MLIPs for Defect Energetics in SrTiO3, arXiv 2610.00794](https://arxiv.org/html/2610.00794v1)
- [MACE-POLAR-1, arXiv 2602.19411](https://arxiv.org/html/2602.19411)
- [MACE Electrostatic docs](https://mace-docs.readthedocs.io/en/latest/guide/polar_mace.html)
- [Universal augmentation framework for long-range electrostatics, arXiv 2507.14302](https://arxiv.org/html/2507.14302v1)
- [Exact periodic electrostatics for latent-charge MLPs (pLES), arXiv 2611.06575](https://arxiv.org/pdf/2611.06575)
- [Gao et al., polarizable long-range foundation potential for materials](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12647596/)
- [Small-supercell training strategy, arXiv 2609.24293](https://arxiv.org/html/2609.24293)
- [ML approaches to point defects (review), arXiv 2605.16611](https://arxiv.org/pdf/2605.16611)
- [Mosquera-Lois et al., npj Comput. Mater. 2024](https://ar5iv.labs.arxiv.org/html/2401.12127)
- [Design space of self-consistent electrostatic MLIPs, arXiv 2603.14700](https://arxiv.org/html/2603.14700)
- [Electrostatics-based finite-size correction (Kumagai & Oba), arXiv 1402.1226](https://arxiv.org/pdf/1402.1226)
