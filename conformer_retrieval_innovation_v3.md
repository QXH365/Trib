# 从多模态谱检索构象:创新点 v3(细节补全版)

> **两个创新点,不多不少。**
> **I. EGIB** — 等变几何信息瓶颈(白化 + 门控是它的组件)
> **II. RHE** — 刚体-铰链编码(粒度 + 编码)

---

## 本版相对 v2 的改动

| | 改动 |
|---|---|
| **新增 Part 0** | 从零讲清 irrep / 通道 / 宇称 / 哪些操作合法 —— v2 直接用了这些词,是我的错 |
| **引理 A/B/C** | 全部补完整证明 + 子引理 + 反直觉之处的解释 |
| **🔴 推论 A2 纠错** | **v2 说"VGIB 的非零均值先验非法" —— 我说过头了。重推之后发现它其实合法。真正的断点在别处,而且更硬。见 §3.3** |
| **新增 §3.4** | VGIB 到底做了什么 —— 逐行拆解它的界 |
| **新增 §3.9** | 我们的网络如何逐层保证等变性 + 实现陷阱 + 单元测试 |
| **新增 Part 4 全部** | RHE 从 RDKit 代码写到完整前向 |
| **🆕 新发现 1** | **Fourier 基自动解决自同构问题**(甲基 $C_3$ ⟹ 只有 $k\equiv0\bmod3$ 存活) |
| **🆕 新发现 2** | **I / II 的分工是物理的**:片段**内** = EGIB/$SO(3)$,片段**间** = RHE/$S^1$ |

---
---

# Part 0 · 预备知识:irrep 和通道到底是什么

> 这一部分是我 v2 欠的债。全部从零讲。**如果你已经熟,跳到 §0.7 的两张表 —— 那两张是最实用的。**

## 0.1 等变性:先把话说清楚

一个构象 $C$ = 一堆原子的坐标 $\{\vec r_i\}_{i=1}^{N}$,$\vec r_i\in\mathbb R^3$。

把整个分子旋转一下:$\vec r_i \to R\vec r_i$,其中 $R\in SO(3)$ 是 $3\times3$ 旋转矩阵($R^\top R=I$, $\det R=+1$)。记新构象为 $RC$。

现在从分子算一个量 $f(C)$。它有三种可能:

| 类型 | 定义 | 例子 |
|---|---|---|
| **不变 (invariant)** | $f(RC)=f(C)$ | 键长 $\|\vec r_i-\vec r_j\|$、键角、能量、二面角 |
| **等变 (equivariant)** | $f(RC)=R\,f(C)$ | 力 $\vec F_i$、偶极 $\vec\mu$、速度 |
| **既不是** | 什么都不满足 | $\vec r_i$ 的 $x$ 分量、$\vec v\odot\vec v$(逐分量平方) |

**为什么必须要求这两条之一**:分子的物理性质不依赖你把它摆成什么朝向。如果你的模型对同一个分子的两种摆法给出不同的谱匹配分数,那是 bug,不是特征。

## 0.2 关键推广:不只有"向量"

上面"等变"的定义写成 $f(RC)=Rf(C)$,好像只对 3 维向量成立。**其实不是。** 看这些量在旋转下怎么变:

| 量 | 维数 | 旋转下 |
|---|---|---|
| 能量 $E$(标量) | 1 | $E\to E$,即 $E\to 1\cdot E$ |
| 偶极 $\vec\mu$(矢量) | 3 | $\vec\mu\to R\vec\mu$,$R$ 是 $3\times3$ |
| 四极矩 $Q$(无迹对称张量) | **5** | $Q\to RQR^\top$;把它拉平成 5 维向量 $q$ 后,$q\to D^{(2)}(R)\,q$,$D^{(2)}$ 是 $5\times5$ |
| 极化率导数的高阶部分 | 7 | $\to D^{(3)}(R)$,$7\times7$ |

**看出规律了吗**:对每个整数 $l=0,1,2,\dots$,存在一个 $(2l+1)$ 维的空间,旋转在它上面的作用是一个 $(2l+1)\times(2l+1)$ 的矩阵 $D^{(l)}(R)$。

$$\dim = 2l+1:\quad l=0\to 1,\quad l=1\to 3,\quad l=2\to 5,\quad l=3\to 7,\ \dots$$

$D^{(l)}(R)$ 叫 **Wigner-D 矩阵**。特殊情形:
- $D^{(0)}(R)=1$($1\times1$ 的"矩阵",就是数字 1)⟹ **type-0 = 不变**
- $D^{(1)}(R)=R$ ⟹ **type-1 = 普通的 3 维矢量**
- $D^{(2)}(R)$ = $5\times5$,对应无迹对称张量

**重要性质:$D^{(l)}(R)$ 是正交矩阵**(在实基下),即 $D^{(l)\top}D^{(l)}=I_{2l+1}$。
⟹ **它保长度**:$\|D^{(l)}(R)\vec x\|=\|\vec x\|$。这条后面证明里要反复用。

> 💡 **你已经见过 $D^{(l)}$ 了,只是没这么叫它**:球谐函数 $Y_l^m$ 就是这些空间的基。旋转分子时,$l$ 阶球谐的系数按 $D^{(l)}$ 混合,**而且从不和别的 $l$ 混**。这就是下一节的重点。

## 0.3 "不可约"(irreducible)为什么重要

$D^{(l)}$ 叫 **irrep(irreducible representation,不可约表示)**。"不可约"的意思是:

> **这个 $(2l+1)$ 维空间里,没有任何真子空间在所有旋转下保持不动。**
> 换句话说,你没法把它拆成更小的、互不干扰的块。

**为什么这条极其重要 —— 一个具体的例子:**

拿一个一般的 $3\times3$ 矩阵 $M$(9 个分量),它在旋转下 $M\to RMR^\top$。**它是可约的**,可以精确拆成三块:

$$\underbrace{M}_{9} \;=\; \underbrace{\tfrac13\mathrm{tr}(M)\,I}_{\text{迹},\ 1\ \text{维},\ l=0} \;\oplus\; \underbrace{\tfrac12(M-M^\top)}_{\text{反对称},\ 3\ \text{维},\ l=1} \;\oplus\; \underbrace{\tfrac12(M+M^\top)-\tfrac13\mathrm{tr}(M)I}_{\text{无迹对称},\ 5\ \text{维},\ l=2}$$

$$1+3+5=9\ \checkmark$$

**旋转永远不会把这三块混在一起。** 迹永远是标量,反对称部分永远是矢量,无迹对称部分永远是 5 维的。

> ## **这就是 irrep 语言的全部意义:任何几何量都能唯一地拆成一堆 irrep 的直和,而旋转只在每个 irrep 内部搅动,从不跨 irrep。**

**这也是"逐 irrep 做事"的正当性来源。** 后面引理 A/B/C 全都是这句话的推论。

## 0.4 通道(channel)是什么 —— 这是 ML 概念,不是物理

**通道 = 同一种 irrep 的独立副本数。** 就像 CNN 里的 feature map 通道。

举例:
- **SchNet**:每个原子有 $h_i\in\mathbb R^{128}$。这是 **128 个 type-0 通道**。e3nn 记号:`128x0e`
- **PaiNN**:每个原子有
  - $s_i\in\mathbb R^{128}$ —— **128 个 type-0 通道**
  - $\vec v_i\in\mathbb R^{3\times128}$ —— **128 个 type-1 通道**,每个通道是一个 3 维矢量
  - e3nn 记号:`128x0e + 128x1o`

**关键区分**:

$$\underbrace{\vec v_i}_{3\times128} :\qquad \underbrace{3}_{\text{几何维,会被旋转搅}}\ \times\ \underbrace{128}_{\text{通道维,永远不被搅}}$$

旋转的作用:
$$\vec v_i^{(c)} \;\longrightarrow\; R\,\vec v_i^{(c)}\qquad \textbf{对每个通道 }c\textbf{ 独立地作用}$$

> **旋转在 $(2l+1)$ 维内部搅动,从不跨通道。**
> ⟹ 所以给每个通道乘一个自己的标量门 $\lambda^{(c)}$ 是合法的(标量和 $R$ 交换)
> ⟹ 但把通道 $c_1$ 的向量加到通道 $c_2$ 上也是合法的(同类型 irrep 之间线性组合可以)
> ⟹ **但把 type-0 加到 type-1 上不行**(见 §0.7)

**类比 CNN**:
| CNN | 等变网络 |
|---|---|
| feature map: $(H, W, C)$ | 原子特征: $(2l+1, C_l)$ |
| $H,W$ 是空间维,平移会搅动 | $2l+1$ 是几何维,旋转会搅动 |
| $C$ 是通道维,平移不搅动 | $C_l$ 是通道维,旋转不搅动 |
| $1\times1$ 卷积 = 只在通道上混 | 逐 irrep 的线性层 = 只在通道上混 |

## 0.5 宇称 e / o —— 和你的手性筛选直接相关

e3nn 记号里的 `0e`、`1o` 后面那个字母是**宇称(parity)**。看的是**空间反演** $\vec r\to-\vec r$(不是旋转):

| 记号 | 名字 | 反演下 | 例子 |
|---|---|---|---|
| `0e` | 标量 | 不变 | 能量、电荷、键长 |
| `0o` | **赝标量** | **变号** | **手性!**、$\vec a\cdot(\vec b\times\vec c)$、二面角的符号 |
| `1o` | 矢量 | 变号 | 位置、偶极、力 |
| `1e` | 赝矢量 | 不变 | 角动量、磁矩、$\vec a\times\vec b$ |

> ### ⚠️ **对你直接相关的一条:手性是赝标量(`0o`)。**
> **如果网络只由 `0e` 和 `1o` 构成,它无法区分对映体。** 这是等变网络的已知盲区。
> 你在 SpecDiffMol 里做过手性筛选,应该撞过这个。
>
> **对本任务的含义**:同一 SMILES 的 6 个构象,如果立体中心固定,它们不是对映体 —— 但**构象手性**存在(螺旋构象、阻转异构体)。而且**振动圆二色(VCD)光谱专门测这个**。如果将来加 VCD 模态,`0o` 通道就是必须的。**现在先记着,不是当务之急。**

## 0.6 CG 张量积(一句话)

两个 irrep 相乘怎么办?**Clebsch-Gordan 分解**:

$$l_1 \otimes l_2 \;=\; |l_1-l_2| \oplus \dots \oplus (l_1+l_2)$$

例:$1\otimes1 = 0\oplus1\oplus2$,即两个矢量相乘给出:
- $l=0$:$\langle\vec a,\vec b\rangle$ **点积** ⟹ 标量 ✓
- $l=1$:$\vec a\times\vec b$ **叉积** ⟹ 矢量(但宇称变了:`1o`⊗`1o`→`1e`)
- $l=2$:无迹对称部分 ⟹ 5 维

**这是等变网络里唯一合法的"乘法"。** NequIP/MACE/SEGNN 的核心算子就是它。PaiNN 只用了 $1\otimes1\to0$(点积)和 $0\otimes1\to1$(数乘)这两个特例,所以便宜。

## 0.7 两张最实用的表

### 表 A:哪个网络有哪些 irrep

| 网络 | irreps | e3nn 记号 | 能不能做 EGIB |
|---|---|---|---|
| **SchNet** | 只有 type-0 | `128x0e` | ❌ **没有几何通道可压**。第一层就把 $\vec r$ 压成了 $\|\vec r_{ij}\|$,几何在那一刻死了。**FACET 用的就是它** |
| DimeNet / GemNet | type-0(用角度但仍是标量) | `...x0e` | ❌ 同上 |
| **EGNN** | type-0 + 坐标 | 隐式 `Fx0e + 1x1o` | ⚠️ **只有 1 个 type-1 通道**(就是坐标本身),太窄。**你 SpecDiffMol 大概率是这个** |
| **PaiNN** | type-0 + type-1(多通道) | `128x0e + 128x1o` | ✅ **推荐起点**,便宜 |
| NequIP / MACE / SEGNN | 任意 $l$ | `...x0e + ...x1o + ...x2e` | ✅ 最全,贵 |

> 🔴 **这张表直接决定实验设计**:
> **SchNet → PaiNN → NequIP 这条消融线,就是"EGIB 的立论"的直接证据。**
> 如果换成 PaiNN 后 EGIB 的增益出现、换成 NequIP 后继续涨 → 说明增益确实来自几何通道上的瓶颈,不是随便加了个门。
> 如果 SchNet 上 EGIB 也涨 → **立论塌了**,因为 SchNet 根本没有几何通道。

### 表 B:哪些操作合法 —— **贴在显示器上那张**

| 操作 | 合法? | 为什么 |
|---|---|---|
| $\|\vec r_{ij}\|$ | ✅ `1o`→`0e` | $\|R\vec r\|=\|\vec r\|$ |
| $\hat r_{ij}=\vec r_{ij}/\|\vec r_{ij}\|$ | ✅ `1o`→`1o` | 分子等变、分母不变 |
| **标量 × type-$l$** | ✅ | 标量和 $R$ 交换:$\lambda(R\vec v)=R(\lambda\vec v)$ ← **门就是靠这条** |
| $\langle\vec v_i,\vec v_j\rangle$ | ✅ `1o`⊗`1o`→`0e` | CG |
| $\vec v_i\times\vec v_j$ | ✅ `1o`⊗`1o`→`1e` | CG,注意宇称变了 |
| MLP on type-0 | ✅ | 标量随便搞 |
| **MLP on type-$l\geq1$** | ❌ | 逐分量非线性 $\sigma(R\vec v)\neq R\sigma(\vec v)$ |
| **LayerNorm on type-$l\geq1$** | ❌ | 减均值 = 加一个非零常向量 → 见下一行 |
| **type-$l\geq1$ 加 bias $\vec b$** | ❌ | $R(\vec v+\vec b)=R\vec v+R\vec b \neq R\vec v+\vec b$ 除非 $\vec b=\vec 0$ |
| **把标量 broadcast 加到 type-1** | ❌ | $\vec v + h\cdot\vec 1$:需要 $R\vec 1=\vec 1$,但唯一的旋转不变矢量是 $\vec 0$ |
| type-$l$ 通道之间线性组合 | ✅ | $W$ 只混通道维,不碰几何维 |
| **type-$l$ 求和读出** | ✅ 输出仍是 type-$l$ | $\sum_j R\vec v_j = R\sum_j\vec v_j$ |
| **各向同性高斯噪声 $\mathcal N(0,\sigma^2I_{2l+1})$** | ✅ | ← **引理 A** |
| **各向异性噪声 / 非零均值噪声(固定的)** | ❌ | ← **引理 A** |

> ### 🔑 **表 B 倒数第 4 行是整个创新点 I 的引理 B:**
> ### **在 type-$l\geq1$ 通道上,唯一等变的"加法"就是加 $\vec 0$。**
> ### **所以 2D 想碰几何通道,只能乘,不能加。**

---
---

# Part 1 · 设定与目标(地基,**不是卖点**)

| 符号 | 含义 |
|---|---|
| $G$ | 2D 图(SMILES),**候选集内共享** |
| $C_1,\dots,C_K$ | $K=6$ 个多样化构象,同一 $G$ |
| $S=(S_1,\dots,S_M)$ | $M$ 个模态的谱,由某个 $C_{k^*}$ 经 DFT 算出 |
| $Y=k^*$ | 标签 |

**精确分解**($G=\mathrm{coarsen}(C)$ 是确定性函数):

$$I(T;C)=\underbrace{I(T;G)}_{\text{拓扑通道}}+\underbrace{I(T;C\mid G)}_{\text{构象通道}}$$

<details><summary>两行推导</summary>

链式法则:$I(T;C,G)=I(T;G)+I(T;C|G)$
$G=f(C)$ ⟹ $(C,G)$ 由 $C$ 完全决定 ⟹ $I(T;C,G)=I(T;C)$ ∎
</details>

**完全 nuisance**:$I(S;G)\gg0$ 而 $I(Y;G)=0$ —— 2D 解释了输入的绝大部分,却解释了标签的零。

**目标**:$\mathcal L=-I(T;Y)+\beta_G I(T;G)+\beta_C I(T;C|G)$,$\beta_G\gg\beta_C$

## 🔴 但这不能当创新点

| 已有工作 | 距离 |
|---|---|
| **CDIB** (Neural Networks 2025) — 条件解耦 IB,2D/3D 多视图 | **几乎重合** |
| **MVCIB** — 2D+3D 预训练的多视图条件 IB | **几乎重合** |
| **S-CGIB** (Hoang & Lee 2025) | 近 |
| **ESIB-Mol** — 专家引导的子结构 IB(官能团) | 近,且撞 PA-IB 那条线 |
| **Moyer et al.** (NeurIPS'18) — $\min -I(T;Y)+\beta I(T;S)$ | **就是这个式子** |
| Achille–Soatto / Fischer CEB | 祖宗 |

> **照写(它是后面一切的前提),但在 intro 里只占两句,主动引 CDIB/MVCIB/Moyer,不 claim 新颖性。**
> **主动承认,比被审稿人指出来强。**

---
---

# Part 2 · 真正的缺口:没有人的瓶颈变量是 3D 几何对象

## 2.1 把所有分子 IB 的瓶颈变量列出来

| 方法 | 瓶颈变量 $T$ 是什么 | 数学对象 | 压缩操作 |
|---|---|---|---|
| GIB / VGIB / CGIB / SIB / GSAT / S-CGIB | **子图** | **2D 图** | 丢节点/丢边/随机注意力 |
| ESIB-Mol | 子结构(官能团) | **2D 图** | 专家筛选 |
| CDIB / MVCIB / GraphMVP / 3D InfoMax | 3D 编码器吐出的**向量** | $\mathbb R^d$ **里的一个点** | 对向量做 VIB |
| **EGIB(我们)** | **3D 几何本身** | **irrep 通道 / 扭转流形** | **逐 irrep 各向同性噪声注入** |

> **"3D 信息瓶颈"至今全都是"用 3D 特征做的普通瓶颈",不是"对 3D 几何做的瓶颈"。**
> CDIB/MVCIB 把 3D 用 SchNet/Uni-Mol 编码成一个不变向量,再对它做 VIB —— **那一刻几何已经死了**,瓶颈作用的对象是 $\mathbb R^d$ 里的一个点,和图片、句子没有区别。
> GIB 系的瓶颈变量至少还是结构化对象(子图),但它是 **2D** 的。

## 2.2 为什么没人做:两个硬约束

1. **不能丢原子。** 6 个候选原子数相同、连接相同。VGIB "丢掉不重要的节点"在语义上就是错的。
2. **压缩必须和 E(3) 交换。** 往几何特征里注噪声,一不小心破坏等变 —— 而破坏等变之后,你压缩的是"参考系",不是"几何"。

## 2.3 SEGNN 已经把话说到嘴边了

SEGNN(ICLR'22 spotlight)用**信息论语言**表述等变性:

> 不变函数**移除**信息(输出无法重建朝向);等变函数**保留**信息(几何信息贯穿网络)。因此即使最终输出不变,也应**尽可能晚地丢弃几何信息**。

- **SEGNN 的答案**:全程等变,最后一刻才丢 —— 二选一的粗暴策略
- **EGIB 的答案**:不是早丢也不是晚丢,是**按 2D 已经决定了多少,逐原子逐 irrep 地选择性丢**

> **"该在哪里丢多少几何信息"的数学工具就是 IB。SEGNN 提出了这个问题却没有工具;IB 是工具却从没被搬进等变网络。这个交叉是空的。**

> 🔴 **必须查证**:"equivariant information bottleneck" / "irrep-level VIB" / "geometric IB with steerable features"。我搜了没找到,但搜不到 ≠ 不存在。**如果存在,创新点 I 塌掉。这是动手第一件事。**

---
---

# Part 3 · 创新点 I:EGIB — 等变几何信息瓶颈

> **第一个瓶颈变量是 3D 几何对象的信息瓶颈。**
> **而它的设计不是被设计出来的,是被等变性推出来的。**

## 3.1 定义

**骨架**:E(3)-**等变** MPNN(PaiNN 起步)。原子 $i$ 携带:

$$s_i\in\mathbb R^{C_0}\ (\texttt{0e}),\qquad \vec v_i\in\mathbb R^{3\times C_1}\ (\texttt{1o}),\qquad [\,T_i^{(2)}\in\mathbb R^{5\times C_2}\ (\texttt{2e})\,]$$

**瓶颈变量**:

$$\boxed{\ \lambda_i^{(l,c)}\ :\quad \text{原子 } i\ \times\ \text{irrep 阶 } l\ \times\ \text{通道 } c\ }$$

**一个三阶张量的门。** 对照 VGIB:它的门是 $\lambda_i$ —— **只有原子一个维度,而且只作用在标量上**。

---

## 3.2 引理 A:噪声必须逐 irrep 各向同性

### 先建立两个子引理(后面反复用)

---

#### 子引理 A0:唯一的旋转不变矢量是 $\vec 0$

**命题**:若 $\vec\mu\in\mathbb R^3$ 满足 $R\vec\mu=\vec\mu$ 对**所有** $R\in SO(3)$ 成立,则 $\vec\mu=\vec 0$。

**证明**:反设 $\vec\mu\neq\vec 0$。取一个垂直于 $\vec\mu$ 的轴 $\vec n$($\vec n\perp\vec\mu$,$\|\vec n\|=1$),令 $R$ = 绕 $\vec n$ 转 $180°$。

绕 $\vec n$ 转 $180°$ 会把所有垂直于 $\vec n$ 的分量反号。$\vec\mu\perp\vec n$,所以 $R\vec\mu=-\vec\mu$。

但假设说 $R\vec\mu=\vec\mu$,于是 $\vec\mu=-\vec\mu$ ⟹ $2\vec\mu=\vec 0$ ⟹ $\vec\mu=\vec 0$,矛盾。∎

> 💡 **直觉**:一个非零矢量必然指向某个方向。而"指向某个方向"这件事本身就不可能在所有旋转下保持不变 —— 总有个旋转把它转走。**只有零矢量没有方向。**

---

#### 子引理 A0′:唯一的旋转不变对称矩阵是 $\sigma^2 I$

**命题**:若对称矩阵 $\Sigma\in\mathbb R^{3\times3}$ 满足 $R\Sigma R^\top=\Sigma$ 对所有 $R\in SO(3)$,则 $\Sigma=\sigma^2 I_3$。

**证明**:$\Sigma$ 对称 ⟹ 可正交对角化,$\Sigma=\sum_k\lambda_k\vec e_k\vec e_k^\top$。

条件 $R\Sigma R^\top=\Sigma$ 说明:**每个特征子空间在所有旋转下不动**(旋转把特征值 $\lambda$ 的特征向量映到特征值 $\lambda$ 的特征向量)。

但 $\mathbb R^3$ 作为 $SO(3)$ 的表示是**不可约的**(§0.3)—— 它的旋转不变子空间只有 $\{0\}$ 和 $\mathbb R^3$ 本身。

⟹ 只能有**一个**特征子空间,且等于整个 $\mathbb R^3$
⟹ 三个特征值全相等 $=\sigma^2$
⟹ $\Sigma=\sigma^2 I_3$ ∎

> 🔑 **注意这里"不可约"是怎么被用上的** —— 这就是 §0.3 那段话的第一次兑现。
> **如果 $\mathbb R^3$ 可约,这个结论就不成立**;那样就会存在各向异性但旋转不变的协方差,引理 A 也就没了。

---

### 引理 A 正式陈述与证明

**设定**。等变编码器 $\Psi$ 输出逐原子特征,满足:
$$s_i(RC)=s_i(C),\qquad \vec v_i(RC)=R\,\vec v_i(C)$$

加瓶颈:
$$\tilde{\vec v}_i \;=\; \lambda_i\,\vec v_i \;+\; (1-\lambda_i)\,\vec\epsilon_i,\qquad \vec\epsilon_i\sim p_\epsilon$$

**⚠️ 关键的定义问题**:$\tilde{\vec v}_i$ 现在是**随机变量**(因为 $\vec\epsilon$ 随机)。所以"等变"必须理解为**分布意义下等变**:

$$\boxed{\ \tilde{\vec v}_i(RC)\ \overset{d}{=}\ R\,\tilde{\vec v}_i(C)\ }$$

> **为什么必须是"分布意义"而不是"逐样本"?**
> 逐样本不可能成立 —— 两边的噪声是独立采的,永远不会逐点相等。
> **为什么"分布意义"就够?**
> 因为下游要出一个不变的打分。如果 $\tilde{\vec v}$ 分布等变,打分的分布就是旋转不变的 ⟹ **模型的预测(在分布上)不依赖你把分子摆成什么朝向**。这正是我们要的。
> **如果只有"期望意义下等变"呢?** 不够。那样单个样本会破坏旋转不变性 → 你把分子转一下,模型给的答案就变了。**这是 bug。**

**证明**。先固定 $\lambda_i$(它的等变性归引理 B 管)。

**左边**:$\tilde{\vec v}_i(RC)=\lambda_i\,\vec v_i(RC)+(1-\lambda_i)\vec\epsilon'$
其中 $\vec\epsilon'\sim p_\epsilon$ 是**新采的一个样本** —— 噪声不知道 $R$ 的存在。
由等变性 $\vec v_i(RC)=R\vec v_i(C)$:
$$\text{LHS}=\lambda_i R\vec v_i(C)+(1-\lambda_i)\vec\epsilon'$$

**右边**:
$$\text{RHS}=R\big[\lambda_i\vec v_i(C)+(1-\lambda_i)\vec\epsilon\big]=\lambda_i R\vec v_i(C)+(1-\lambda_i)R\vec\epsilon$$

两边共有 $\lambda_i R\vec v_i(C)$ 这一项。要求分布相等 ⟹ 剩下的部分分布相等:

$$(1-\lambda_i)\vec\epsilon'\ \overset{d}{=}\ (1-\lambda_i)R\vec\epsilon$$

对 $\lambda_i\neq1$:
$$\vec\epsilon'\ \overset{d}{=}\ R\vec\epsilon$$

而 $\vec\epsilon'$ 和 $\vec\epsilon$ 都是从 $p_\epsilon$ 采的 ⟹ $\vec\epsilon'\overset{d}{=}\vec\epsilon$。代入:

$$\boxed{\ \vec\epsilon\ \overset{d}{=}\ R\vec\epsilon\qquad\forall R\in SO(3)\ }$$

**⟹ $p_\epsilon$ 必须是旋转不变的分布,即各向同性。** ∎

### 推到高斯

$p_\epsilon=\mathcal N(\vec\mu,\Sigma)$。则 $R\vec\epsilon\sim\mathcal N(R\vec\mu,\ R\Sigma R^\top)$。要求对所有 $R$ 等于 $\mathcal N(\vec\mu,\Sigma)$:

- $R\vec\mu=\vec\mu\ \forall R$ $\overset{\text{子引理 A0}}{\Longrightarrow}$ $\vec\mu=\vec 0$
- $R\Sigma R^\top=\Sigma\ \forall R$ $\overset{\text{子引理 A0}'}{\Longrightarrow}$ $\Sigma=\sigma^2 I_3$

$$\boxed{\ \vec\epsilon\sim\mathcal N(0,\sigma^2 I_3)\ }$$

### 推到任意 type-$l$

$\epsilon^{(l)}\in\mathbb R^{2l+1}$,旋转下 $\to D^{(l)}(R)\epsilon^{(l)}$。同样的论证:

- $D^{(l)}(R)\vec\mu=\vec\mu\ \forall R$。对 $l\geq1$,$D^{(l)}$ 是**非平凡不可约表示** ⟹ 由 **Schur 引理**(§3.6 会详细解释)无非零不变矢量 ⟹ $\vec\mu=0$
- $D^{(l)}(R)\Sigma D^{(l)}(R)^\top=\Sigma\ \forall R$ ⟹ 由 Schur ⟹ $\Sigma=\sigma^2 I_{2l+1}$

$$\boxed{\ \epsilon^{(l)}\sim\mathcal N(0,\sigma^2 I_{2l+1})\quad\text{for }l\geq1 \ }$$

**而对 $l=0$**:$D^{(0)}(R)=1$,上面两个约束都是恒等式 ⟹ **无约束** ⟹ $\epsilon^{(0)}\sim\mathcal N(\mu,\sigma^2)$,$\mu$ **任意**。

> ### 🔑 **这个不对称是整个 EGIB 的支点:**
> ### **type-0 的噪声先验是自由的;type-$\geq1$ 的噪声先验被强制成零均值各向同性。**
> ### **VGIB 只活在 type-0 —— 所以它从来没有撞上这个约束。**

---

## 3.3 🔴 VGIB 到底做了什么,以及它上 3D 会在哪里断

> **先纠错**:v2 里我说"VGIB 的非零均值先验在等变网络里非法"。**这句话是错的,我说过头了。** 重推之后:如果 $\vec\mu$ 是从 $C$ **等变地**算出来的,那个先验其实是**合法**的。
> 下面是重推之后的版本 —— 断点在别处,**而且更硬**。

### 3.3.1 VGIB 逐行拆解

**目标**(GIB):$\min_{G_{sub}} -I(G_{sub};Y)+\beta\,I(G_{sub};G)$

**痛点**:$I(G_{sub};G)$ 要用 MINE 估,双层优化,慢且不稳(GIB 训练时甚至估出过负的互信息)。

**VGIB 的招:用"注入了多少噪声"来代理"压缩了多少"。**

**Step 1 — 逐节点噪声注入**:
$$p_i=\mathrm{Sigmoid}(\mathrm{MLP}(h_i)),\qquad z_i=\lambda_i h_i+(1-\lambda_i)\epsilon,\qquad \lambda_i\sim\mathrm{Bernoulli}(p_i)$$
- $p_i=1$ → $h_i$ 无损通过
- $p_i=0$ → $z_i$ 只剩噪声
- Gumbel-sigmoid 松弛保证可微

**Step 2 — 噪声先验的选择(VGIB 的核心技术贡献)**:
$$\epsilon\sim\mathcal N(\mu_h,\ \sigma_h^2),\qquad \mu_h=\frac1m\sum_{j=1}^m h_j,\qquad \sigma_h^2=\frac1m\sum_{j=1}^m(h_j-\mu_h)^2$$

**注意:$\mu_h,\sigma_h$ 是在这个图的节点上求的统计量。** 语义:"$\lambda_i=0$ ⟹ 节点 $i$ 变成本分子的一个平均节点"。

**Step 3 — 为什么这个先验换来了闭式界**:

sum readout:$z=\sum_j z_j=\sum_j\lambda_j h_j+\sum_j(1-\lambda_j)\epsilon_j$

给定 $\{\lambda_j\},\{h_j\}$,因为高斯之和还是高斯:
$$p_\phi(z\mid G)=\mathcal N\Big(\underbrace{m\mu_h+\textstyle\sum_j\lambda_j(h_j-\mu_h)}_{\text{均值}},\ \underbrace{\textstyle\sum_j(1-\lambda_j)^2\,\sigma_h^2}_{\text{方差}}\Big)$$

"全扰动"态($\lambda_j\equiv0$):
$$q(z)=\mathcal N(m\mu_h,\ m\sigma_h^2)$$

一维高斯的 KL 有闭式:$KL(\mathcal N(\mu_1,\sigma_1^2)\|\mathcal N(\mu_2,\sigma_2^2))=\log\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12$

代入 $A:=\sum_j(1-\lambda_j)^2$,$B:=\frac{\sum_j\lambda_j(h_j-\mu_h)}{\sigma_h}$:

$$KL=\tfrac12\log\tfrac{m\sigma_h^2}{A\sigma_h^2}+\tfrac{A\sigma_h^2+B^2\sigma_h^2}{2m\sigma_h^2}-\tfrac12 = \underbrace{-\tfrac12\log A+\tfrac{1}{2m}A+\tfrac{1}{2m}B^2}_{\textbf{VGIB Prop 4.1}}+\underbrace{\tfrac12\log m-\tfrac12}_{\text{常数}}$$

> **看清楚 VGIB 的技术贡献是什么:$\sigma_h$ 在分子分母上约掉了。**
> **它定制那个先验,唯一的目的就是让 $q(z)$ 是一个参数已知的高斯,从而 KL 有闭式、可以用梯度法优化 —— 而不是像 GIB 那样去 MINE 估互信息。**

### 3.3.2 断点一(技术):方差的提升破坏等变

把 VGIB 搬到 type-1:$\sigma_h^2=\frac1m\sum_j(h_j-\mu_h)^2$ 里的**平方**,对矢量是什么意思?

| 提升方式 | 结果 | 合法? |
|---|---|---|
| **逐分量平方** $(\vec v_j-\vec\mu)\odot(\vec v_j-\vec\mu)$ | 得到一个"逐分量方差"的对角 $\Sigma=\mathrm{diag}(\sigma_x^2,\sigma_y^2,\sigma_z^2)$ | ❌ **非法**。这个 $\Sigma$ 在一个固定参考系下对角,但 $R\Sigma R^\top\neq\Sigma$ —— **违反子引理 A0′** |
| **外积**(真·经验协方差)$\frac1m\sum_j(\vec v_j-\vec\mu)(\vec v_j-\vec\mu)^\top$ | 得到一个一般的 $3\times3$ 对称阵 | ❌ **非法**。等变了(它是 `0e`⊕`2e`),但它**各向异性** ⟹ **违反引理 A** |
| **模长平方坍缩** $\sigma^2=\frac{1}{3m}\sum_j\|\vec v_j-\vec\mu\|^2$ | 各向同性 $\sigma^2 I_3$ | ✅ **唯一合法的** |

> **VGIB 的"逐维方差"在 3D 里有两个自然的提升,两个都非法。只有一个特定的各向同性坍缩活下来。**

### 3.3.3 🔴 断点二(语义):**这个才是致命的**

先把 v2 的错误纠正掉:

<details><summary><b>为什么 v2 的"非零均值非法"是错的</b>(展开看)</summary>

引理 A 的证明里我假设了 $\vec\epsilon$ 的分布是**固定的**(不依赖 $C$)。如果它依赖 $C$ 呢?

重推:$\vec\epsilon_i\sim p_\epsilon(\cdot\mid C)$。等变要求:
$$p_\epsilon(\cdot\mid RC)\;=\;R_*\,p_\epsilon(\cdot\mid C)\qquad(\text{推前测度})$$

如果 $p_\epsilon(\cdot|C)=\mathcal N(\vec\mu(C),\sigma^2(C)I)$,其中 $\vec\mu$ 是 type-1 等变、$\sigma$ 不变,那么:
$$p_\epsilon(\cdot|RC)=\mathcal N(R\vec\mu(C),\sigma^2 I)=R_*\mathcal N(\vec\mu(C),\sigma^2 I)\ \checkmark$$

**所以 VGIB 的 $\vec\mu_v=\frac1m\sum_j\vec v_j$(它是等变的)做噪声均值,是合法的。v2 那句话作废。**
</details>

**真正的断点:VGIB 的"无信息态"和我们需要的"无信息态"是两个完全不同的期望。**

$$\text{VGIB 的:}\quad \mathbb E_{\,j\in V}\big[h_j\big]\qquad\longleftarrow\ \textbf{在图的节点上求平均(空间平均)}$$

$$\text{我们要的:}\quad \mathbb E_{\,C\sim p(C|G)}\big[h_i(C)\big]\qquad\longleftarrow\ \textbf{在构象系综上求平均(系综平均)}$$

**这两个东西毫无关系。**

**为什么 VGIB 只能用空间平均**:在它的任务里,一个图就是一个对象,**根本没有"系综"**。除了在节点上平均,它没有别的"平均"可用。

**为什么在我们的任务里空间平均是错的**:

> $\vec\mu_v(C)=\frac1m\sum_j\vec v_j(C)$ 是**这个构象自己的**全局几何量 —— 在很多等变网络里它大致就是**分子偶极的方向**。
> **它本身是强构象依赖的!**
>
> 于是 $\lambda_i=0$("关掉原子 $i$")的实际效果是:**把原子 $i$ 的几何特征换成一个携带全局构象信息的矢量。**
>
> ## **一个被"关掉"的节点,仍然在通过噪声的均值泄漏构象信息。**
> ## **这和瓶颈的目的完全相反。**

**而正确的"无信息态"是什么?** 由**引理 C**(下面证):系综平均 $\mathbb E_{C|G}[\text{type-}l]$ 对 $l\geq1$ **恒等于零**。

$$\boxed{\ \text{几何通道的"无信息态"是 }\vec 0\text{ + 各向同性噪声,不是分子的空间平均 }\vec\mu_v\ }$$

> ### **总结:VGIB 的噪声先验回答的是错误的问题。**
> ### **它问"这个原子像不像本分子的平均原子";我们要问的是"这个原子的几何是不是就是 2D 预测的那个"。**
> ### **在 VGIB 的任务里这两个问题重合(因为没有系综);在我们的任务里它们彻底分家。**
> **而 CGIB 直接照搬了 VGIB 的噪声注入 —— 所以同样的断点。**

### 3.3.4 顺带:VGIB 自己的界有个洞

变分上界 $I(T;X)\le\mathbb E_X[KL(p(T|X)\|q(T))]$ 要求 $q(T)$ 是 $X$-**无关**的边缘近似。

但 VGIB 把 $q(z)=\mathcal N(m\mu_h,m\sigma_h^2)$ —— 而 $\mu_h,\sigma_h$ **依赖于 $G$**!

⟹ 严格说,$\mathbb E_G[KL(p(\cdot|G)\|q_G(\cdot))]$ **不是** $I(z;G)$ 的上界,它更像"平均偏离全扰动态的程度"。

> 这一条可以放 related work 一句带过,不要拿它当主要论据(显得抠字眼)。**但它顺带说明了为什么白化之后的版本更干净**:白化后 $q=\mathcal N(0,I)$ 是**真正的分子无关先验**,界是真的界。

### 3.3.5 推论 A1:等变性把 VGIB 费劲换来的东西白送了

白化之后($\mu=0,\sigma=1$),$q(z)=\mathcal N(0,I)$ —— **标准 VIB 先验,分子无关**。界的形式:

**type-0**:$A=\sum_j(1-\lambda_j)^2$,$B=\sum_j\lambda_j r_j$

$$\mathcal L_{MI}^{(0)}=-\tfrac12\log A+\tfrac{1}{2m}A+\tfrac{1}{2m}B^2$$

**type-$l$**($\vec z^{(l)}=\sum_j\tilde{\vec v}^{(l)}_j\in\mathbb R^{2l+1}$,$q(\vec z)=\mathcal N(0,m\sigma^2 I_{2l+1})$,$p(\vec z|C)=\mathcal N(\vec B^{(l)},A^{(l)}\sigma^2 I_{2l+1})$):

$$\boxed{\ \mathcal L_{MI}^{(l)}=-\tfrac{2l+1}{2}\log A^{(l)}+\tfrac{2l+1}{2m}A^{(l)}+\tfrac{\|\vec B^{(l)}\|^2}{2m}\ }$$

其中 $A^{(l)}=\sum_j(1-\lambda_j^{(l)})^2$,$\vec B^{(l)}=\sum_j\lambda_j^{(l)}\hat{\vec v}_j^{(l)}$(白化后)。

**$2l+1$ 就是 irrep 维数** —— $l=0$ 时退化成 VGIB 那个式子($2\cdot0+1=1$)✓

> **✅ 损失本身的等变性检查(这条必须验)**:
> $\|\vec B^{(l)}\|^2$ 在旋转下 $\to\|D^{(l)}(R)\vec B\|^2=\|\vec B\|^2$(因为 $D^{(l)}$ 正交,§0.2)
> ⟹ **$\mathcal L_{MI}^{(l)}$ 是不变量** ⟹ 训练是良定的 ✓
> 如果这一条不成立,损失会依赖分子的摆放,训练直接废。

> ## **VGIB 全篇的技术贡献是"定制噪声先验换来可解上界"。**
> ## **在等变设定下,这个先验是等变性(引理 A)+ 白化(引理 C)白送的。**

---

## 3.4 引理 B:门必须是不变量的标量函数

### 陈述与证明

**命题**:设 $\tilde{\vec v}_i=\lambda_i(C)\cdot\vec v_i(C)+\dots$。若要 $\tilde{\vec v}_i$ 是 type-1 等变,则 $\lambda_i$ 必须是**不变量**。

**证明**(先不管噪声项):

$$\text{LHS}:\quad \tilde{\vec v}_i(RC)=\lambda_i(RC)\cdot\vec v_i(RC)=\lambda_i(RC)\cdot R\vec v_i(C)$$
$$\text{RHS}:\quad R\,\tilde{\vec v}_i(C)=R\big[\lambda_i(C)\vec v_i(C)\big]=\lambda_i(C)\cdot R\vec v_i(C)$$

(第二步用了:$\lambda$ 是标量,标量和矩阵交换)

两边相等,且 $\vec v_i(C)\neq\vec 0$:

$$\boxed{\ \lambda_i(RC)=\lambda_i(C)\quad\Longrightarrow\quad \lambda_i\ \textbf{必须不变}\ }$$ ∎

### 推论:2D 只能当门,不能当特征

现在问:一个 2D 图特征 $h^{2D}$ 能怎么进入等变网络?

**先确认 $h^{2D}$ 的类型**:拓扑没有朝向 —— SMILES 里没有"哪个方向"这回事。所以 $h^{2D}(RC)=h^{2D}(C)$,**它天然是 type-0(`0e`)**。

| 想干的事 | 合法? | 为什么 |
|---|---|---|
| $s_i \mathrel{+}= W h^{2D}$(加到 type-0) | ✅ | 标量加标量。**FACET 干的就是这个** |
| $\vec v_i \mathrel{+}= h^{2D}\cdot\vec 1$(broadcast 加到 type-1) | ❌ | 见下 |
| $\vec v_i \mathrel{*}= \lambda(h^{2D})$(乘到 type-1) | ✅ | 标量 × 矢量,引理 B |

**"broadcast 加"为什么非法 —— 完整论证**:

想做 $\vec v_i + h\cdot\vec b$,其中 $\vec b$ 是某个固定向量(比如 $\vec 1=(1,1,1)$)。等变要求:

$$R(\vec v_i + h\vec b)\;\overset{!}{=}\;R\vec v_i + h\vec b$$
$$\Longleftrightarrow\quad R\vec v_i + hR\vec b\;=\;R\vec v_i + h\vec b$$
$$\Longleftrightarrow\quad R\vec b=\vec b\qquad\forall R$$
$$\overset{\text{子引理 A0}}{\Longrightarrow}\quad \vec b=\vec 0$$

> ### 🔑 **在 type-$l\geq1$ 通道上,唯一等变的"加法"就是加 $\vec 0$。**
> ### **也就是说:根本加不了。**
> ### **⟹ 2D 想碰几何通道,只能乘。门不是设计选择,是唯一出路。**

### 这句话把 FACET 的处境彻底改写了

FACET:$H_{comb}=\widetilde W_{2D}H_{2D}+\widetilde W_{3D}H_{3D}+\widetilde W_{GT}H_{GT}$ —— 纯加法。

> **FACET 的加性融合不是"配错了权重"。**
> **它是 SchNet(type-0-only 骨架)的产物 —— 当你只有标量通道时,加法是唯一能做的事。**
> **一旦换成等变骨架,几何通道上加法根本不是选项。**

**而在我们的任务里 FACET 的 2D 分支是死的**:6 个候选共享 $G$ ⟹ $\widetilde W_{2D}H_{2D}$ 是**逐字面的常数**。它唯一的 2D→3D 耦合 $A(G)_{ij}=1-\cos(\tilde h_i^{2D},\tilde h_j^{2D})$ 也是纯 2D 算的,对 6 个候选**完全相同** —— 它是**先验**,不是**判别器**:它只会说"这两个原子在 2D 上像不像",不会说"这个原子的 3D 位置**超出了 2D 的预期**"。

> **这正是你说的"对等变网络做增强":拓扑尺度告诉你每个原子有多少几何自由度 → 这个标量以唯一合法的方式(乘法门)注入等变网络的几何通道。**

---

## 3.5 引理 C:Schur —— $l\geq1$ 的系综均值恒为零

### 先讲 Schur 引理(通俗版)

> **Schur 引理(我们要用的那一半)**:设 $V$ 是群 $G$ 的**不可约**表示,$\rho$ 是表示映射。若 $v\in V$ 满足 $\rho(g)v=v$ 对所有 $g\in G$,则要么 $V$ 是平凡表示,要么 $v=0$。

**为什么**:考虑 $\mathrm{span}(v)$。因为 $\rho(g)v=v$,这个一维子空间在所有 $g$ 下不动 ⟹ 它是**不变子空间**。但不可约说不变子空间只有 $\{0\}$ 和 $V$。所以要么 $\mathrm{span}(v)=\{0\}$(即 $v=0$),要么 $\mathrm{span}(v)=V$(即 $\dim V=1$ 且表示平凡)。∎

**对 $SO(3)$**:$l=0$ 是平凡表示($D^{(0)}=1$);$l\geq1$ 都是非平凡不可约 ⟹ **无非零不变矢量**。

> 💡 **子引理 A0 就是 Schur 在 $l=1$ 的特例。** 我上面给了一个初等证明(绕垂直轴转 $180°$),Schur 是它的一般化。

### 引理 C 陈述与证明

**前提**:$p(C\mid G)$ 在全局旋转下不变,即 $C\sim p(\cdot|G)\Rightarrow RC\sim p(\cdot|G)$。

> **这个前提成立吗?** 成立。构象分布不偏好朝向 —— 玻尔兹曼分布 $\propto e^{-E/kT}$,而 $E(RC)=E(C)$。**物理上必然。**
> ⚠️ **但数据上可能不成立!** 见 §3.9.2 的实现陷阱 —— 这是理论落地时最容易踩的坑。

**证明**:

$$\mathbb E_{C\sim p(\cdot|G)}\big[\vec v_i(C)\big] \;\overset{(1)}{=}\; \mathbb E_{C\sim p(\cdot|G)}\big[\vec v_i(RC)\big] \;\overset{(2)}{=}\; \mathbb E\big[R\,\vec v_i(C)\big] \;\overset{(3)}{=}\; R\,\mathbb E\big[\vec v_i(C)\big]$$

- (1):因为 $RC\overset{d}{=}C$,换元不改变期望
- (2):等变性
- (3):$R$ 是常数矩阵,提出期望

所以 $\vec\mu:=\mathbb E[\vec v_i]$ 满足 $\vec\mu=R\vec\mu$ 对**所有** $R$ ⟹ 由子引理 A0 ⟹ $\vec\mu=\vec 0$。∎

**推广到 type-$l$**:同样得 $\vec\mu^{(l)}=D^{(l)}(R)\vec\mu^{(l)}\ \forall R$ ⟹ 由 Schur ⟹ $\vec\mu^{(l)}=0$ 对 $l\geq1$。$l=0$ 无约束。∎

### 推论 1:白化的形式被 irrep **强制**分岔

| irrep | 系综均值 $\mu^G$ | 白化形式 |
|---|---|---|
| **type-0** | $\mu_i^{(0,c)}\neq0$ —— **这就是那个不变量的"2D 预测值"** | **减均值 + 除标准差** |
| **type-$l\geq1$** | **恒为 0**(引理 C) | **只除尺度,无中心化**:$\vec v/\sigma_i^{(l,c)}$ |

**这不是设计,是被逼出来的。**

其中
$$\sigma_i^{(l,c)}=\sqrt{\frac{1}{(2l+1)K}\sum_{k=1}^{K}\big\|\vec v_i^{(l,c)}(C_k)\big\|^2}$$
—— 注意是**模长平方求和再除以 $(2l+1)K$**,不是逐分量方差(§3.3.2)。

### 推论 2:FACET 的 barycenter 在几何通道上根本不存在

FACET 的核心技术贡献是潜空间 FGW barycenter:
$$\bar H_{GT}=\mathbb E\big[\{T_\theta(H_i)\}_{i=1}^K\big]$$
—— **同一分子 $K$ 个构象嵌入的均值** —— 也就是**系综均值**。

> ### **由引理 C,它在所有 type-$l\geq1$ 通道上恒等于零。**
> ### **FACET 之所以从没撞上这件事,是因为 SchNet 只有 type-0 —— 它的 barycenter 恰好活在唯一一个它非零的地方。**

**这比 v2 那句"我们反转 FACET"硬得多**:不是"我们把它减掉",是**"它在几何上根本不存在"**。

---

## 3.6 组件:2D 条件白化(降级,但承重)

白化"充其量是 IB 的一个组件" —— **接受**。但它是**承重组件**:

$$\text{白化}\;\Longrightarrow\;\text{type-}l\geq1\text{ 均值归零}\;\Longrightarrow\;\mathcal N(0,\sigma^2I)\text{ 先验既合法(引理A)又语义正确(引理C)}$$

> **白化正是让 VGIB 那套机器在 3D 里能用的东西 —— 但前提是把它的噪声先验换掉(§3.3.3)。**

**它同时是预条件子**:$\psi(C_k)=u+v_k$,$\|u\|\gg\|v_k\|$。L2 归一化后
$$\hat\psi_k\approx\hat u+\frac{v_k^\perp}{\|u\|}$$
判别信号被**除以 $\|u\|$** ⟹ 6 个 cosine 全挤在球面一个极小的帽子里,logit 差在小数点后第三位。白化把条件数从 $\|u\|/\|v\|$ 拉回 $1$。**这个改善可以直接画出来**(§7-D1)。

$\Sigma_G$ 的特征谱 = 构象自由度谱(显著特征值数 ≈ 可旋转键数),top-$r$ 截断 = 投影到构象子空间。

⚠️ 2D 完全决定的方向上 $\sigma\to0$,盲目白化**放大数值噪声** → 必须 $(\Sigma+\epsilon I)^{-1/2}$ 或 top-$r$。**这个陷阱恰好由门治好**($\sigma\to0\Rightarrow p\to0\Rightarrow$ 关掉)。

$\mu_G,\sigma_G$ 两版做消融:**经验版**(候选集统计,transductive,免费)/ **学习版**($f_\mu(G),f_\sigma(G)$,inductive,$K=1$ 也能用)。

---

## 3.7 门的完整规格

> **v2 的错误**:我写 $T_i=\lambda_i r_i+(1-\lambda_i)\epsilon_i$,$i$ 跑什么没说、MLP 吃什么没说、网络等不等变没说。
> 结果:如果 $h_i$ 是不变标量,那整个东西**只是换了噪声先验的 VGIB**,和 3D 一点关系没有。你骂得对。

### 门变量

$$\lambda_i^{(l,c)}\sim\mathrm{Bernoulli}\big(p_i^{(l,c)}\big),\qquad i\in V,\ \ l\in\{0,1,[2]\},\ \ c\in[C_l]$$

### 门输入(**全部必须不变** —— 引理 B)

$$
p_i^{(l,c)}=\sigma\Big(\mathrm{MLP}^{(l)}\big[\;
\underbrace{h_i^{\mathrm{2D}}}_{\texttt{0e}\ \text{原子级拓扑}}\;\big\|\;
\underbrace{h_{f(i)}^{\mathrm{frag}}}_{\texttt{0e}\ \text{片段级拓扑}\ \leftarrow\ \textbf{II 的接口}}\;\big\|\;
\underbrace{\log\sigma_i^{(l,c)}}_{\texttt{0e}\ \text{2D 条件方差}}\;\big\|\;
\underbrace{\hat s_i}_{\texttt{0e}}\;\big\|\;
\underbrace{\|\hat{\vec v}_i^{(c)}\|}_{\texttt{0e}\ \text{不变模长}}\;\big]\Big)
$$

**逐项验类型**:

| 输入 | 类型 | 为什么不变 |
|---|---|---|
| $h_i^{2D}$ | `0e` | 拓扑没有朝向 |
| $h_{f(i)}^{\mathrm{frag}}$ | `0e` | 同上 |
| $\log\sigma_i^{(l,c)}$ | `0e` | 由模长平方算出(§3.5 推论 1) |
| $\hat s_i$ | `0e` | type-0 特征 |
| $\|\hat{\vec v}_i^{(c)}\|$ | `0e` | $\|D^{(l)}(R)\vec v\|=\|\vec v\|$ |

⟹ 输出 $p_i^{(l,c)}$ **是标量** ⟹ 门控保等变 ✓

### 门控操作

$$\tilde s_i^{(c)}=\lambda_i^{(0,c)}\cdot\underbrace{\frac{s_i^{(c)}-\mu_i^{(0,c)}}{\sigma_i^{(0,c)}}}_{\text{减均值 + 除标准差}}+\big(1-\lambda_i^{(0,c)}\big)\,\epsilon,\qquad \epsilon\sim\mathcal N(0,1)$$

$$\tilde{\vec v}_i^{(c)}=\lambda_i^{(1,c)}\cdot\underbrace{\frac{\vec v_i^{(c)}}{\sigma_i^{(1,c)}}}_{\textbf{只除,不减!}}+\big(1-\lambda_i^{(1,c)}\big)\,\vec\epsilon,\qquad \vec\epsilon\sim\mathcal N\!\big(0,\tfrac13 I_3\big)$$

> **type-1 没有减均值 —— 引理 C 强制的。这不是偷懒,是定理。**

Gumbel-sigmoid 松弛(沿用 VGIB):
$$\lambda=\mathrm{Sigmoid}\Big(\tfrac1t\big[\log\tfrac{p}{1-p}+\log\tfrac{u}{1-u}\big]\Big),\qquad u\sim\mathrm{Uniform}(0,1)$$

### 🔴 符号钉死

$$\boxed{\ \text{2D 推得越准}\ \big(\sigma_i^{(l,c)}\to0\big)\ \Longrightarrow\ p_i^{(l,c)}\to0\ \Longrightarrow\ \textbf{压得越狠}\ }$$

**为什么**:自由度对 $I(T;C|G)$ 有贡献 **当且仅当它不被 $G$ 决定**。

| 自由度 | 2D 能否推出 | 载不载构象信息 | 该压吗 |
|---|---|---|---|
| 苯环内 C–C 键长 | **完全能**(平面 + 标准键长键角) | 不载 | **重压** |
| 环内二面角 | 能(理想化的环是刚性的) | 不载 | 重压 —— **但环褶皱会让模型学着留一点**(§4.1) |
| 侧链主链二面角 | **推不出** | **全部在这** | **保留** |
| 末端甲基旋转 | 推不出,但谱不敏感 | 载但无用 | 由预测项自己去压 |

> ⚠️ **你上一轮那个例子("从 2D 推断某原子 3D 位置很重要 → 少压")按字面读符号是反的。**
> "重要" = **推得准** ⟹ 冗余 ⟹ **该压**
> "重要" = **任务相关** ⟹ 那属于 $-I(T;Y)$ 预测项,**不属于** $I(T;G)$ 压缩项
> **这两项都在目标里,放错会训出完全相反的门。这是动手前必须拍板的第一件事。**

### 门在候选集内共享 —— 特性,不是 bug

$p_i^{(l,c)}$ 只依赖 $G$ 侧的量和候选集统计 ⟹ 6 个候选**相同** ⟹ 不直接提供判别信息,只**分配容量**。

> **EGIB 改的是 learnability,不是 identifiability。**(§6.1)

---

## 3.8 对照总表

| | VGIB | CGIB | FACET | **EGIB** |
|---|---|---|---|---|
| 骨架 | 2D GNN | 2D GNN | **SchNet**(`0e` only) | **PaiNN/NequIP**(`0e+1o[+2e]`) |
| 瓶颈变量 | 子图(丢节点) | 子图 given $G^2$ | 无 | **irrep 通道** |
| 门的维度 | $\lambda_i$(原子) | $\lambda_i$(原子) | — | $\lambda_i^{(l,c)}$(**原子×irrep×通道**) |
| 噪声先验 | $\mathcal N(\mu_h,\sigma_h^2)$,**空间平均**,定制 | 同 VGIB | — | $\mathcal N(0,\sigma^2I_{2l+1})$,**引理 A 强制** |
| "无信息态" | 本分子的平均节点 | 同 | — | **2D 预测值**(= 0,引理 C) |
| 2D 的角色 | — | $G^2$:**max** $I(\cdot;G^2)$ | **加法项**(常数→死) | **乘法门**(引理 B:唯一出路) |
| 界怎么来 | 定制先验换来 | 同 | — | **等变性 + 白化白送** |

---

## 3.9 🔴 我们的网络如何逐层保证等变性

### 3.9.1 完整前向 + 逐层类型标注

以 **PaiNN** 为骨架。下面每一行都标了 irrep 类型和合法性依据。

```python
# ═══════════════════════════════════════════════════════════════
# Step 0. 输入
# ═══════════════════════════════════════════════════════════════
r[i]        : (N,3)      1o    # 原子坐标      → 旋转下 R·r
z[i]        : (N,)       0e    # 原子序数      → 不变
G           : 2D 图            # 拓扑          → 不变(没有朝向)

# ═══════════════════════════════════════════════════════════════
# Step 1. 2D 侧(全部 0e)
# ═══════════════════════════════════════════════════════════════
h2d[i]      = GNN_2D(G)          # (N,d)   0e ✓  拓扑无朝向
hfrag[f]    = GNN_frag(G_frag)   # (P,d)   0e ✓  同上

# ═══════════════════════════════════════════════════════════════
# Step 2. 等变消息传递(PaiNN)
# ═══════════════════════════════════════════════════════════════
s[i]        : (N,F)      0e     # 标量特征
v[i]        : (N,3,F)    1o     # 矢量特征

for layer in range(L):
    d_ij  = norm(r[j] - r[i])          # 0e ✓  ||R·r|| = ||r||
    rhat  = (r[j]-r[i]) / d_ij         # 1o ✓  分子等变/分母不变
    W     = RBF(d_ij) * cutoff(d_ij)   # 0e ✓  只依赖距离

    # --- 消息 ---
    ds[i] += Σ_j  phi_s(s[j]) * W_s              # 0e ✓ 标量×标量
    dv[i] += Σ_j (  v[j]  * (phi_vv(s[j])*W_vv)  # 1o ✓ 1o × 0e = 1o
                  + rhat  * (phi_vs(s[j])*W_vs)) # 1o ✓ 1o × 0e = 1o

    # --- 更新(PaiNN 的 gated 更新)---
    a, b  = split(U @ v[i], V @ v[i])   # 1o ✓ 通道混合(不碰几何维)
    s[i]  = MLP([s[i], ||b||, <a,b>])   # 0e ✓ 模长/点积都是 0e (CG: 1⊗1→0)
    v[i]  = a * MLP_scalar(s[i])        # 1o ✓ 1o × 0e = 1o

# ⚠️ 这里 MLP 只作用在 0e 上,永远不作用在 1o 上 —— 见 §0.7 表 B
```

```python
# ═══════════════════════════════════════════════════════════════
# Step 3. 2D 条件统计  ← 🔴 引理 C 的落地
# ═══════════════════════════════════════════════════════════════
# 输入:同一分子的 K=6 个构象的特征
S = stack([s(C_k) for k in range(K)])   # (K,N,F)     0e
V = stack([v(C_k) for k in range(K)])   # (K,N,3,F)   1o

# --- type-0:减均值 + 除标准差 ---
mu0    = S.mean(dim=0)                            # (N,F)   0e ✓
sigma0 = S.std(dim=0) + eps                       # (N,F)   0e ✓

# --- type-1:🔴 引理 C 强制 mu1 := 0,不要去估它!---
mu1    = 0                                        # ← 定理,不是超参
sigma1 = sqrt( (V**2).sum(dim=2).mean(dim=0) / 3 ) + eps
#              └─ ||v||² 沿几何维求和 ──┘ └ 沿构象平均 ┘ └ 除 (2l+1)=3
#        (N,F)   0e ✓
# ⚠️ 绝对不能写 V.std(dim=0) —— 那是逐分量方差 → 各向异性 → 非法(§3.3.2)

# ═══════════════════════════════════════════════════════════════
# Step 4. 白化
# ═══════════════════════════════════════════════════════════════
s_hat = (s - mu0) / sigma0              # (N,F)    0e ✓  减 + 除
v_hat = v / sigma1[:,None,:]            # (N,3,F)  1o ✓  🔴 只除,不减!
#                └─ broadcast 到几何维:同一个标量乘 3 个分量 → 保等变

# ═══════════════════════════════════════════════════════════════
# Step 5. 门(引理 B:输入必须全不变)
# ═══════════════════════════════════════════════════════════════
gate_in_0 = cat([h2d, hfrag[frag_of], log(sigma0), s_hat],           dim=-1)
gate_in_1 = cat([h2d, hfrag[frag_of], log(sigma1), s_hat,
                 v_hat.norm(dim=1)],                                  dim=-1)
#                └─ ||v|| 是 0e ✓,绝对不能直接把 v_hat 塞进去!

p0 = sigmoid(MLP_0(gate_in_0))          # (N,F)    0e ✓
p1 = sigmoid(MLP_1(gate_in_1))          # (N,F)    0e ✓
lam0 = gumbel_sigmoid(p0, t)            # (N,F)    0e ✓
lam1 = gumbel_sigmoid(p1, t)            # (N,F)    0e ✓

# ═══════════════════════════════════════════════════════════════
# Step 6. 门控 + 各向同性噪声(引理 A)
# ═══════════════════════════════════════════════════════════════
eps0 = randn(N, F)                      # N(0,1)         0e ✓
eps1 = randn(N, 3, F) / sqrt(3)         # N(0, I_3/3)    🔴 各向同性 ✓

s_t = lam0 * s_hat + (1-lam0) * eps0                 # 0e ✓
v_t = lam1[:,None,:] * v_hat + (1-lam1[:,None,:]) * eps1   # 1o ✓
#     └─ 标量 broadcast 到几何维,不是 elementwise 不同的门!

# ⚠️ 如果写成 lam1 shape (N,3,F)(每个几何分量一个门)→ 破坏等变!
#    门必须在几何维上是常数。

# ═══════════════════════════════════════════════════════════════
# Step 7. 不变读出(尽可能晚 —— SEGNN 原则)
# ═══════════════════════════════════════════════════════════════
inv_feats = cat([s_t,                     # 0e
                 v_t.norm(dim=1),         # 0e ✓ 1o → 0e
                 einsum('iac,iad->icd', v_t, v_t)],  # 0e ✓ CG: 1⊗1→0
                dim=-1)
T = pool(inv_feats)                       # 0e ✓ 最终打分,不变
```

### 3.9.2 🔴 实现陷阱:数据里的参考系会让引理 C 失效

**引理 C 的前提是 $p(C|G)$ 旋转不变。物理上必然成立。但你的数据里可能不成立!**

**为什么**:6 个构象很可能是从同一个 embedding 出发生成的(RDKit ETKDG 从同一个距离矩阵嵌入),或者被对齐过。那样它们**共享一个隐含的参考系** ⟹ $\frac1K\sum_k\vec v_i(C_k)\neq\vec 0$。

**而那个非零值是参考系的产物,不是物理。** 如果你老老实实去"估计" $\vec\mu^{(1)}$ 并减掉它,你减掉的是**噪声**,而且引入了对数据生成方式的依赖。

**两个修法(都做,当消融)**:

| 修法 | 做什么 | 评价 |
|---|---|---|
| **A. 直接强制** | `mu1 := 0`,不估 | ✅ **推荐**。理论要求的,零成本,零超参 |
| **B. 随机旋转增广** | 每个 batch 对 $C_k$ 施加**同一个**随机 $R$ | ✅ 好习惯,顺带验证等变性实现对不对 |

> ⚠️ **B 里"同一个 $R$" 很重要**:6 个候选必须转同一个角度,否则你破坏了候选集内部的可比性。

### 3.9.3 🔴 等变性单元测试(随机瓶颈的特殊难点)

```python
def test_equivariance_deterministic(model, C):
    """最终打分必须不变。⚠️ 必须固定 seed,否则噪声不同。"""
    R = random_rotation_matrix()
    torch.manual_seed(0); z1 = model(C @ R.T)
    torch.manual_seed(0); z2 = model(C)
    assert torch.allclose(z1, z2, atol=1e-4), f"max diff {(z1-z2).abs().max()}"

def test_equivariance_distributional(model, C, n=1000):
    """更严格:不固定 seed,比较分布。这才是引理 A 真正要求的。"""
    R = random_rotation_matrix()
    z1 = torch.stack([model(C @ R.T) for _ in range(n)])
    z2 = torch.stack([model(C)       for _ in range(n)])
    # KS 检验 or 比较前两阶矩
    assert abs(z1.mean() - z2.mean()) < 3 * z1.std() / sqrt(n)
    assert abs(z1.std()  - z2.std())  < 0.05 * z1.std()

def test_intermediate_equivariance(model, C):
    """逐层查:哪一层第一个坏掉。debug 时最有用。"""
    R = random_rotation_matrix()
    torch.manual_seed(0); acts1 = model.forward_with_hooks(C @ R.T)
    torch.manual_seed(0); acts2 = model.forward_with_hooks(C)
    for name, (a1, a2) in zip(names, zip(acts1, acts2)):
        if type_of[name] == '0e':
            ok = allclose(a1, a2)
        elif type_of[name] == '1o':
            ok = allclose(a1, a2 @ R.T)     # 等变,不是不变!
        print(f"{name:20s} {type_of[name]}  {'✓' if ok else '✗ ← 从这里坏的'}")
```

> ### ⚠️ **这是随机瓶颈特有的测试难点。**
> ### **普通等变网络是确定性的,固定输入就固定输出,测试很直接。**
> ### **加了噪声之后,"等变"变成了分布性质 —— 必须要么固定 seed,要么统计检验。**
> ### **`test_intermediate_equivariance` 是你 debug 时最会用到的那个:它告诉你等变性在第几层坏的。**

**另外必须验的一条**:$\mathcal L_{MI}^{(l)}$ 本身必须不变(§3.3.5)。

```python
def test_loss_invariance(model, C):
    R = random_rotation_matrix()
    torch.manual_seed(0); L1 = model.mi_loss(C @ R.T)
    torch.manual_seed(0); L2 = model.mi_loss(C)
    assert torch.allclose(L1, L2, atol=1e-5)   # 靠 ||D^(l)(R) B|| = ||B||
```

---
---

# Part 4 · 创新点 II:RHE — 刚体-铰链编码

> **让瓶颈作用在扭转自由度上,而不是原子上。**
> **而刚柔划分必须学,不能假设 —— 这就是它和 I 的有机结合点。**

## 4.1 为什么逐原子门是错的粒度

### 论证一:丁烷 —— 一个具体到不能再具体的例子

正丁烷 $\mathrm{CH_3\text{-}CH_2\text{-}CH_2\text{-}CH_3}$,三个构象:

| 构象 | C1-C2-C3-C4 二面角 |
|---|---|
| anti | $180°$ |
| gauche+ | $+60°$ |
| gauche− | $-60°$ |

**问:哪个原子携带了区分这三者的信息?**

**答:没有任何单个原子。**
- C1 相对 C2 的位置:三个构象里**完全一样**(键长键角固定)
- C4 相对 C3 的位置:**完全一样**
- **差别只在 C1 和 C4 的相对方位** —— 一个四体量

> **问"原子 C1 重不重要"这个问题本身是病态的。C1 只在和 C2,C3,C4 组合起来时才有意义。**

### 论证二:维数 —— 这是 §3.6 的条件数论证在粒度层面的重演

| 量 | 丁烷($N=14$ 含氢) | 一般 |
|---|---|---|
| 全部内自由度 | $3N-6=36$ | $3N-6$,~$10^2$ |
| **构象自由度** | **1**(主链扭转)+ 3(甲基,且谱不敏感) | $m$ = 可旋转键数,~$1$–$10$ |
| 比例 | **~3%** | **~1–10%** |

> ### **构象子空间只占全几何的 1–10%。**
> ### **逐原子门必须从一个 ~100 维空间里找出那个 ~1 维的子空间。**
> ### **显式扭转门直接从那 1 维开始。**

### 论证三:诚实版 —— 逐原子门不是"错",是"错位"

**必须承认**:在等变网络里跑了 $L$ 层消息传递之后,原子 C1 的 $\vec v_{C1}$ **确实**已经聚合了 C2/C3/C4 的信息,所以它**隐式地**编码了那个二面角。

**所以逐原子门不是无效的,是错位和纠缠的**:
- 门要学的是"关掉 C1 的第 $c$ 个 type-1 通道,而那个通道在第 3 层之后恰好编码了那个二面角" —— **间接、纠缠、不可解释**
- 显式扭转门:"关掉扭转 $d$" —— **直接、对齐、可解释**

> ⚠️ **消融必须包含 per-atom 档**,而且**预期它有一定效果但不如 per-torsion**。
> 如果 per-atom 完全没用 → 说明你的等变骨架层数不够(没聚合到四体信息)。
> 如果 per-atom 和 per-torsion 一样好 → **II 的立论塌了**,老实承认。

### 论证四:简正模式是离域的

一个简正模式往往涉及多个原子的协同运动。所以"这个峰对应哪个原子"没有简单答案。

对比你之前做的:

| | 官能团预测(SymSpectra) | **构象判别(本任务)** |
|---|---|---|
| 谱-结构对应 | 近似**局域**(C=O ↔ ~1700 cm⁻¹) | **全局、分布式** |
| 稀疏性假设 | 成立 | **失效** |
| 合适的单元 | 原子/子图 | **扭转** |

> ⚠️ **粒度选错,IB 会挑出一堆看起来合理、但根本不载构象信息的原子 —— 而且它不会报错**,只会让消融表平平无奇。

---

## 4.2 物理基础:构象流形是扭转超环面

**Torsional Diffusion(NeurIPS'22)已经验证了这个洞察**:
- 构象流形 $\cong\mathbb T^m$(扭转超环面,$m$ = 可旋转键数)
- 键长、键角由 RDKit 给定;**只在扭转角上做扩散**
- 效果:比在全 3N 维坐标上扩散**快一个量级**,质量更好

> **他们在 $\mathbb T^m$ 上做生成。我们在 $\mathbb T^m$ 上做信息瓶颈。**
> 这是一个干净、可引、可敬的定位 —— 而且它把"构象信息 = 扭转"这个 claim 的举证责任转移出去了。

## 4.3 🔴 但硬编码刚柔划分是错的 —— 四个反例

Torsional Diffusion 把"局部结构 = RDKit 给定,扭转 = 自由"**硬编码**了。这是它的已知局限,也是我们的入口:

| # | 反例 | 硬编码怎么错 | 谱上的表现 |
|---|---|---|---|
| **1** | **环褶皱(ring puckering)** | 环己烷椅式/船式/扭船式 —— **同一个 2D、同一个"刚性环",几何完全不同**。"环 = 刚性"**直接漏掉整类构象** | 环呼吸模式、CH₂ wagging 显著移动 |
| **2** | **共轭冻结的扭转** | 酰胺键:RDKit `NumRotatableBonds` 默认**排除**它,但它有 cis/trans!共轭双烯:形式可旋转,实际被 π 离域锁死 | 酰胺 I 带位置和强度 |
| **3** | **位阻锁定** | 邻位大基团让形式可旋转的键实际只有 2-3 个离散态 ⟹ **有效自由度 ≪ 名义自由度** | 低频扭转模式频率大幅上移 |
| **4** | **分子内氢键** | 把柔性链锁成**准环** ⟹ 名义柔性,实际刚性。**而且它是 IR 上最强的单一构象指纹**(O-H 伸缩红移几十到几百 cm⁻¹ 并显著展宽) | O-H / N-H 伸缩区 |

> ## **刚柔划分是连续的、分子相关的、且依赖电子结构 —— 它必须被学出来。**
> ## **而 IB 的门恰好就是学这个的机制。**
> ## **这就是 I 和 II 的接缝。硬编码版本是门的先验/初始化,不是终点。**

**⚠️ 反例 1 特别重要,因为它决定了 I 和 II 的分工 —— 见 §4.7。**

---

## 4.4 片段分解:具体怎么做

### 代码骨架

```python
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

mol = Chem.AddHs(Chem.MolFromSmiles(smi))

# ── 1. 找可旋转键 ────────────────────────────────────────────
ROT_SMARTS = '[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]'
#              └ 非三键     └ 非端基  └ 单键、非环
rot_bonds = mol.GetSubstructMatches(Chem.MolFromSmarts(ROT_SMARTS))

# ── 2. 在可旋转键处切开 → 连通分量 = 刚性片段 ────────────────
em = Chem.RWMol(mol)
for (a, b) in rot_bonds:
    em.RemoveBond(a, b)
frags = Chem.GetMolFrags(em.GetMol())      # tuple of atom-index tuples

# ── 3. 合并共享原子的环(稠环/螺环)──────────────────────────
rings = [set(r) for r in Chem.GetSymmSSSR(mol)]
frags = union_find_merge(frags, rings)     # 见下面的坑 1
```

### ⚠️ 三个坑

| # | 坑 | 后果 | 修法 |
|---|---|---|---|
| **1** | **稠环 / 螺环** | SSSR 给出多个环,但它们**共享原子** → 被切成多个片段,而它们其实是**一个刚体** | 用并查集把共享原子的环合并成一个片段 |
| **2** | **酰胺键** | `NumRotatableBonds` 默认排除它 → 你的扭转集合里没有它 → **cis/trans 构象无法区分** | 自定义 SMARTS **把它加回来**,然后**让 IB 的门去发现它是不是真的自由**。← **这正是我们的卖点(反例 2)** |
| **3** | **甲基 / 端基** | C-CH₃ 是可旋转键,但转 $120°$ 是**分子自同构** → 两个"不同"构象其实物理等价 → **标签歧义** | **由 Fourier 基自动解决!见 §4.6.3** ← 🆕 |

---

## 4.5 片段局部坐标系

### 构造

对片段 $f$,按 **2D 正则序**(RDKit `CanonicalRankAtoms`)取三个 anchor 原子 $a_1,a_2,a_3$:

```python
c_f = mean([r[a] for a in f])                 # 中心,1o

u1 = r[a2] - r[a1]                            # 1o
e1 = u1 / norm(u1)                            # 1o

u2 = r[a3] - r[a1]                            # 1o
e2 = u2 - dot(u2, e1) * e1                    # 1o  ← Gram-Schmidt
e2 = e2 / norm(e2)                            # 1o

e3 = cross(e1, e2)                            # 1e  ← 右手系

R_f = stack([e1, e2, e3], dim=-1)             # (3,3) ∈ SO(3),列是基向量
```

### 等变性验证

$C\to RC$ 时 $\vec r_a\to R\vec r_a$:
- $u_1\to Ru_1$ ⟹ $\|u_1\|$ 不变 ⟹ $e_1\to Re_1$ ✓
- $\langle u_2,e_1\rangle\to\langle Ru_2,Re_1\rangle=\langle u_2,e_1\rangle$(点积不变)⟹ $e_2\to Re_2$ ✓
- $e_3=e_1\times e_2\to(Re_1)\times(Re_2)=\det(R)\cdot R(e_1\times e_2)=R e_3$($\det R=+1$)✓

$$\boxed{\ \mathbf R_f\to R\,\mathbf R_f\ }$$

> ### ⚠️ **注意 $\det R=+1$ 那一步 —— 这里有个和你手性工作直接相关的点。**
> 对**反射**($\det R=-1$),叉积会**多出一个负号** ⟹ $\mathbf R_f$ 只是 $SO(3)$-等变,**不是 $O(3)$-等变**。
> **这恰好是你想要的**:它让坐标系**手性敏感** ⟹ 模型能区分对映体。
> 但也意味着模型**不是反射不变的**。如果将来有构象手性/VCD 的需求,这是好事;如果不想要,得改。**明确记下来。**

### ⚠️ 三个退化情形

| 情形 | 问题 | 修法 |
|---|---|---|
| **片段只有 1–2 个原子** | 建不出系(需要 3 个不共线的点) | 用键轴当 $e_1$,从**邻居片段**借一个参考方向定 $e_2$ |
| **$a_1,a_2,a_3$ 共线** | $e_2$ 未定义($u_2\parallel e_1$ ⟹ Gram-Schmidt 出 $\vec 0$) | 2D 正则序选 anchor 时避开共线三元组;或选**最大三角形面积**的三元组 |
| 🔴 **苯环用 PCA/惯性张量** | **面内两个主轴简并** ⟹ 特征向量**随机** ⟹ **灾难**(同一个环在不同构象里得到随机旋转的坐标系) | **必须用 anchor 原子,绝对不能用 PCA。** |

> 🔴 **anchor 用 2D 正则序,这一点是硬要求**:它保证同一个分子的**不同构象用同一组 anchor**。否则相对位姿根本没法比较 —— 你会在比较两个不同坐标系里的角度。

## 4.6 相对位姿:把等变问题变成不变问题

$$\mathbf R_{fg}=\mathbf R_f^\top\mathbf R_g\ \in SO(3),\qquad \vec t_{fg}=\mathbf R_f^\top(\vec c_g-\vec c_f)\ \in\mathbb R^3$$

**验证不变性**:$\mathbf R_f\to R\mathbf R_f$,$\mathbf R_g\to R\mathbf R_g$,$\vec c\to R\vec c$

$$\mathbf R_{fg}\to(R\mathbf R_f)^\top(R\mathbf R_g)=\mathbf R_f^\top\underbrace{R^\top R}_{=I}\mathbf R_g=\mathbf R_f^\top\mathbf R_g\quad\checkmark$$
$$\vec t_{fg}\to(R\mathbf R_f)^\top(R\vec c_g-R\vec c_f)=\mathbf R_f^\top R^\top R(\vec c_g-\vec c_f)=\mathbf R_f^\top(\vec c_g-\vec c_f)\quad\checkmark$$

> ### 🔑 **相对位姿是 SE(3)-不变的。**
> ### **这就是建局部系的全部意义:它把一个等变问题变成了一个不变问题 —— 之后你可以在片段图上用任意的普通网络,不用再操心等变性。**
> **这是 AlphaFold 的 IPA(Invariant Point Attention)的招。谱系可敬,而且它的名字里就写着 "Invariant"。**

## 4.7 🔴 扭转角 + I / II 的分工

### 扭转角和 $\mathbf R_{fg}$ 的关系

对连接片段 $f,g$ 的**单根**可旋转键 $(j,k)$:

$$\theta=\mathrm{dihedral}(a,\,j,\,k,\,d),\qquad a\in f,\ d\in g\ \text{(2D 正则序选的参考原子)}$$

**如果 $f,g$ 是完美刚体**,则 $\mathbf R_{fg}$ 被 $\theta$ **唯一决定**(绕键轴的一参数子群):

$$\mathbf R_{fg}=\underbrace{\mathbf R_{fg}^{(0)}}_{\text{2D 决定的固定偏移}}\cdot\ \mathbf R_{\text{axis}}(\theta)$$

$$\Longrightarrow\quad \text{在 }\mathbf R_{fg}\text{ 上开门}\ \equiv\ \text{在 }\theta\text{ 上开门}$$

### 🆕 分工:$\mathbf R_{fg}$ 偏离一参数族的部分 = 片段非刚性

$$\underbrace{\mathbf R_{fg}}_{3\ \text{DOF}}\;=\;\underbrace{\mathbf R_{\text{axis}}(\theta)}_{1\ \text{DOF:扭转}}\;\oplus\;\underbrace{\text{剩下的 2 DOF}}_{\textbf{片段非刚性 / 褶皱}}$$

> ### **⟹ 几何被物理地切成了两半,而 I 和 II 恰好各管一半:**
>
> | 层 | 群 | 管什么 | 归谁 |
> |---|---|---|---|
> | **片段内 + 位姿的非刚性残差** | $SO(3)$ | **环褶皱、键长键角的微小变化、片段形变** | **创新点 I(EGIB)** |
> | **片段间的扭转** | $S^1$ | **扭转 = 构象的主自由度** | **创新点 II(RHE)** |
>
> **这比 v2 写的"两个模块拼一起"清楚得多:不是拼,是几何被物理地分成两块,一块一个。**
> **而反例 1(环褶皱)正好落在 I 这一边 —— 所以 II 硬编码"环=刚性"的漏洞,是被 I 补上的。**

## 4.8 🆕 Fourier 基 = $S^1$ 的 irrep

### $SO(2)$ 的 irrep 是什么

$\theta$ 活在圆 $S^1=[0,2\pi)$ 上。作用在它上面的群是 $SO(2)\cong S^1$:转 $\alpha$ 就是 $\theta\to\theta+\alpha$。

**$SO(2)$ 的 irrep**:对每个整数 $k$,有一个 2 维表示

$$\rho_k(\alpha)=\begin{pmatrix}\cos k\alpha & -\sin k\alpha\\ \sin k\alpha & \cos k\alpha\end{pmatrix}$$

作用在 $(\cos k\theta,\ \sin k\theta)$ 上。

**验证**(用和角公式):
$$\begin{pmatrix}\cos k(\theta+\alpha)\\ \sin k(\theta+\alpha)\end{pmatrix}=\begin{pmatrix}\cos k\theta\cos k\alpha-\sin k\theta\sin k\alpha\\ \sin k\theta\cos k\alpha+\cos k\theta\sin k\alpha\end{pmatrix}=\rho_k(\alpha)\begin{pmatrix}\cos k\theta\\ \sin k\theta\end{pmatrix}\quad\checkmark$$

$$\boxed{\ \textbf{Fourier 模 }k\textbf{ 就是 }S^1\textbf{ 的 irrep。}\ }\qquad k=0\ \text{是平凡表示(常数)}$$

### 4.8.1 为什么用 Fourier —— 物理正当性

**力场的扭转势本来就是 Fourier 级数**,五十年了:

$$V(\theta)=\sum_{k}\frac{V_k}{2}\big[1+\cos(k\theta-\gamma_k)\big],\qquad k\in\{1,2,3\}\ \text{典型}$$

- $k=1$:顺反偏好
- $k=2$:共轭/平面性($180°$ 周期)
- $k=3$:sp³-sp³ 的三重势垒(乙烷、丁烷)

> **Fourier 基不是我们发明的编码技巧 —— 它是扭转的物理原生基。**
> **取到 $K=3$ 恰好覆盖了力场用的全部项。**

### 4.8.2 三条引理在扭转层逐字转移

| | **原子层(群 = $SO(3)$)** | **扭转层(群 = $SO(2)\cong S^1$)** |
|---|---|---|
| irrep 指标 | $l$(球谐阶) | $k$(Fourier 模) |
| irrep 维数 | $2l+1$ | $2$(对 $k\geq1$);$1$(对 $k=0$) |
| 表示矩阵 | Wigner-D $D^{(l)}(R)$ | $\rho_k(\alpha)$ = 2D 旋转矩阵 |
| 特征 | $\vec v^{(l)}\in\mathbb R^{2l+1}$ | $(\cos k\theta,\ \sin k\theta)$ |
| **引理 A** 噪声各向同性 | $\epsilon^{(l)}\sim\mathcal N(0,\sigma^2I_{2l+1})$ | $\epsilon^{(k)}\sim\mathcal N(0,\sigma^2I_2)$ ✓(同样的证明,$\rho_k$ 正交) |
| **引理 B** 门为不变标量 | $\lambda_i^{(l,c)}=f(\text{invariants})$ | $\lambda_d^{(k)}=f(\text{键类型},\ h^{\text{frag}},\ \dots)$ —— **对 $\theta$ 的平移不变** |
| **引理 C** 系综均值 $=0$ | $\mathbb E[\text{type-}l]=0,\ l\geq1$(Schur) | $\mathbb E_{\mathrm{Unif}(S^1)}[\cos k\theta]=\int_0^{2\pi}\cos k\theta\,\tfrac{d\theta}{2\pi}=0,\ k\geq1$ ✓ |

**引理 C 在 $S^1$ 上的验证**(直接积分,不用 Schur):
$$\int_0^{2\pi}\cos(k\theta)\,\frac{d\theta}{2\pi}=\frac{1}{2\pi k}\big[\sin k\theta\big]_0^{2\pi}=0\quad(k\geq1),\qquad =1\quad(k=0)\ \checkmark$$

**完全平行。**

### "无信息态"的语义在扭转层更漂亮

> $\theta\sim\mathrm{Uniform}(S^1)$ 是**圆上的最大熵分布**。
>
> **"把这个扭转关掉"的字面意思就是"它可以是任何角度" = "2D 对它一无所知"。**
>
> **语义完全对齐 —— 而且这里的"无信息"是可以严格定义的(最大熵),不像 VGIB 的"平均节点"那样含混。**

### 4.8.3 🆕🔴 Fourier 基自动解决自同构问题

**问题回顾**(§4.4 坑 3):甲基转 $120°$ 是分子自同构 ⟹ 两个"不同"构象物理等价 ⟹ 标签歧义。

**解**:分子对称性直接翻译成**允许的 Fourier 模**。

若扭转 $d$ 有 $C_n$ 对称($\theta\to\theta+2\pi/n$ 是自同构),则表示必须在这个变换下不变:

$$\cos k(\theta+2\pi/n)=\cos k\theta\quad\forall\theta \;\Longleftrightarrow\; \frac{2\pi k}{n}\equiv0\pmod{2\pi} \;\Longleftrightarrow\; \boxed{\,n\mid k\,}$$

| 扭转类型 | 对称性 | **允许的 $k$** | 效果 |
|---|---|---|---|
| **甲基** $-\mathrm{CH_3}$ | $C_3$ | $k\in\{0,3,6,\dots\}$ | **转 $120°$ 的两个构象表示完全相同** ✓ |
| **苯基**旋转 | $C_2$ | $k\in\{0,2,4,\dots\}$ | 转 $180°$ 等价 ✓ |
| **叔丁基** | $C_3$ | $k\in\{0,3,\dots\}$ | ✓ |
| 一般扭转 | $C_1$ | 全部 $k$ | 无约束 |

```python
def allowed_fourier_modes(torsion_d, K=3):
    n = local_symmetry_order(torsion_d)   # 从 2D 图的自同构群算
    return [k for k in range(K+1) if k % n == 0]
```

> ### 🔴 **这是 v2 里被列为"局限性"的东西 —— 现在它被架构自动吃掉了。**
> ### **不是加一个后处理去检测等价构象,是让等价构象在表示层面根本无法被区分。**
> **而且它是免费的:只是在 Fourier 展开里丢掉几个模式。**

⚠️ **仍然要查**(§8):候选集选择时如果用了**不对称匹配**的 RMSD,自同构等价的构象仍可能被同时选进来。Fourier 基保证它们**表示相同** ⟹ 模型会给它们**相同的分数** ⟹ top-1 必然在它们之间随机 ⟹ **指标上限被钉死**。所以**源头还是要修**,Fourier 只是保证模型不会学出错误的区分。

## 4.9 两级网络的完整前向

```
┌─ 2D 侧(全 0e)─────────────────────────────────────────────┐
│ 1. RDKit 片段分解 → F = {f_1,…,f_P}         (§4.4)          │
│ 2. 2D GNN on atoms      → h2d[i]      0e                    │
│ 3. 2D GNN on frag graph → hfrag[f]    0e                    │
│ 4. 可旋转键 → 扭转集合 D = {d_1,…,d_m}                       │
│ 5. 每个 d 的局部对称性 → 允许 Fourier 模 K_d   (§4.8.3) 🆕   │
└─────────────────────────────────────────────────────────────┘

┌─ Level 1:片段内,群 = SO(3) ← 创新点 I ────────────────────┐
│ 6.  PaiNN 等变 MPNN → s[i] (0e), v[i] (1o)     (§3.9.1)     │
│ 7.  2D 条件统计 μ0, σ0, σ1;🔴 μ1 := 0(引理 C) (§3.9.2)     │
│ 8.  白化 → ŝ[i], v̂[i]  (只除不减!)                          │
│ 9.  门 λ[i]^(l,c),输入全不变(含 h2d, hfrag)  (§3.7)        │
│ 10. 门控 + 各向同性噪声(引理 A) → s̃, ṽ                     │
│ 11. 片段读出(不变):z_f = pool_{i∈f}(‖ṽ‖, s̃, ⟨ṽ,ṽ⟩)      │
│                                                             │
│  ← 管:环褶皱、键长键角、片段形变        (§4.7 分工)          │
└─────────────────────────────────────────────────────────────┘

┌─ Level 2:片段间,群 = S¹ ← 创新点 II ─────────────────────┐
│ 12. 片段局部系 (R_f, c_f);anchor 用 2D 正则序   (§4.5)      │
│ 13. 相对位姿 R_fg, t_fg   → 🔑 SE(3)-不变!      (§4.6)      │
│ 14. 扭转 θ_d → Fourier 嵌入 {cos kθ, sin kθ}_{k∈K_d}        │
│ 15. 门 λ_d^(k)(输入:键类型、hfrag、σ_d)      (§4.8.2)      │
│ 16. 门控 + N(0, σ²I_2) 噪声 → θ̃_d                          │
│ 17. 片段图上消息传递(已经不变了,普通网络即可)               │
│                                                             │
│  ← 管:扭转 = 构象的主自由度              (§4.7 分工)         │
└─────────────────────────────────────────────────────────────┘

┌─ 谱侧(M 个模态)───────────────────────────────────────────┐
│ 18. 每个模态自己的编码器 φ_m(S_m)                            │
│ 19. 每个模态自己的 2D 条件白化:z_{S_m}=(φ_m-μ^S_m)/σ^S_m    │
└─────────────────────────────────────────────────────────────┘

┌─ 打分 ──────────────────────────────────────────────────────┐
│ 20. T_k = concat(片段级读出, 扭转级读出)                     │
│ 21. z_k = Σ_m Σ_d  w_md · sim(z_{S_m}, T_k^(d))   ← §4.10   │
│ 22. K-way softmax over k                                    │
└─────────────────────────────────────────────────────────────┘
```

## 4.10 多模态:模态 × 自由度 敏感度矩阵

框架**模态无关**:每个模态一个编码器 + 自己的 2D 条件白化。**加一个模态 = 加一个编码器,不改框架。**

因为瓶颈作用在**自由度**上,打分可以**逐 (模态 × 自由度) 分解**:

$$z_k=\sum_{m=1}^{M}\sum_{d\in\mathcal D}\underbrace{w_{md}}_{\text{学出来的敏感度}}\cdot\ \mathrm{sim}\big(z_{S_m},\ T_k^{(d)}\big)$$

$w_{md}$ 本质上是 $\partial S_m/\partial\theta_d$ 的一个学习代理:"模态 $m$ 对自由度 $d$ 有多敏感"。

- ✅ 这是**选择定则直觉的可学习推广**,不硬编码任何点群
- ✅ 真实场景不成立时它自己退化成均匀权重,**不会崩**
- ✅ 给出一张可解释图:"Raman 对环褶皱敏感,IR 对 O-H 扭转敏感" —— 化学上可核对,而且是**发现**

## 4.11 可解释性(CGIB Figure 4 的对应物)

把学到的门 $p_d^{(k)}$ 画在**片段图**上:

- **预期**:正好点亮可旋转键
- **发现在哪里**:它**偏离** RDKit `NumRotatableBonds` 定义的地方
  - **酰胺键**:RDKit 说不可旋转,门说可以(cis/trans)
  - **共轭键**:RDKit 说可旋转,门说被锁死
  - **位阻键**:门给出中间值
  - **环内**:门在"刚性环"里也留了信号 ⟹ **褶皱**
- 这是一张化学家能立刻核对、且 IB 系工作有传统的定性图

---
---

# Part 5 · 损失函数(完整)

$$\mathcal L=\underbrace{\mathcal L_{\mathrm{CE}}^{K\text{-way}}}_{\text{预测:}-I(T;Y)\text{ 的变分上界}}+\ \beta_{\text{atom}}\sum_{l\geq0}\mathcal L_{MI}^{(l)}\ +\ \beta_{\text{tor}}\sum_{k}\mathcal L_{MI}^{(k)}\ +\ \gamma\,\mathcal L_{\text{leak}}$$

**原子层**($2l+1$ = irrep 维数):
$$\mathcal L_{MI}^{(l)}=-\tfrac{2l+1}{2}\log A^{(l)}+\tfrac{2l+1}{2m}A^{(l)}+\tfrac{\|\vec B^{(l)}\|^2}{2m}$$
$$A^{(l)}=\sum_i(1-\lambda_i^{(l)})^2,\qquad \vec B^{(l)}=\sum_i\lambda_i^{(l)}\,\hat{\vec v}_i^{(l)}$$

**扭转层**(irrep 维数 = 2):
$$\mathcal L_{MI}^{(k)}=-\log A^{(k)}+\tfrac{1}{m}A^{(k)}+\tfrac{\|\vec B^{(k)}\|^2}{2m}$$

**$\mathcal L_{\text{leak}}$(可选,belt-and-suspenders)**:白化只杀一、二阶矩,高阶矩仍可能泄漏 $G$。加一个对比式 critic:给 $T_k$,从 batch 里认出它属于哪个分子;成功率越低越好。做消融即可。

### ⚠️ 一个必须澄清的点:$I(T;G)=0$ 不能取字面意思

$G$ **必须**用来定义**参考系** —— "哪个扭转是 $60°$"只有相对于 $G$ 才有意义。

正确的表述是:

$$\boxed{\ p(T\mid G)\ \text{对所有 }G\ \text{相同}\ }$$

即 $T$ 是**标准化残差**:它的**边缘分布**不含 $G$,但它的**计算过程**用了 $G$。白化正是实现这一点的构造。

> ## **$G$ 决定"往哪看"(frame / gate / routing),不决定"答案是什么"(feature value)。**

---
---

# Part 6 · 审稿人会开的三枪

## 6.1 "6 个候选共享 2D,不是自动抵消了吗?"

| 打分形式 | 会抵消吗 |
|---|---|
| 不归一化双线性 $z_k=\langle\phi,u\rangle+\langle\phi,v_k\rangle$ | ✅ **确实自动抵消**(第一项恒定,softmax 里消掉) |
| **L2 归一化 + 温度(所有人的实际做法)** | ❌ **不抵消,而是被除以 $\|u\|$** |
| 非线性打分头 | ❌ 根本不抵消,2D 变成弥散在整个表征里的 nuisance 方向 |

> ### **答案:EGIB 不提高 Bayes 上限(2D 的判别信息本来就是 0,拿不走也拿不来)。**
> ### **它提高的是条件数 / 样本效率 / 泛化。claim 是 learnability,不是 identifiability。**

弱一档但**诚实,且够发**。代价:**必须直接量化条件数**(D1),不能只报 top-1。

## 6.2 🔴 "正向模型 baseline 呢?"(压过其余所有)

> 训一个 **3D → 谱**的正向模型,6 个候选各预测一遍,跟目标谱比,取最近。

在你的 setting 下**尤其强**:谱是 DFT 算的,正向映射**确定性、无噪**,是最好学的情形。**它到 90%+ 的话,整篇论文的存在理由被质疑。**

**反驳(站得住,但必须用实验证明,不能用嘴说)**:

> **判别比预测容易** —— 判别不需要建模共模;预测必须吐出整条谱,精度全花在那 90% 谁都一样的部分上。

**这恰恰是剥离 2D 论点的另一个面 —— 正向模型是"不剥离 2D"的极端形态。**

> 🔴 **动手第一件事,排在写模型之前。** 结果可能重塑 framing:如果它很强,故事从"更好的检索器"变成"**判别式路线在样本效率上碾压生成式路线**"。后者其实**更好**,但你得先知道自己在讲哪个。

## 6.3 "$K=6$ 太小 / 选法有偏"

| 问题 | 弹药 |
|---|---|
| 随机基线 **16.7%** | 加 $K=6/12/24$ scaling 曲线。算力不是问题,成本低、防御力高 |
| **"选差别大的构象"系统性调容易了** | 补一组**"按能量窗口取"**(化学家实际拿到的就是这个)。审稿人一定会问 |

---
---

# Part 7 · 实验矩阵

## D. 诊断(先做)

| # | 实验 | 为什么 |
|---|---|---|
| **D0** 🔴 | **正向模型 baseline** | §6.2。**排在一切之前** |
| **D1** 🔴 | 有/无白化时 6 个候选的 **cosine 分布宽度** | §6.1 的**直接证据**。这张图**就是 claim 本身** |
| **D2** 🔴 | **文献查证:等变 IB 是否已存在** | 若存在,创新点 I 塌掉 |
| **D3** 🔴 | **等变性单元测试**(§3.9.3) | 三个都跑。`test_intermediate_equivariance` 是 debug 主力 |
| D4 | $\Sigma_G$ 特征谱 vs 可旋转键数 | 验证"特征谱 = 构象自由度谱" |
| D5 | $\|\frac1K\sum_k\vec v_i(C_k)\|$ 的分布 | **验引理 C 的前提**:如果显著非零 ⟹ 数据有隐含参考系 ⟹ §3.9.2 |
| D6 | RMSD vs 谱距离散点 | **难度标定**(不是 motivation):两构象 RMSD 大而谱重合 ⟹ top-1 天花板已被物理钉死 |
| D7 | **自同构检查** ⚠️ | 见 §8 |

## B. Baselines

| 类 | 方法 | 预期 |
|---|---|---|
| 平凡 | 随机 / 只用峰位 / 单模态 | 16.7% / 低 |
| **关键** 🔴 | **正向模型** | **未知 ← D0** |
| 融合 | **FACET** | 2D 分支死掉(§3.4) |
| IB(2D) | **VGIB**;**CGIB**($G^2:=G$) | **变差** ← §3.3 的实验证据 |
| IB(多视图) | **CDIB / MVCIB** | 必须打,它们是最近的邻居(§1) |
| 3D 生成系 | **Torsional Diffusion** 的判别式改造 | II 的最近邻 |
| 朴素 | CLIP 式对比,无白化无门 | 条件数灾难 |

## A. 消融

| 维度 | 档位 | 验证什么 |
|---|---|---|
| 🔴 **骨架** | **SchNet**(`0e`,= FACET 的处境)/ **PaiNN**(`0e+1o`)/ **NequIP**(`+2e`) | **创新点 I 的立论。SchNet 上 EGIB 也涨 ⟹ 立论塌** |
| 🔴 **噪声先验** | VGIB 空间平均 $\mathcal N(\vec\mu_v,\cdot)$ / **$\mathcal N(0,\sigma^2I)$** | §3.3.3 的**理论预测出来的**消融 |
| 🔴 **方差估计** | 逐分量 `V.std(0)`(非法)/ **模长坍缩**(合法) | §3.3.2。**预期逐分量版本明显更差** |
| **门粒度** | 无 / per-atom(VGIB)/ **per-atom×irrep** / **+per-torsion(RHE)** | §4.1 |
| 白化 | 无 / 只 type-0 / **全 irrep(按引理 C 分岔)** / top-$r$ | §3.6 |
| $\mu_G,\sigma_G$ | 经验 / 学习 | inductive vs transductive |
| 🔴 **刚柔划分** | 硬编码(Torsional Diffusion 式)/ **学(EGIB 门)** | **创新点 II 的立论** |
| Fourier 截断 | $K=1,2,3,5$;**对称性约束 on/off** | §4.8.3 |
| $w_{md}$ | 均匀 / 学习 | §4.10 |
| $\beta_G$ | 扫描 | **预期可比 CGIB 激进得多 —— 因为无权衡** |

> ### 🔑 **最值钱的三条消融,都是理论直接预测出来的:**
> ### **① 骨架:SchNet → PaiNN → NequIP 单调涨**
> ### **② 噪声先验:空间平均 → 系综平均(=0)明显涨**
> ### **③ 方差估计:逐分量(非法)→ 模长坍缩(合法)明显涨**
> **理论预测 + 实验证实的消融,比"我们加了个模块然后涨了"值钱一个数量级。**

---
---

# Part 8 · 待拍板 + 必须查

| # | 事项 | 我的倾向 |
|---|---|---|
| **1** 🔴 | **符号**:2D 推得准 → 压得狠? | **对**。恒等式给的就是这个。**决定门往哪边训,必须先钉死** |
| **2** 🔴 | **先跑 D0 还是先写模型?** | **先跑 D0**,它可能重塑 framing |
| **3** 🔴 | **查:等变 IB 已存在否?** | 必须查。搜索没找到,但不代表没有 |
| 4 | 骨架 | **PaiNN** 起步(`0e+1o`,便宜);NequIP 到 $l=2$ 做 scaling |
| 5 | 片段分解 | **RingPath / 切可旋转键**(RDKit 现成),注意 §4.4 三个坑 |
| 6 | Fourier 截断 | $K=3$(对应力场的三重势垒),**必须开对称性约束** |
| 7 | 宇称 | 现在只用 `0e/1o`;**VCD 模态需要 `0o`,记着但不急** |
| 8 | 名字 | EGIB / RHE 都是占位符 |

## ⚠️ 值得花五分钟:自同构(源头)

多样性选择若用**不对称匹配**的 RMSD,两个**物理等价**(分子自同构下相同)的构象会被算出大 RMSD → 同时选进候选集 → **DFT 谱完全相同** → 标签在物理上歧义。

| RDKit API | 对称感知? |
|---|---|
| `GetBestRMS` | ✅ 枚举 substructure match |
| `AlignMol` / `AlignMolConformers` | ❌ |

**§4.8.3 的 Fourier 对称性约束保证模型不会学出错误的区分**(等价构象表示完全相同),但**源头还是要修** —— 否则那两个候选的分数必然相同,top-1 在它们之间随机,指标上限被钉死。

> 这和你之前抓到的 `is_partial` 按原子数而非元素组成 gating 的 bug **是同一类**:静默、不报错、按"看起来对的量"分门别类而实际分错。**不会让代码崩,只会让数字慢慢地不对。**

---
---

# Part 9 · Intro 三句话

> **① 缺口.**
> 分子信息瓶颈已经很成熟,但把它们的瓶颈变量列出来会发现一件事:GIB/VGIB/CGIB 系的瓶颈变量是**子图**(2D 对象);CDIB/MVCIB 系把 3D 编码成一个**不变向量**再对它做 VIB —— 那一刻几何已经死了。**没有任何工作的瓶颈变量是 3D 几何本身。** 原因是等变性:你不能丢原子,而任何压缩都必须和 E(3) 交换。SEGNN 已经用信息论语言指出"等变保留信息、不变移除信息,应尽可能晚地丢",却只给了一个二选一的粗暴策略。

> **② 洞察.**
> 我们给出第一个瓶颈变量是 3D 几何对象的 IB,而它的设计**不是被设计出来的,是被等变性推出来的**:**(A)** 噪声必须逐 irrep 各向同性 —— 而这恰好就是让变分界闭式的先验,**VGIB 费力定制先验换来的东西,等变性白送**;反过来,VGIB 的"无信息态"是**在节点上求的空间平均**,而我们需要的是**在构象系综上求的平均** —— 由 Schur 引理它对 $l\geq1$ **恒为零**,而 VGIB 的空间平均本身是强构象依赖量,**一个被关掉的节点仍在通过噪声均值泄漏构象信息**。**(B)** 门必须是不变量的标量函数,而 2D 拓扑天然是 type-0 —— **在几何通道上唯一等变的加法是加零,所以 2D 只能乘,不能加**。FACET 的加性融合不是配错权重,是 SchNet(type-0-only)的产物。**(C)** 由 Schur,$l\geq1$ 的系综均值恒为零 —— **FACET 的潜空间 barycenter 在所有几何通道上根本不存在**。

> **③ 方法.**
> 压缩单元也不能是原子:简正模式离域,构象自由度是**刚体片段间的相对位姿**,只占全几何的 1–10%。Torsional Diffusion 已验证构象流形是扭转超环面,但它把刚柔划分**硬编码**了 —— 而环褶皱、共轭冻结、位阻锁定、分子内氢键都在打这个假设的脸。**刚柔划分必须学,而 IB 的门恰好就是学它的机制。** 于是同一组引理在两个层面上成立:原子层群是 $SO(3)$,门作用在 type-$l$ 通道,管片段内的褶皱与形变;扭转层群是 $S^1$,门作用在 Fourier 模,管片段间的扭转 —— **一个理论,两个实例,几何被物理地分成两半**。而 Fourier 基还白送一件事:分子对称性直接翻译成允许的模式($C_3$ 甲基 ⟹ 只有 $k\equiv0\bmod3$ 存活),**自同构等价的构象在表示层面根本无法被区分**。

---
---

# 附:一页速查

| | |
|---|---|
| **不是创新点** | IB 公式 —— CDIB/MVCIB/Moyer 已发表。照写但不 claim |
| **irrep** | 每个 $l$ 一个 $(2l+1)$ 维空间,旋转在里面搅、从不跨 $l$。$D^{(l)}$ 正交 |
| **通道** | 同一 irrep 的独立副本。旋转搅 $2l+1$ 维,**从不搅通道** |
| **创新点 I** | 第一个瓶颈变量是 3D 几何对象的 IB。三条引理是**推导**不是设计 |
| **引理 A** | 噪声必须逐 irrep 各向同性 → 恰好是闭式界的先验 → **等变性白送 VGIB 费劲换来的东西** |
| **引理 B** | 门必须是不变标量 → **唯一等变的加法是加零** → 2D 只能乘 → FACET 的加法是 SchNet 的产物 |
| **引理 C** | Schur → $l\geq1$ **系综**均值恒 0 → **FACET 的 barycenter 在几何通道上不存在** |
| 🔴 **VGIB 的断点** | 技术:逐维方差的两种自然提升都非法。**语义(致命):它的"无信息态"是节点上的空间平均,我们要的是构象系综上的平均。被关掉的节点仍在通过噪声均值泄漏构象信息** |
| **门的规格** | $\lambda_i^{(l,c)}$:原子 × irrep × 通道;输入全不变;**几何维上必须是同一个标量** |
| **白化** | type-0 减+除;**type-$\geq1$ 只除不减**(引理 C 强制)。方差用**模长坍缩**,不是逐分量 |
| **符号** | 2D 推得越准 → 压得越狠 |
| **创新点 II** | 瓶颈作用在**扭转**上;**刚柔划分学出来**(环褶皱/共轭/位阻/氢键) |
| **统一原理** | **瓶颈作用在群的 irrep 上,不作用在节点上**。$SO(3)$↔type-$l$,$S^1$↔Fourier-$k$ |
| **I / II 分工** | 片段**内**(褶皱、形变)= I / $SO(3)$;片段**间**(扭转)= II / $S^1$ |
| 🆕 **Fourier 白送** | 分子对称性 → 允许的 $k$($C_3$ ⟹ $k\equiv0\bmod3$)→ **自同构自动解决** |
| **claim** | learnability,不是 identifiability |
| **最值钱的消融** | ① 骨架 SchNet→PaiNN→NequIP ② 噪声先验 空间平均→0 ③ 方差 逐分量→模长坍缩。**全是理论预测出来的** |
| **第一件事** | 🔴 D0 正向模型 baseline |
| **第二件事** | 🔴 D2 查等变 IB 是否已存在 |
| **第三件事** | 🔴 D1 cosine 分布宽度图 |
