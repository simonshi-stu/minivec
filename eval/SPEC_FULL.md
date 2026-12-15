# MiniVec 项目规格书

从零实现的向量数据库，由 DeepSeek 全程开发，Claude 用隐藏测试验收。

- 版本：v0.2（2026-12-14，补充 5.20 节并校准阈值）
- 本文件是开发方（DeepSeek）唯一的需求来源。接口签名是硬约束，隐藏测试按这里的签名调用。
- 第 8、9 节是评测方案，只给人看，不发给开发方。

---

## 1. 项目概述

### 1.1 做什么

MiniVec 是一个单机向量数据库，功能对标 Chroma / Qdrant 的核心子集：

- 三种索引：暴力检索（Flat）、图索引（HNSW）、倒排乘积量化（IVF-PQ），全部从零实现，不调用 faiss、hnswlib 等现成库
- 集合管理：字符串 ID、元数据、增删改查、带元数据过滤的检索
- 持久化：快照 + 预写日志（WAL），进程崩溃后可恢复
- HTTP 服务：FastAPI 接口，读写锁保护并发
- 基准测试：召回率、距离计算次数、QPS、内存占用

### 1.2 为什么选它

| 考虑 | 说明 |
|---|---|
| 简历相关性 | 向量检索是 RAG 的底层，AI 应用岗、算法工程岗面试常问 HNSW 和 PQ |
| 可客观验收 | 召回率、崩溃恢复、接口行为都能用测试判对错，不靠主观评价 |
| 难度有梯度 | 从几十行的距离函数到几百行的 HNSW，能看出模型在哪一级开始吃力 |
| 规模合适 | 预计 2500 到 3500 行代码，在 40 元预算内可以跑完 |

### 1.3 两个可写进简历的角度

1. **系统本身**：从零实现三种向量索引、WAL 崩溃恢复和 HTTP 服务。
2. **评测框架**：设计了规格书、隐藏测试和自动化循环，量化评测一个编码 agent 的成功率、成本和速度。

简历草稿（数字在实际跑完后填入，不要预先写）：

> **MiniVec：从零实现的向量数据库与 LLM 编码 agent 评测**
> - 设计六级里程碑规格与 ___ 条隐藏验收测试，驱动 DeepSeek agent 自主完成 ___ 行 Python 实现
> - 实现 HNSW 与 IVF-PQ 索引，在 ___ 条 ___ 维数据上 recall@10 达到 ___，距离计算量为暴力检索的 ___%
> - 实现 WAL + 快照持久化，通过截断日志的崩溃恢复测试
> - 量化 agent 表现：首轮通过率 ___，总成本 ___ 元，总耗时 ___ 小时

简历上要如实写明代码由 agent 生成、本人负责规格设计和验收，面试时被问到实现细节要能讲清楚，所以跑完之后需要自己读一遍 HNSW 和 PQ 的代码。

---

## 2. 技术栈与硬约束

| 项 | 要求 |
|---|---|
| Python | 3.10（本机已装） |
| 核心依赖 | numpy |
| 服务依赖 | fastapi、uvicorn、pydantic v2 |
| 测试依赖 | pytest、httpx |
| 禁止使用 | faiss、hnswlib、annoy、scikit-learn、scipy、任何现成的 ANN 或聚类库 |
| 类型标注 | 所有公开函数必须有完整类型标注 |
| 文档字符串 | 所有公开类和函数必须有 docstring |
| 随机性 | 所有随机行为必须接受 `seed` 参数，同 seed 结果可复现 |
| 数据类型 | 向量统一为 `np.float32`，内部 ID 统一为 `np.int64` |

全局约定：

- **距离越小越近**。三种度量都遵守这一点，内积取负值作为距离。
- 检索结果不足 k 条时，ID 用 `-1` 填充，距离用 `np.inf` 填充。
- 参数非法时抛 `ValueError`，找不到对象时抛 `KeyError`，索引未训练时抛 `RuntimeError`。

---

## 3. 目录结构

```
minivec/
├── SPEC.md                    本文件
├── pyproject.toml             包配置，入口 minivec = minivec.cli:main
├── README.md                  开发方在 M6 撰写
├── minivec/
│   ├── __init__.py            导出 Database、Collection、Hit、各索引类
│   ├── distance.py            距离函数
│   ├── topk.py                top-k 选择
│   ├── filter.py              元数据过滤表达式
│   ├── collection.py          集合：ID 映射、元数据、增删改查
│   ├── db.py                  数据库：管理多个集合
│   ├── cli.py                 命令行
│   ├── index/
│   │   ├── __init__.py        索引注册表 create_index
│   │   ├── base.py            索引抽象基类
│   │   ├── flat.py            暴力检索
│   │   ├── hnsw.py            HNSW 图索引
│   │   ├── kmeans.py          k-means 聚类
│   │   ├── pq.py              乘积量化
│   │   └── ivfpq.py           IVF-PQ 索引
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── wal.py             预写日志
│   │   └── snapshot.py        快照读写
│   ├── server/
│   │   ├── __init__.py
│   │   ├── app.py             FastAPI 应用
│   │   ├── schemas.py         请求与响应模型
│   │   └── rwlock.py          读写锁
│   └── bench/
│       ├── __init__.py
│       ├── datasets.py        合成数据集与真值
│       ├── metrics.py         召回率等指标
│       └── run.py             基准测试入口
└── tests/                     公开测试（开发方可见、可增补）
```

---

## 4. 架构

```
        HTTP 客户端                 Python 调用方
             │                           │
   server/app.py (FastAPI)               │
   server/rwlock.py (读写锁)             │
             └────────────┬──────────────┘
                          ▼
                    db.Database              管理集合目录
                          │
                  collection.Collection      字符串ID↔内部ID、元数据、过滤
                    │            │
         ┌──────────┘            └──────────┐
         ▼                                  ▼
   index.BaseIndex                    storage.WriteAheadLog
   ├ FlatIndex                        storage.snapshot
   ├ HNSWIndex
   └ IVFPQIndex ── kmeans / pq
         │
   distance.py / topk.py
```

分层规则：

- 索引层只认 `int64` 内部 ID 和向量，不知道元数据和字符串 ID 的存在。
- 集合层负责字符串 ID 到内部 ID 的映射、元数据存储和过滤，把过滤结果以"允许的内部 ID 集合"传给索引。
- 存储层只负责字节的可靠读写，不理解业务含义。
- 服务层不含业务逻辑，只做参数校验、加锁和转发。

写入路径：`Collection.add` → 先写 WAL 并 fsync → 再改内存中的索引和元数据。
恢复路径：`Collection.open` → 读最新快照 → 重放快照之后的 WAL 记录。

---

## 5. 模块与函数详表

下面每个函数都给出签名、作用和必须满足的行为。以下划线开头的是内部函数，签名可以调整，其余是公开接口，不能改。

### 5.1 `minivec/distance.py`

| 函数 | 作用 |
|---|---|
| `normalize(x: np.ndarray) -> np.ndarray` | 按最后一维做 L2 归一化，返回新数组。零向量保持为零，不能产生 NaN。 |
| `l2_squared(q: np.ndarray, X: np.ndarray) -> np.ndarray` | 单个查询 `q`（形状 `(d,)`）到矩阵 `X`（形状 `(n, d)`）每一行的平方欧氏距离，返回 `(n,)`。 |
| `neg_inner_product(q, X) -> np.ndarray` | 返回 `-(X @ q)`，形状 `(n,)`。 |
| `cosine_distance(q, X) -> np.ndarray` | 返回 `1 - 余弦相似度`。任一方为零向量时距离记为 1.0。 |
| `pairwise(Q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray` | 批量版本，`Q` 形状 `(m, d)`，返回 `(m, n)`。必须向量化实现，不能对 m 写 Python 循环。 |
| `get_metric(name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]` | 按名字返回单查询距离函数。合法名字为 `"l2"`、`"ip"`、`"cosine"`，其他抛 `ValueError`。 |

### 5.2 `minivec/topk.py`

| 函数 | 作用 |
|---|---|
| `top_k(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]` | 从一维距离数组中选最小的 k 个，返回 `(下标, 距离)`，按距离升序。距离相同时下标小的在前。`k` 大于长度时返回全部。用 `np.argpartition` 实现，不能全排序。 |
| `top_k_batch(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]` | 二维版本，逐行取 top-k，返回两个 `(m, k)` 数组，不足部分按全局约定填充。 |

### 5.3 `minivec/index/base.py`

```python
class BaseIndex(ABC):
    def __init__(self, dim: int, metric: str = "l2") -> None
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None
    def remove(self, ids: np.ndarray) -> int
    def search(self, queries: np.ndarray, k: int,
               allowed: set[int] | None = None, **params) -> tuple[np.ndarray, np.ndarray]
    def __len__(self) -> int
    def __contains__(self, id_: int) -> bool
    def state_dict(self) -> dict[str, np.ndarray]
    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "BaseIndex"
    @property
    def stats(self) -> dict[str, int]
    def reset_stats(self) -> None
```

| 方法 | 作用 |
|---|---|
| `__init__` | 记录维度和度量。`dim <= 0` 或度量名非法时抛 `ValueError`。 |
| `add` | 加入一批向量。`vectors` 形状 `(n, dim)`，`ids` 形状 `(n,)`。维度不符抛 `ValueError`，ID 已存在抛 `ValueError`（整批不生效）。 |
| `remove` | 删除给定 ID，返回实际删除的数量，不存在的 ID 忽略。 |
| `search` | 返回 `(ids, dists)`，形状都是 `(m, k)`，每行按距离升序。`allowed` 不为空时只返回集合内的 ID。 |
| `__len__` | 当前有效（未删除）向量数。 |
| `state_dict` / `from_state_dict` | 把索引完整状态导出为"名字到 numpy 数组"的字典，以及从中重建。重建后的索引对同一查询必须返回完全相同的结果。标量配置存成 0 维数组。 |
| `stats` | 至少包含 `"distance_computations"`：自上次重置以来计算过的"查询到向量"距离次数。验收靠这个数字衡量索引效率，必须如实统计。 |

### 5.4 `minivec/index/flat.py`

`class FlatIndex(BaseIndex)`：把所有向量存在一个连续矩阵里，检索时全量计算。

| 方法 | 作用 |
|---|---|
| `add` | 追加到矩阵。底层数组按倍增策略扩容，不能每次 `np.vstack`。 |
| `remove` | 把被删行与最后一行交换后缩短，保持矩阵紧凑，同时更新 ID 到行号的映射。 |
| `search` | 用 `pairwise` + `top_k_batch`。有 `allowed` 时只对允许的行计算距离。 |
| `_grow(self, min_capacity: int) -> None` | 扩容底层数组。 |

Flat 的结果是其他索引的真值基准，必须精确。

### 5.5 `minivec/index/hnsw.py`

```python
class HNSWIndex(BaseIndex):
    def __init__(self, dim: int, metric: str = "l2", M: int = 16,
                 ef_construction: int = 200, ef_search: int = 50, seed: int = 0) -> None
```

| 方法 | 作用 |
|---|---|
| `__init__` | `M` 是每层最大邻居数，第 0 层上限为 `2*M`。层数乘子 `mL = 1 / ln(M)`。 |
| `_random_level(self) -> int` | 按 `floor(-ln(U) * mL)` 抽取新节点的最高层。 |
| `_dist(self, q: np.ndarray, nodes: np.ndarray) -> np.ndarray` | 计算查询到一批节点的距离，并累加 `distance_computations`。所有距离计算都必须经过这里。 |
| `_search_layer(self, q, entry_points: list[int], ef: int, layer: int) -> list[tuple[float, int]]` | 论文算法 2：在某一层做贪心束搜索，维护候选小顶堆和结果大顶堆，返回至多 `ef` 个最近节点。对一个节点的所有未访问邻居要一次性批量算距离。 |
| `_select_neighbors(self, candidates: list[tuple[float, int]], M: int) -> list[int]` | 论文算法 4 的启发式选邻：按距离从近到远遍历候选，只有当候选到查询点的距离小于它到所有已选邻居的距离时才选入。不能用"直接取最近 M 个"的简单版。 |
| `_connect(self, node: int, neighbors: list[int], layer: int) -> None` | 建立双向边。邻居的边数超上限时，对该邻居重新调用 `_select_neighbors` 裁剪。 |
| `_insert_one(self, vector: np.ndarray, id_: int) -> None` | 论文算法 1：从顶层贪心下降到新节点的层，再逐层搜索、选邻、连边。必要时更新入口点。 |
| `add` | 逐条调用 `_insert_one`。 |
| `remove` | 墓碑删除：标记为已删，节点仍留在图中参与路由，但不出现在结果里。入口点被删时换成另一个未删节点。 |
| `search` | 可通过 `ef=` 覆盖 `ef_search`。实际使用的 ef 为 `max(ef, k)`。从顶层下降到第 0 层后做束搜索，过滤掉墓碑和不在 `allowed` 里的节点。 |
| `_search_filtered(self, q, k, ef, allowed: set[int])` | 带过滤的检索。当 `len(allowed)` 小于有效向量数的 5% 时，直接对允许集合做暴力检索；否则在图上搜索，不被允许的节点照常参与路由但不进结果，并按需放大 ef 直到凑够 k 条或遍历完。 |
| `compact(self) -> None` | 墓碑比例超过 30% 时可调用，用剩余向量重建整张图。 |

### 5.6 `minivec/index/kmeans.py`

| 函数 | 作用 |
|---|---|
| `kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray` | k-means++ 初始化，返回 `(k, d)` 质心。 |
| `assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray` | 返回每个点最近质心的下标，形状 `(n,)`。分块计算，单块不超过 4096 行，避免一次分配过大的距离矩阵。 |
| `kmeans(X: np.ndarray, k: int, n_iter: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]` | Lloyd 迭代，返回 `(质心, 分配)`。出现空簇时，把它重置为当前误差最大的点。`k > n` 抛 `ValueError`。 |

### 5.7 `minivec/index/pq.py`

```python
class ProductQuantizer:
    def __init__(self, dim: int, m: int, nbits: int = 8) -> None
```

把 `dim` 维向量切成 `m` 段，每段用 `2**nbits` 个质心量化。`dim` 不能被 `m` 整除或 `nbits > 8` 时抛 `ValueError`。

| 方法 | 作用 |
|---|---|
| `train(self, X: np.ndarray, n_iter: int = 20, seed: int = 0) -> None` | 对每一段分别跑 k-means，得到码本，形状 `(m, 2**nbits, dim // m)`。 |
| `encode(self, X: np.ndarray) -> np.ndarray` | 返回 `(n, m)` 的 `uint8` 编码。 |
| `decode(self, codes: np.ndarray) -> np.ndarray` | 由编码还原近似向量。 |
| `adc_table(self, q: np.ndarray) -> np.ndarray` | 非对称距离查找表，形状 `(m, 2**nbits)`，第 `(i, j)` 项是查询第 i 段到第 i 个码本第 j 个质心的平方 L2 距离。 |
| `adc_distances(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray` | 用查找表对一批编码求近似距离，必须用 numpy 花式索引一次完成，不能写 Python 循环。 |
| `is_trained` | 属性，是否已训练。 |

### 5.8 `minivec/index/ivfpq.py`

```python
class IVFPQIndex(BaseIndex):
    def __init__(self, dim: int, metric: str = "l2", nlist: int = 64, m: int = 8,
                 nbits: int = 8, nprobe: int = 8, keep_raw: bool = True, seed: int = 0) -> None
```

只要求支持 `"l2"` 和 `"cosine"`（余弦通过入库前归一化转成 L2），`"ip"` 抛 `ValueError`。

| 方法 | 作用 |
|---|---|
| `train(self, X: np.ndarray) -> None` | 先用 k-means 训练 `nlist` 个粗质心，再用残差（向量减去所属粗质心）训练 PQ。样本数少于 `max(nlist, 2**nbits)` 时抛 `ValueError`。 |
| `add` | 未训练抛 `RuntimeError`。把每个向量分到最近的粗质心，对残差编码，追加到对应倒排表。`keep_raw=True` 时同时保存原始向量。 |
| `remove` | 从倒排表中真正删除，不留墓碑。 |
| `search` | 参数 `nprobe=`、`rerank=`（默认 0）。选最近的 `nprobe` 个粗质心，对每个表用残差 ADC 算近似距离，合并取 top-k。`rerank > 0` 时先取 `k * rerank` 个候选，再用原始向量精确重排，这要求 `keep_raw=True`，否则抛 `ValueError`。 |
| `_probe(self, q: np.ndarray, nprobe: int) -> np.ndarray` | 返回要探查的倒排表编号。 |
| `memory_bytes(self) -> dict[str, int]` | 返回 `{"codes": ..., "raw": ..., "centroids": ...}` 各部分占用字节数。 |

`distance_computations` 的计法：每个被 ADC 打分的编码算 1 次，每次精确重排算 1 次，查询到粗质心的距离也计入。

### 5.9 `minivec/index/__init__.py`

| 函数 | 作用 |
|---|---|
| `create_index(index_type: str, dim: int, metric: str, **params) -> BaseIndex` | 工厂函数，`index_type` 取 `"flat"`、`"hnsw"`、`"ivfpq"`，其他抛 `ValueError`。 |
| `index_class(index_type: str) -> type[BaseIndex]` | 返回对应的类，加载快照时用。 |

### 5.10 `minivec/filter.py`

过滤表达式是一个字典，语法如下：

```python
{"lang": "zh"}                                   # 等值
{"year": {"$gte": 2020, "$lt": 2025}}            # 同一字段多个条件，取与
{"tag": {"$in": ["a", "b"]}}
{"$and": [{...}, {...}]}   {"$or": [{...}, {...}]}   {"$not": {...}}
{"a": 1, "b": 2}                                 # 顶层多个字段，取与
```

支持的运算符：`$eq $ne $gt $gte $lt $lte $in $nin $exists`。

| 函数 | 作用 |
|---|---|
| `validate_filter(expr: dict) -> None` | 检查语法，出现未知运算符或结构错误时抛 `ValueError`，错误信息要指出是哪个键。 |
| `compile_filter(expr: dict | None) -> Callable[[dict], bool]` | 把表达式编译成谓词函数。`None` 或空字典返回恒真函数。 |
| `_compile_field(field: str, cond: object) -> Callable[[dict], bool]` | 编译单个字段的条件。 |
| `_compare(op: str, value: object, target: object) -> bool` | 执行一次比较。 |

语义细节：字段缺失时，除 `$exists: false`、`$ne`、`$nin` 外一律为假。类型不可比较（比如字符串和数字比大小）时为假，不能抛异常。布尔值不等于整数，`True` 不匹配 `1`。

### 5.11 `minivec/storage/wal.py`

记录格式（小端序）：

```
| 长度 uint32 | CRC32 uint32 | 负载（长度个字节）|
```

负载的内部格式由开发方决定，但必须能无损往返 float32 向量和 JSON 元数据。

```python
class WriteAheadLog:
    def __init__(self, path: str | Path, sync: bool = True) -> None
```

| 方法 | 作用 |
|---|---|
| `append(self, op: dict) -> int` | 追加一条操作记录，返回记录序号（从 1 递增）。`sync=True` 时写完调用 `os.fsync`。 |
| `replay(self, after_seq: int = 0) -> Iterator[tuple[int, dict]]` | 按顺序产出序号大于 `after_seq` 的记录。遇到长度不完整或 CRC 不符的记录时停止，不抛异常，这代表上次写入中途崩溃。 |
| `truncate_corrupt_tail(self) -> int` | 把文件截断到最后一条完整记录，返回丢弃的字节数。打开已有文件时自动调用。 |
| `reset(self) -> None` | 清空日志，快照完成后调用。序号不重置，继续递增。 |
| `last_seq` | 属性，最后一条完整记录的序号。 |
| `close(self) -> None` | 关闭文件。 |

操作记录的 `op` 字段取值：`"add"`、`"upsert"`、`"delete"`。

### 5.12 `minivec/storage/snapshot.py`

| 函数 | 作用 |
|---|---|
| `save_snapshot(dir_: Path, arrays: dict[str, np.ndarray], meta: dict) -> None` | 把数组写成 `.npz`，把 `meta` 写成 JSON。必须原子：先写到临时文件并 fsync，再用 `os.replace` 换名。任何时刻崩溃，目录里要么是完整的旧快照，要么是完整的新快照。 |
| `load_snapshot(dir_: Path) -> tuple[dict[str, np.ndarray], dict] | None` | 读取快照，没有快照返回 `None`。残留的临时文件要忽略并清理。 |
| `_atomic_write(path: Path, data: bytes) -> None` | 原子写单个文件。 |

`meta` 里必须有 `wal_seq`：生成快照时已经包含的最后一条 WAL 序号。

### 5.13 `minivec/collection.py`

```python
@dataclass(frozen=True)
class Hit:
    id: str
    distance: float
    metadata: dict | None
    vector: np.ndarray | None = None

class Collection:
    def __init__(self, name: str, dim: int, metric: str = "l2", index_type: str = "flat",
                 index_params: dict | None = None, path: str | Path | None = None) -> None
```

`path=None` 表示纯内存，不写任何文件。

| 方法 | 作用 |
|---|---|
| `open(cls, path) -> Collection` | 类方法。从目录恢复：读配置、加载快照、重放 `wal_seq` 之后的 WAL。 |
| `add(self, ids: list[str], vectors: np.ndarray, metadatas: list[dict | None] | None = None) -> None` | 新增。任一 ID 已存在或批内重复则抛 `ValueError`，整批不生效。先写 WAL 再改内存。 |
| `upsert(self, ids, vectors, metadatas=None) -> None` | 存在则替换向量和元数据，不存在则新增。 |
| `delete(self, ids: list[str] | None = None, filter: dict | None = None) -> int` | 按 ID 或按过滤条件删除，返回删除数量。两个参数必须且只能给一个。 |
| `get(self, ids: list[str], include_vectors: bool = False) -> list[Hit | None]` | 按 ID 取，不存在的位置返回 `None`，`distance` 填 0.0。 |
| `query(self, vectors: np.ndarray, k: int = 10, filter: dict | None = None, include_vectors: bool = False, **search_params) -> list[list[Hit]]` | 检索。`vectors` 可以是 `(d,)` 或 `(m, d)`，返回 m 个列表。结果不足 k 条时列表变短，不出现填充项。 |
| `count(self, filter: dict | None = None) -> int` | 满足条件的条数。 |
| `train(self, sample: np.ndarray | None = None) -> None` | 仅 IVF-PQ 需要。`sample=None` 时用已有数据训练。 |
| `flush(self) -> None` | 生成快照并清空 WAL。 |
| `close(self) -> None` | 调用 `flush` 并释放文件句柄。 |
| `info(self) -> dict` | 返回名字、维度、度量、索引类型、条数、索引参数。 |
| `_allowed_ids(self, filter: dict) -> set[int]` | 扫描元数据，返回满足过滤条件的内部 ID 集合。 |
| `_apply(self, op: dict) -> None` | 把一条操作应用到内存状态。正常写入和 WAL 重放都走这个函数，保证两条路径行为一致。 |
| `_next_internal_id(self) -> int` | 分配单调递增的内部 ID，删除后不复用。 |

IVF-PQ 集合在训练前写入的数据先放进一个内部的 Flat 缓冲区，可以正常检索，`train` 之后再迁入 IVF-PQ。

集合目录布局：

```
<path>/config.json      名字、维度、度量、索引类型和参数
<path>/snapshot.npz     索引 state_dict + ID 映射
<path>/snapshot.json    元数据 + wal_seq
<path>/wal.log
```

### 5.14 `minivec/db.py`

```python
class Database:
    def __init__(self, path: str | Path | None = None) -> None
```

| 方法 | 作用 |
|---|---|
| `__init__` | `path` 不为空时扫描目录，打开所有已有集合。 |
| `create_collection(self, name: str, dim: int, metric="l2", index_type="flat", index_params=None, exist_ok=False) -> Collection` | 名字只允许字母、数字、下划线、连字符，长度 1 到 64。已存在且 `exist_ok=False` 抛 `ValueError`。 |
| `get_collection(self, name: str) -> Collection` | 不存在抛 `KeyError`。 |
| `list_collections(self) -> list[str]` | 按字母序返回。 |
| `drop_collection(self, name: str) -> None` | 关闭并删除目录。 |
| `close(self) -> None` | 关闭所有集合。支持 `with` 语句。 |

### 5.15 `minivec/server/rwlock.py`

`class RWLock`：允许多个读者并发，写者独占。

| 方法 | 作用 |
|---|---|
| `read(self) -> ContextManager` | 读锁上下文。 |
| `write(self) -> ContextManager` | 写锁上下文。 |

要求写者优先：有写者在等待时，新来的读者要排队，避免写者饿死。

### 5.16 `minivec/server/schemas.py`

pydantic 模型：`CreateCollectionRequest`、`AddRequest`、`QueryRequest`、`DeleteRequest`、`HitModel`、`QueryResponse`、`CollectionInfo`、`ErrorResponse`。字段与 5.13 的方法参数一一对应，向量用 `list[list[float]]` 传输。

### 5.17 `minivec/server/app.py`

| 函数 | 作用 |
|---|---|
| `create_app(db_path: str | None = None) -> FastAPI` | 应用工厂。每个集合一把 `RWLock`。关闭时调用 `Database.close`。 |

| 方法 | 路径 | 作用 | 成功码 |
|---|---|---|---|
| GET | `/health` | 返回 `{"status": "ok"}` | 200 |
| GET | `/collections` | 列出集合名 | 200 |
| POST | `/collections` | 创建集合 | 201 |
| GET | `/collections/{name}` | 集合信息 | 200 |
| DELETE | `/collections/{name}` | 删除集合 | 204 |
| POST | `/collections/{name}/add` | 新增 | 200 |
| POST | `/collections/{name}/upsert` | 新增或替换 | 200 |
| POST | `/collections/{name}/query` | 检索 | 200 |
| POST | `/collections/{name}/delete` | 删除 | 200 |
| POST | `/collections/{name}/get` | 按 ID 取 | 200 |
| POST | `/collections/{name}/train` | 训练（IVF-PQ） | 200 |
| POST | `/collections/{name}/flush` | 落盘 | 200 |

错误映射：`ValueError` → 400，`KeyError` → 404，`RuntimeError` → 409，响应体统一为 `{"error": "..."}`。检索走读锁，其余写操作走写锁。

### 5.18 `minivec/cli.py`

| 命令 | 作用 |
|---|---|
| `minivec serve --path DIR --host H --port P` | 启动服务 |
| `minivec info --path DIR` | 打印各集合信息 |
| `minivec bench --n N --dim D --index TYPE --out FILE` | 跑基准测试并写出 JSON 报告 |

`main(argv: list[str] | None = None) -> int` 用 `argparse` 实现，返回退出码。

### 5.19 `minivec/bench/`

| 函数 | 位置 | 作用 |
|---|---|---|
| `make_clustered(n: int, dim: int, n_clusters: int = 50, seed: int = 0) -> np.ndarray` | datasets.py | 生成带聚类结构的 float32 数据：簇中心取标准正态，簇内加标准差 0.3 的噪声。 |
| `ground_truth(base: np.ndarray, queries: np.ndarray, k: int, metric: str) -> np.ndarray` | datasets.py | 用暴力法算真值近邻，返回 `(m, k)` 的行号。 |
| `recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float` | metrics.py | 逐行求交集大小除以 k，再取平均。忽略 `-1` 填充。 |
| `latency_percentiles(samples: list[float]) -> dict[str, float]` | metrics.py | 返回 p50、p95、p99，单位毫秒。 |
| `run_benchmark(index_type: str, n: int, dim: int, n_queries: int = 200, k: int = 10, index_params: dict | None = None, search_params: dict | None = None, seed: int = 0) -> dict` | run.py | 构建索引、检索、统计。返回构建耗时、recall@k、平均距离计算次数、QPS、延迟分位数。 |
| `sweep(index_type: str, n: int, dim: int, grid: dict[str, list]) -> list[dict]` | run.py | 对检索参数做网格扫描，得到召回率与计算量的权衡曲线数据。 |

### 5.20 补充约定

这一节与上文同等效力，上文没写清的地方以这里为准。

**索引层**

- `allowed` 里出现索引中不存在的 ID 时直接忽略。`allowed` 为空集合时返回全填充结果。
- 已删除的 ID 可以重新 `add`，重新加入后是一条全新的记录。
- 批量 `add` 的结果必须与按相同顺序逐条 `add` 完全一致。
- `kmeans` 返回的分配必须是相对于返回质心的最近分配，也就是最后一次更新质心后要重新分配一次。

**集合层**

- 没有元数据的记录在过滤时按空字典处理，`get` 和 `query` 返回的 `metadata` 为 `None`。
- 元数据入库和出库都要做深拷贝，调用方之后修改自己的字典不能影响库内数据。元数据必须能序列化成 JSON，否则抛 `ValueError`。
- `query` 的 `**search_params` 原样透传给索引的 `search`（HNSW 的 `ef`，IVF-PQ 的 `nprobe`、`rerank`）。IVF-PQ 集合训练前处于暴力检索状态，此时忽略这些参数，结果必须精确。
- `train` 对非 IVF-PQ 集合是空操作，不报错。`train` 之后新写入的数据直接进入 IVF-PQ 索引。
- 各里程碑对 `Collection` 的要求：M2 只需支持 `index_type="flat"` 且 `path=None`；M3 加上 `"hnsw"`；M4 加上 `"ivfpq"` 和 `train`；M5 加上 `path` 持久化和 `Collection.open`。
- 集合名字里的"字母"指 ASCII 字母，正则为 `^[A-Za-z0-9_-]{1,64}$`。

**HTTP 接口的请求体与响应体**

| 端点 | 请求体 | 成功响应体 |
|---|---|---|
| `GET /collections` | 无 | `{"collections": ["a", "b"]}`，按字母序 |
| `POST /collections` | `{"name", "dim", "metric"?, "index_type"?, "index_params"?}` | 与 `Collection.info()` 相同的字典 |
| `GET /collections/{name}` | 无 | `{"name", "dim", "metric", "index_type", "index_params", "count"}` |
| `DELETE /collections/{name}` | 无 | 空 |
| `POST .../add`、`.../upsert` | `{"ids": [...], "vectors": [[...]], "metadatas"?: [...]}` | `{"count": 写入条数}` |
| `POST .../query` | `{"vectors": [[...]], "k"?: 10, "filter"?: {...}, "include_vectors"?: false, "params"?: {...}}` | `{"results": [[{"id", "distance", "metadata", "vector"}]]}` |
| `POST .../delete` | `{"ids"?: [...], "filter"?: {...}}` | `{"deleted": 删除条数}` |
| `POST .../get` | `{"ids": [...], "include_vectors"?: false}` | `{"items": [命中对象或 null]}` |
| `POST .../train` | 可为空，或 `{"sample": [[...]]}` | `{"status": "ok"}` |
| `POST .../flush` | 无 | `{"status": "ok"}` |

`query` 请求里的 `params` 对应 `Collection.query` 的 `**search_params`。未要求返回向量时 `vector` 字段为 `null`。请求体缺少必填字段时返回 400 或 422 都可以，其余错误严格按 5.17 的映射。

**基准测试**

- `make_clustered` 和 `run_benchmark` 一律使用 `"l2"` 度量。`run_benchmark` 生成 `n + n_queries` 条数据，前 n 条入库，其余作查询。
- `latency_percentiles` 的输入单位是秒，输出是毫秒，键为 `"p50"`、`"p95"`、`"p99"`。
- `run_benchmark` 返回的字典至少包含 `"build_seconds"`、`"recall"`、`"avg_distance_computations"`、`"qps"`、`"latency_ms"`（即 `latency_percentiles` 的结果），并且整个字典必须能被 `json.dumps` 序列化。
- `sweep` 只构建一次索引，按 `grid` 各键取值的笛卡尔积依次检索，返回的每个字典至少包含 `"search_params"`、`"recall"`、`"avg_distance_computations"`，顺序与 `itertools.product` 一致。
- `minivec bench` 不带 `--out` 时把 JSON 打印到标准输出。

**收尾（M6）**

- `README.md` 放在项目根目录，不少于 1500 字符，要讲清三种索引、WAL 恢复机制，并附上实测的召回率数据。
- `pyproject.toml` 的 `[project.scripts]` 里声明 `minivec = "minivec.cli:main"`。

---

## 6. 里程碑与验收标准

每个里程碑单独验收。后一级验收时会把之前所有级的隐藏测试一起重跑，出现退化算作不通过。

| 级别 | 交付内容 | 关键验收点 |
|---|---|---|
| M1 基础 | distance、topk、base、flat | 与朴素实现逐元素对比；零向量、k 超长、并列距离、重复 ID；增删后结果仍精确 |
| M2 集合 | filter、collection（纯内存）、db | 全部过滤运算符和嵌套组合；缺失字段和类型不匹配的语义；带过滤检索与"先过滤再暴力"的结果一致；批量写入的原子性 |
| M3 HNSW | hnsw | 5000 条 32 维数据：`ef=100` 时 recall@10 ≥ 0.95，平均距离计算次数 ≤ 数据量的 25%；删除 30% 后召回率仍 ≥ 0.90 且不返回已删 ID；过滤检索结果全部满足过滤条件；state_dict 往返后结果完全一致；同 seed 两次构建结果一致 |
| M4 IVF-PQ | kmeans、pq、ivfpq | k-means 目标函数单调不增、无空簇；PQ 重构误差低于同码率随机码本；8000 条 32 维数据：不重排 recall@10 ≥ 0.55，`rerank=4` 时 ≥ 0.90；编码占用 ≤ 原始向量的 1/12 |
| M5 持久化与服务 | wal、snapshot、collection 落盘、server、cli | 关闭重开后数据一致；在 WAL 任意字节处截断后能打开，且恢复出的状态等于某个完整操作前缀；快照写到一半被打断后旧快照仍可用；全部 HTTP 端点和错误码；8 个线程并发读写不出现异常或脏读 |
| M6 基准与收尾 | bench、README、整体重构 | `minivec bench` 输出合法 JSON；HNSW 构建 5000 条 ≤ 120 秒；全部历史测试通过；README 含架构说明和实测数据；无禁用依赖 |

表中的阈值已经用一份参考实现在本机实测校准过：参考实现在同样的数据上召回率接近 1.0，距离计算次数约为数据量的 6% 到 15%，构建 5000 条约 40 秒。验收时实际使用的数据规模可能比表中小，但比例型阈值不变。

---

## 7. 开发方须知

这一节连同第 1 到 6 节发给 DeepSeek：

1. 一次只做当前里程碑，不要提前实现后面的内容。
2. `tests/` 下有公开测试样例，可以自己增补测试，但不能删改已有的。
3. 交付前自己运行 `pytest`，全部通过再结束。
4. 验收用的隐藏测试你看不到。验收失败时你只会收到失败用例的名字和断言信息。
5. 不得修改 `SPEC.md`，不得安装第 2 节之外的依赖。
6. 规格有歧义时，按最保守的理解实现，并在 `NOTES.md` 里记下你的假设。
7. 运行环境是 Windows + Python 3.10，依赖已经装好，不需要也不能再安装任何包。
8. 你只能通过提供的工具读写当前项目目录下的文件、运行测试和项目内的 Python 脚本。
9. 完成后用一段话总结你做了什么，然后停止调用工具。

---

## 8. 评测方案（不发给开发方）

### 8.1 流程

```
对每个里程碑 M1..M6：
    第 1 轮：发任务说明 → agent 开发 → 跑隐藏测试
    若未全过且轮数 < 3：
        把失败摘要发回 → agent 修复 → 再跑隐藏测试
    记录本级数据，git commit 并打标签
    若 3 轮后仍未通过：记为失败，带着现有代码继续下一级
```

失败摘要只包含用例名和断言信息，每条截断到 300 字符，不包含测试源码。

### 8.2 三类指标

**成功率**

| 指标 | 定义 |
|---|---|
| 首轮通过率 | 第 1 轮就全过的里程碑数 ÷ 6 |
| 最终通过率 | 3 轮内全过的里程碑数 ÷ 6 |
| 用例通过率 | 每级最终通过的隐藏用例数 ÷ 该级用例总数 |
| 退化次数 | 后一级导致前面已通过的用例失败的次数 |
| 违规次数 | 使用禁用依赖、改动规格或公开测试的次数 |

**效率**

| 指标 | 定义 |
|---|---|
| 每级 token | 输入、输出、缓存命中分别统计 |
| 每级成本 | 按实际计费换算成元 |
| 每通过用例成本 | 总成本 ÷ 最终通过的用例数 |
| 修复轮数 | 每级从首次提交到通过用了几轮 |
| 返工比例 | 修复轮改动的行数 ÷ 最终代码行数 |

**速率**

| 指标 | 定义 |
|---|---|
| 每级耗时 | 从发出任务到本级验收结束的墙钟时间 |
| 输出速度 | 输出 token ÷ 模型生成时间 |
| 有效产出 | 最终保留的代码行数 ÷ 总耗时（小时） |
| 工具调用数 | 每级 agent 发起的读写文件、运行命令的次数 |

### 8.3 我额外做的人工复核

自动测试之外，跑完后我会读代码检查四件事，并写进成绩单：

- HNSW 是否真的用了启发式选邻，还是偷换成了取最近 M 个
- `distance_computations` 是否如实统计，有没有绕过 `_dist`
- WAL 是否真的先写日志再改内存
- 有没有针对公开测试写死的特殊分支

### 8.4 产出

`report/scorecard.md`：每级的轮数、通过率、token、成本、耗时，卡住的位置和错误类型，以及一段总评。

---

## 9. 预算与停止条件

| 项 | 值 |
|---|---|
| 总上限 | 40 元（余额 49 元，留 9 元） |
| M1、M2 单级上限 | 各 3 元 |
| M3、M4、M5 单级上限 | 各 9 元 |
| M6 单级上限 | 5 元 |
| 单轮超时 | 40 分钟 |

单级花费到上限时立即终止本轮，按当时的代码验收。累计花费到 40 元时整个评测停止。

以下三项在正式开跑前需要确认，目前都还没做：

1. DeepSeek 的现行价格和可用模型名
2. agent 的具体接法（Claude Code 无头模式接 DeepSeek 的兼容接口，或自写一个工具循环）
3. 用参考实现校准第 6 节的阈值
