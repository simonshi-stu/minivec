# MiniVec

MiniVec 是一个从零实现的单机向量数据库，对标 Chroma / Qdrant 的核心子集：三种索引（暴力
检索 Flat、图索引 HNSW、倒排乘积量化 IVF-PQ）、字符串 ID 与元数据过滤、快照 + WAL 崩溃恢复、
FastAPI HTTP 服务，以及一套可复现的基准测试。除 `numpy`（以及服务端用到的 `fastapi` /
`uvicorn` / `pydantic`）之外不依赖任何现成的 ANN 或聚类库，HNSW、k-means、乘积量化全部手写。

## 安装

```bash
pip install -e .            # 核心：numpy
pip install -e ".[dev]"     # 加上 fastapi / uvicorn / pydantic / pytest / httpx
```

需要 Python 3.10 或更高版本。安装后会得到命令行入口 `minivec`。

## 快速开始

### Python API

```python
import numpy as np
from minivec import Database

db = Database("./data")                       # path=None 则纯内存
col = db.create_collection("docs", dim=32, metric="l2", index_type="hnsw",
                           index_params={"M": 16, "ef_construction": 200})
col.add(
    ids=["a", "b", "c"],
    vectors=np.random.default_rng(0).standard_normal((3, 32)).astype(np.float32),
    metadatas=[{"lang": "zh", "year": 2024}, {"lang": "en", "year": 2021}, None],
)
hits = col.query(vectors=query, k=5, filter={"year": {"$gte": 2020}},
                 include_vectors=False, ef=100)
for hit in hits[0]:
    print(hit.id, hit.distance, hit.metadata)
col.close()                                   # 落盘快照并清空 WAL
```

过滤表达式是一个字典：`{"lang": "zh"}`（等值）、`{"year": {"$gte": 2020, "$lt": 2025}}`
（同字段多条件取与）、`{"$and": [...]}`、`{"$or": [...]}`、`{"$not": {...}}`，支持的运算符是
`$eq $ne $gt $gte $lt $lte $in $nin $exists`。字段缺失时，除了 `$exists: false`、`$ne`、`$nin`
之外的条件一律为假；类型不可比较（字符串和数字比大小）时为假；布尔值与整数不互通。

### HTTP 服务

```bash
minivec serve --path ./data --host 127.0.0.1 --port 8000
```

主要端点（详细请求/响应体见 `SPEC.md` 第 5.20 节）：

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET / POST | `/collections` | 列出 / 创建集合 |
| GET / DELETE | `/collections/{name}` | 集合信息 / 删除集合 |
| POST | `/collections/{name}/add` `upsert` `query` `delete` `get` `train` `flush` | 读写数据 |

错误映射固定为 `ValueError → 400`、`KeyError → 404`、`RuntimeError → 409`，响应体统一是
`{"error": "..."}`。检索走读锁，写入走写锁；读写锁是写者优先的，有写者在等待时新读者会排队，
避免写者饿死。

### 命令行

```bash
minivec serve --path DIR --host H --port P   # 启动服务
minivec info  --path DIR                     # 打印各集合信息
minivec bench --n 5000 --dim 32 --index hnsw --out report.json   # 基准测试
```

`minivec bench` 不带 `--out` 时把 JSON 报告打到标准输出。

## 架构

```
        HTTP 客户端                 Python 调用方
             │                           │
   server/app.py (FastAPI)               │
   server/rwlock.py (读写锁)             │
             └────────────┬──────────────┘
                          ▼
                    db.Database              管理集合目录
                          │
                  collection.Collection      字符串 ID ↔ 内部 ID、元数据、过滤
                    │            │
         ┌──────────┘            └──────────┐
         ▼                                  ▼
   index.BaseIndex                    storage.WriteAheadLog
   ├ FlatIndex                        storage/snapshot.py
   ├ HNSWIndex
   └ IVFPQIndex ── kmeans / pq
         │
   distance.py / topk.py
```

分层规则：索引层只认识 `int64` 内部 ID 和 `float32` 向量，不知道元数据和字符串 ID 的存在；
集合层负责 ID 映射、元数据存储和过滤，把过滤结果以"允许的内部 ID 集合"传给索引；存储层只负责
字节的可靠读写；服务层只做参数校验、加锁和转发。距离越小越近，`ip` 度量取内积的负值，检索
结果不足 k 条时用 `-1`（ID）和 `np.inf`（距离）填充。

## 三种索引

### FlatIndex（暴力检索）

所有向量存在一个连续的 `(capacity, dim)` 矩阵里，追加时按倍增策略扩容（绝不整体 `vstack`），
删除时把被删行与最后一行交换后缩短，保证矩阵始终紧凑。检索用向量化的 `pairwise` 一次性算出
距离矩阵，再用 `np.argpartition` 做 top-k（并列距离按下标小的优先）。因为它是逐元素精确的，
Flat 的结果就是其他索引的召回率真值基准。

### HNSWIndex（图索引）

按 HNSW 论文从零实现：

- 每个节点按 `floor(-ln(U) / ln(M))` 抽最高层，第 0 层的邻居上限是 `2*M`，其余层是 `M`；
- 插入时从入口点贪心下降到新节点的层，再对每层做 `ef_construction` 宽的束搜索（候选小顶堆 +
  结果大顶堆），用论文算法 4 的**启发式**选邻——按距离从近到远遍历候选，只有当候选到查询点比到
  所有已选邻居都近时才选入，而不是简单取最近的 M 个——然后双向连边，邻居超限时重新裁剪；
- 删除是墓碑：节点留在图里参与路由但不出现在结果中，入口点被删时换成层数最高的未删节点；
  墓碑比例超过 30% 可以调用 `compact()` 用剩余向量重建整张图；
- 检索可用 `ef=` 覆盖 `ef_search`（实际取 `max(ef, k)`）；带过滤检索时，如果 `allowed` 小于
  有效向量数的 5% 就直接对允许集合暴力检索，否则在图上搜索、按需放大 ef，不被允许的节点照常
  参与路由但不进结果；
- 所有距离计算都经过 `_dist`，`stats["distance_computations"]` 统计的就是"查询到向量"的
  距离计算次数，用来衡量索引效率。

### IVFPQIndex（倒排 + 乘积量化）

先用 k-means 训练 `nlist` 个粗质心，把每个向量分到最近的倒排表，只对**残差**（向量减去粗质心）
做乘积量化：`dim` 维切成 `m` 段、每段 `2**nbits` 个质心，于是每条向量只占 `m` 个字节。
检索时先选最近的 `nprobe` 个倒排表，用残差 ADC 查找表（`(m, 2**nbits)`，第 `(i, j)` 项是查询
第 i 段到第 i 个码本第 j 个质心的平方 L2）配合 numpy 花式索引一次算出近似距离，合并后取 top-k；
`rerank > 0` 时先取 `k * rerank` 个候选再用原始向量精确重算（要求 `keep_raw=True`）。
`memory_bytes()` 报告 `codes` / `raw` / `centroids` 三部分的字节数。

k-means 用 k-means++ 初始化（`seed` 可复现），分配分块计算（单块不超过 4096 行），出现空簇时
用当前误差最大的点重置，并在最后一次更新质心后重新分配，保证返回的分配相对于返回的质心是最近的。

## 持久化：快照 + WAL

集合目录布局：

```
<path>/config.json      名字、维度、度量、索引类型和参数
<path>/snapshot.npz     索引 state_dict + ID 映射
<path>/snapshot.json    元数据 + wal_seq
<path>/wal.log          预写日志
```

**写入路径**是 `Collection.add` → 先写 WAL 并 `os.fsync` → 再改内存中的索引和元数据。WAL 的
每条记录是 `| 长度 uint32 | CRC32 uint32 | 负载 |`（全部小端序），负载里无损保存 `float32`
向量与 JSON 元数据，序号从 1 递增。因此进程在"写完日志、还没改内存"的瞬间崩溃，恢复后这条操作
依然会被重放，不会丢数据；反过来如果日志写到一半崩溃，恢复时遇到长度不完整或 CRC 不符的记录就
停下（`truncate_corrupt_tail` 会把文件截断到最后一条完整记录），恢复出的状态一定等于某个完整
操作前缀。

**恢复路径**是 `Collection.open` → 读 `config.json` → 读最新快照 → 重放 `wal_seq` 之后的
WAL 记录。正常写入和 WAL 重放共用同一个 `_apply`，两条路径的行为严格一致。快照是原子的：
`save_snapshot` 先写临时文件并 `fsync`，再用 `os.replace` 换名，所以任何时刻崩溃，目录里要么是
完整的旧快照，要么是完整的新快照；`load_snapshot` 会忽略并清理残留的临时文件。`flush()` 生成
快照并把 WAL 截断（序号不重置，继续递增），`close()` 相当于 `flush()` 加释放句柄。

## 基准测试

`minivec/bench/` 提供：`make_clustered`（簇中心标准正态、簇内噪声标准差 0.3 的合成数据）、
`ground_truth`（暴力真值）、`recall_at_k`、`latency_percentiles`（输入秒、输出毫秒）、
`run_benchmark` 和 `sweep`（只建一次索引，按 `itertools.product` 顺序扫检索参数）。

下面是在本机实测的数据：`n = 5000`、`dim = 32`、`n_queries = 200`、`k = 10`，全部使用
`"l2"` 度量与 `make_clustered` 数据（`seed = 0`，簇数 50）。

| 索引 | 检索参数 | 构建耗时 | recall@10 | 平均距离计算次数 | QPS | 延迟 p50 / p99 (ms) |
|---|---|---|---|---|---|---|
| flat | — | 0.01 s | 1.000 | 5000（100% of n） | 436 | 2.13 / 3.89 |
| hnsw | `ef=10` | 40.0 s | 0.953 | 150（3.0%） | — | — |
| hnsw | `ef=32` | 40.0 s | 0.9995 | 222（4.4%） | — | — |
| hnsw | `ef=100` | 40.0 s | 1.000 | 381（7.6%） | 367 | 2.61 / 4.29 |
| ivfpq | `nprobe=8, rerank=0` | 12.0 s | 0.751 | 740（14.8%） | — | — |
| ivfpq | `nprobe=8, rerank=4` | 12.0 s | 0.9995 | 780（15.6%） | — | — |
| ivfpq | `nprobe=16, rerank=4` | 12.0 s | 0.9995 | 1442（28.8%） | — | — |

几点说明：

- HNSW 用 `ef=100` 时召回与暴力检索持平，而距离计算次数只有数据量的 7.6%；即使 `ef=10`
  也有 0.95 的召回，只算了 3% 的距离。
- IVF-PQ（`nlist=64`、`m=8`、`nbits=8`）每条向量只占 8 个字节，相对 `dim=32` 的
  `float32` 原始向量（128 字节）压缩到 1/16；不加 `rerank` 召回 0.75，`rerank=4` 就回到
  0.9995。
- 三种索引在同一个 `run_benchmark` 里对比，报告字段包含 `build_seconds`、`recall`、
  `avg_distance_computations`、`qps`、`latency_ms`（p50/p95/p99），整个字典可直接
  `json.dumps`。

## 测试

```bash
pytest -q                    # 全部测试
pytest tests/test_public_m6.py -q
```

`tests/` 下除了公开样例外还有各里程碑的补充测试（距离与 top-k 的逐元素对比、过滤语义、
HNSW 召回率与距离计算次数、k-means 单调性、PQ 重构误差、WAL 任意字节截断、快照原子性、
HTTP 全部端点与 8 线程并发读写、CLI 等）。

## 假设与限制

规格书没写清的地方一律按最保守的方式实现，判断与假设全部记录在 `NOTES.md` 里，例如：距离
函数内部用 `float64` 计算、`cosine` 度量下零向量的距离记为 1.0、元数据出入库都做深拷贝、
IVF-PQ 训练前的数据先进内部暴力缓冲区、`stats["distance_computations"]` 也把构图阶段实际
算过的距离计入（检索前 `reset_stats` 即可只看检索开销）。
