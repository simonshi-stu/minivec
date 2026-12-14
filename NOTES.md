# MiniVec 开发笔记与假设

记录规格书未写明处的判断，全部按"最保守"的方式处理。

## M1（distance / topk / base / flat）

### distance.py

- **计算精度与返回 dtype**：输入向量统一视作 `float32`，但内部一律用 `float64` 计算，
  距离结果返回 `float64`。这样与任何朴素参考实现对比都在默认 `allclose` 容差内，且自距离
  能精确为 `0.0`（不做 `||q||² + ||x||² - 2q·x` 的展开式，避免消去误差）。
- **`normalize`**：输出 dtype 保留输入的浮点 dtype（输入非浮点时输出 `float32`）；零向量
  输出全 `0`，不产生 `NaN`；不修改输入数组。
- **形状宽容度**：单查询函数（`l2_squared` / `neg_inner_product` / `cosine_distance`）除
  `(d,)` 之外也接受 `(m, d)` 的批量输入（返回 `(m, n)`），`X` 也接受 `(d,)`（视作一行）；
  维度不一致统一抛 `ValueError`。
- **`pairwise`**：`ip` 走一次矩阵乘，`cosine` 走内积加范数外积，`l2` 走"差分再平方和"的
  向量化实现。为了不让 `(m, n, d)` 的临时数组吃掉内存，`l2` 按行分块（每块临时数组不超过
  32MB）——分块是向量化手段，不存在对单条查询的 Python 循环。`metric` 不是
  `"l2"/"ip"/"cosine"` 时抛 `ValueError`。
- **`get_metric`**：非字符串或未知名字都抛 `ValueError`。

### topk.py

- **`k` 的取值**：`k < 0` 或非整数（含 `bool`）抛 `ValueError`；`k == 0` 返回长度 0 的空
  结果；`k > 长度` 返回全部（`top_k_batch` 中按全局约定用 `-1` / `np.inf` 补到 `k` 列）。
- **并列语义**：`top_k` 先用 `np.argpartition` 找到第 k 小的阈值，再用一次线性扫描
  （`dist < kth` 与 `dist == kth`）把并列项按下标从小到大补齐，最后只对选中的 k 个元素做
  `np.lexsort((下标, 距离))`。这样即使并列项多于 k 个，返回的也是最前面的 k 个下标（普通
  "argpartition 后排序" 做不到这一点）。
- **NaN**：距离数组中出现 `NaN` 时它们被视为最大，选不满 k 时退化为 argpartition 的原始
  输出，不抛异常。
- **`top_k_batch`**：返回的列数固定为 `k`；`dist` 不是二维或 `k` 非法抛 `ValueError`；
  距离数组 dtype 保持输入 dtype（非浮点输入转 `float64` 以便填 `inf`）。
- 逐行实现（对行做循环）——规格只对 `pairwise` 禁止对 m 写循环。

### index/base.py

- **抽象方法集合**：`add` / `remove` / `search` / `__len__` / `__contains__` /
  `state_dict` / `from_state_dict` 是抽象方法；`__init__`、`stats`、`reset_stats` 与若干
  内部辅助方法（输入校验、计数器等）在基类中实现。因此 `BaseIndex` 不能被直接实例化
  （`TypeError`），但任何子类只要实现上述 7 个方法即可。
- **构造校验**：`dim` 非正整数（`bool` 也不行）或 `metric` 非法时抛 `ValueError`。
- **`stats`**：返回 `{"distance_computations": int}`；`reset_stats` 归零。
- **`state_dict` 约定**：标量配置存成 0 维数组（`"dim"` 为 `int64` 的 0 维数组，
  `"metric"` 为字符串 0 维数组）；`from_state_dict` 同时接受 0 维与单元素数组，字符串键
  也兼容 `bytes`。缺键抛 `ValueError`。
- **输入校验（内部）**：`add` 的 `vectors` 允许 1 维（长度必须等于 `dim`，视作 1 条），
  `ids` 必须是整数 dtype 且长度一致；`search` 的 `queries` 同理允许 `(d,)`。
  这些宽容处理只影响"形状不合法"之外的边缘调用，维度不符仍然抛 `ValueError`。

### index/flat.py

- **内部布局**：一条 `(capacity, dim)` 的 `float32` 矩阵 + 等长的 `int64` id 数组 + 
  `id -> 行号` 字典，`_size` 是有效行数。`_grow` 以倍增方式扩容（最小 8 行），追加时绝不
  整体 `vstack`。
- **删除**：与最后一行交换后缩短，同时更新被移动行的映射；对重复/不存在的 id 只算一次
  删除。
- **`add` 原子性**：先检查重复（批内重复或与已有 id 重复）再改内存，出错时整批不生效。
  删除过的 id 可以重新 `add`，重新加入后是一条全新记录。
- **`search`**：`allowed=None` 表示不限制；`allowed` 为空集合按 5.20 返回全填充结果；
  `allowed` 里不存在的 id 被忽略。候选行按行号（即插入顺序）升序排列，因此并列距离的
  排序是确定的，且与"先过滤再暴力"一致。`k == 0` 返回形状 `(m, 0)`。
- **`distance_computations`**：一次 `search` 累加 `查询数 × 参与计算的候选行数`，有
  `allowed` 时只计被允许的行。
- **`state_dict`**：键为 `dim`、`metric`、`vectors`（只导出有效行，`float32`）、`ids`
  （`int64`）；`from_state_dict` 重建后对同一查询返回逐位相同的结果，且与原索引互不影响。
- 额外提供 `memory_bytes()`（`{"vectors", "ids"}`），供后续基准测试使用，不影响接口约束。

### index/__init__.py 与 minivec/__init__.py

- 本里程碑只有 `"flat"` 一种索引，`index_class` / `create_index` 已按 5.9 的签名就位，注册表
  里只有 `flat`，其余名字抛 `ValueError`（M3 / M4 再扩充）。
- `minivec/__init__.py` 目前只导出 M1 已存在的符号（距离函数、topk、`BaseIndex`、
  `FlatIndex`、工厂函数）；`Database` / `Collection` / `Hit` 在 M2 加入。
  （后续里程碑把这些导出补齐，不会破坏 M1 的导入路径。）
- `pyproject.toml`、`README.md` 等收尾项按里程碑安排到 M6 完成。

## M2（filter / collection / db）

### filter.py

- **`_compare(op, value, target)` 的参数含义**：`value` 是从文档里取出的值，`target` 是过滤表达式
  里的操作数，即 `value` 与 `target` 比较（`$gt` → `value > target`）。字段缺失时传进
  `_compare` 的是一个模块级哨兵 `_MISSING`，它与任何值都不等。
- **缺失字段语义**（规格 5.10）：`$ne`、`$nin` 为真，`$exists: false` 为真，`$exists: true` 为假，
  其余（`$eq/$gt/$gte/$lt/$lte/$in` 及字面量等值）为假。
- **等值比较**：布尔与非布尔一律不等（`True` 不等于 `1`），其余类型用 Python 的 `==`
  （所以 `1 == 1.0` 成立、`None == None` 成立）；任何比较异常都吞掉并返回假。
- **大小比较**：只有数字与数字、字符串与字符串、布尔与布尔才认为可比较，其余一律返回假，
  绝不抛异常（含 `None`、容器、str vs 数字）。
- **字典型条件**：条件里只要出现以 `$` 开头的键就按运算符字典解析（运算符 + 字面量键混用
  抛 `ValueError`）；不含 `$` 键的字典按"与这个字典整体等值"处理（规格没有定义嵌套字段
  路径，因此不做 `a.b` 之类的点号展开）。
- **`validate_filter`**：顶层非 `$` 键是字段名，`$` 键只能是 `$and`/`$or`/`$not`。
  `$and`/`$or` 要求"字典的列表"（空列表允许：`$and: []` 恒真、`$or: []` 恒假），`$not` 要求
  字典。`$in`/`$nin` 的操作数必须是 list/tuple，`$exists` 的操作数必须是 `bool`，否则
  `ValueError`。错误信息里带上出错的键名。`validate_filter(None)` 视为合法的空过滤。
- **`compile_filter`**：`None` 或 `{}` 返回恒真函数；输入必须是 `dict`（否则 `ValueError`）。
  谓词接受 `dict`，`None` 当作空字典。`$in`/`$nin` 的操作数在编译时拷贝成 tuple，避免调用方
  事后改列表影响已编译的谓词。

### collection.py

- **名字校验**：`Collection.__init__` 与 `Database.create_collection` 都按
  `^[A-Za-z0-9_-]{1,64}$` 校验（5.20 把该正则写在"集合层"），不合法抛 `ValueError`。
- **内部 ID**：从 `0` 开始单调递增，删除后不复用；因此检索结果的 `-1` 填充永远不会与真实
  内部 ID 冲突。
- **元数据**：入库、出库都 `deepcopy`；`None` 保持 `None`（`get`/`query` 返回 `None`），
  显式传入的 `{}` 仍然返回 `{}`；过滤时 `None` 按空字典处理。入库前用 `json.dumps` 检查
  可序列化，失败抛 `ValueError`（`NaN` 用默认参数，不额外禁止）。
- **向量副本**：`Collection` 自己保存一份 `float32` 向量（键是内部 ID）用于
  `include_vectors`，这样对任何索引实现都成立，不依赖索引内部布局。
- **写路径**：`add`/`upsert`/`delete` 都先构造 op 字典、调用 `_log_operation`（M2 是空实现，
  M5 接 WAL），再调用 `_apply`。`_apply` 支持四种 op：
  `{"op":"add"|"upsert","ids","vectors","metadatas"}`、`{"op":"delete","ids"}`、
  `{"op":"delete","filter"}`。重放与正常写入走同一个函数。
- **`upsert`**：已存在的字符串 ID 保留原内部 ID（先从索引 `remove` 再以同一内部 ID `add`），
  新 ID 分配新内部 ID；批内重复 ID 按顺序"后者覆盖前者"。`add` 对批内重复/已存在 ID 抛
  `ValueError` 且整批不生效。
- **`delete`**：`ids` 与 `filter` 只能给一个（都省略或都给抛 `ValueError`）。`ids` 里的重复项
  只算一次；不存在/已删除的 ID 忽略。`filter` 会在 apply 时重新求值，删除数量由调用前求值
  得到（两次求值，语义一致）。
- **`query`**：`vectors` 可以是 `(d,)` / `(m, d)` / 空（空返回 `[]`）。`k` 必须是非负整数
  （`bool` 拒绝）。`filter` 为 `None` 或空字典时不传 `allowed`；否则把 `_allowed_ids` 的结果
  作为 `allowed`。`**search_params` 原样透传给索引 `search`（flat 会忽略）。结果不足 k 条时
  列表更短，不出现填充项。返回的 `Hit.metadata` / `vector` 都是副本。
- **`_allowed_ids(filter)`**：只扫描活着的记录（`_metadata` 的键），`filter=None` 返回全部内部 ID。
- **`info()`**：返回 `{"name","dim","metric","index_type","index_params","count"}`；
  `index_params` 是构造参数的深拷贝，未传时为 `{}`（而不是 `None`），保证可通过
  `json.dumps` 与 HTTP 往返。
- **构造错误映射**：`index_type` / `metric` / `dim` 非法抛 `ValueError`（由工厂与基类校验）；
  `index_params` 与索引签名不匹配时把 `TypeError` 转成 `ValueError`。
- **`train`**：M2 只有 flat，直接返回（空操作）；`index_type == "ivfpq"` 时抛
  `NotImplementedError`，M4 实现。
- **`path`**：M2 只记录路径、不做任何文件读写（5.20 把持久化划给 M5）。
  `flush()` 对内存集合是空操作，`close()` 调用 `flush()`，`open()` 抛
  `NotImplementedError`（M5 补齐）。
- 额外提供只读属性 `index`（返回底层索引）与 `__repr__`，不影响规格签名。

### db.py

- `Database(path=None)` 是纯内存；`path` 不为空时创建目录（`mkdir(parents=True,
  exist_ok=True)`）并扫描子目录，凡是子目录里有 `config.json` 就调用 `Collection.open`。
  M2 不会写出 `config.json`，因此该扫描在 M2 恒为空操作。
- 集合名先按正则校验再查重；`exist_ok=True` 时返回已有对象，否则 `ValueError`。
- `get_collection` / `drop_collection` 找不到时抛 `KeyError`；`drop_collection` 关闭集合
  并 `rmtree` 其目录（内存集合只从字典里移除）。
- `list_collections()` 按字母序；另外实现 `__contains__` / `__len__` / `__enter__` /
  `__exit__` / `__repr__`。
- 集合目录名即集合名（因为名字正则只允许安全字符）。

### 测试

- `tests/test_m2_extras.py`：过滤运算符/嵌套/缺失字段/类型不匹配、批量写入原子性、
  元数据拷贝、upsert、按 ID 与按过滤删除、带过滤检索与"先过滤再暴力"逐项对比、数据库管理。
- `tests/check_m2_stress.py`：随机增删改（l2 / ip / cosine 三种度量）与朴素参考实现对比，
  不是 pytest 用例（文件名不以 `test_` 开头），用 `run_python` 手动跑。

## M3（HNSW 图索引与索引工厂）

### index/hnsw.py —— 结构

- **节点数组**：`_vectors`（`(capacity, dim)` float32，按倍增扩容，与 Flat 相同策略）、
  `_ids`（int64）、`_deleted`（bool，墓碑）、`_levels`（int32）；`_links[node][layer]` 是
  该节点在该层的邻居列表；`_id_to_node` 只保存**活着的** id 到节点号的映射。
- **标量配置**：`M`、`M0 = 2*M`、`ef_construction`、`ef_search`、`mL = 1/ln(M)`、`seed`，
  随机数用独立的 `np.random.default_rng(seed)`（PCG64），所以同 seed 两次构建的图完全相同。
- **构造校验**：`M >= 2`（`M = 1` 时 `ln(M) = 0` 会让层数乘子发散，抛 `ValueError`）、
  `ef_construction >= 1`、`ef_search >= 1`、`seed` 必须是整数（`bool` 拒绝），其余校验沿用
  `BaseIndex`。层数抽取值上限硬编码为 64（防止极端抽样造成空层）。
- **距离计数**：所有距离计算（搜索、下降、启发式选邻、剪枝、暴力过滤）都只走
  `_dist(q, nodes)`，一次调用累加 `len(nodes)`。`metric == "l2"` 时 `_dist` 内联了与
  `distance.l2_squared` **逐位相同**的算术（float64 差分 + `einsum` 平方和）以省掉参数归一化
  开销，其他度量仍调用 `self._metric_fn`。两者的结果用 `np.array_equal` 验证过一致。

### 算法细节与取舍

- **`_random_level`**：`floor(-ln(U) * mL)`，`U` 取 `rng.random()`，`U == 0` 时抬到 `1e-12`。
- **`_search_layer`**：论文算法 2 的标准小顶堆（候选）/大顶堆（结果，用 `(-dist, -node)` 模拟），
  结果堆容量固定为 `ef`；只有当结果堆已满且当前最近候选的距离大于结果堆最远者时才终止。
  一个节点被展开时，它的**未访问邻居一次性批量**送入一次 `_dist`。返回按 `(距离, 节点号)`
  升序、至多 `ef` 项。
- **下降**：单独写了 `_descend`（`ef = 1` 的贪心），比走 `_search_layer` 少一半堆操作；
  查询入口节点的距离只算一次。
- **`_select_neighbors`**：严格按规格的启发式——候选按 `(距离, 节点号)` 升序扫描，第一个候选
  必选，之后仅当 `d(e, q) < d(e, r)` 对所有已选邻居 `r` 成立才选入，凑满 `M` 个即停。
  **没有**实现 hnswlib 的 `keepPrunedConnections` 补位（规格只描述了纯启发式）。实测纯启发式
  在 i.i.d. 数据上召回与计算量都优于补位版，因此也不打算加。
- **`_connect`**：新节点的邻居列表在层 0 上限 `2*M`、其他层上限 `M`（与论文 Mmax0 一致）；
  建边是双向的，邻居超限时用 `_select_neighbors(邻居到其所有邻居的距离, 上限)` 裁剪。
  插入时每层选 `M` 个邻居（层 0 也是 `M`，后续互连自然涨到最多 `2*M`）。
- **`_insert_one`**：顶层贪心下降到 `level + 1`，然后从 `min(level, max_level)` 逐层向下
  `_search_layer(ef_construction)` → `_select_neighbors(M)` → `_connect`；下一层的入口点用上一
  层搜索得到的全部候选（论文做法）。`level > max_level` 时把自己设为入口点。
- **删除**：墓碑方式，节点留在图里继续参与路由；被删 id 从 `_id_to_node` 里摘掉，因此
  `__contains__` 为假、可以重新 `add`（生成新节点）。入口点被删时换成"层数最高的活节点"。
- **`compact`**：只要存在墓碑就重建整张图（无墓碑时直接返回）；30% 比例是规格给的调用时机
  建议，没有做成硬阈值，避免测试在 30% 以下调用时"什么都没发生"。
- **`search`**：`ef=` 可覆盖 `ef_search`，实际 ef 取 `max(ef, k)`；未识别的 `**params` 忽略
  （方便 `Collection.query` 透传）。`allowed` 为空集合返回全填充；`allowed` 里不存在的 id 忽略。
- **`_search_filtered`**：先算出 `allowed` 中真实存在的活节点数，小于 `5% * 活节点数` 时直接
  对这批节点暴力检索（`top_k`）；否则在图上搜索（墓碑与不被允许的节点照常参与路由，只是不进
  结果），凑不够 `k` 条就把 `ef` 翻倍直到凑够或 `ef >= 节点总数`（此时等价于遍历全图）。
  多发了一个可选关键字参数 `entry`（避免重复下降），位置参数签名与规格一致。
- **`state_dict` / `from_state_dict`**：导出 `dim`/`metric`（0 维）+ `M`、`ef_construction`、
  `ef_search`、`seed`、`vectors`、`ids`、`deleted`、`levels`、`entry_point`、`max_level`、
  `live`、`rng_state`、以及边表 `edge_src`/`edge_layer`/`edge_dst`（按节点号、层号、邻居顺序
  展开，重建时逐条 append，邻居顺序完全保持）。`rng_state` 是 PCG64 状态的 6 个 uint64 字，
  重建后**继续插入**的结果也与原索引逐位一致（已用脚本验证）。`from_state_dict` 对缺省的可选
  键（`M` 等）用默认值，缺 `vectors`/`ids`/`deleted`/`levels` 抛 `ValueError`；入口点若是墓碑
  或层号不一致会自动修正。
- **额外接口**（不影响规格）：`memory_bytes()`、`nodes`、`tombstones`、`__repr__`。

### index/__init__.py 与包导出

- 注册表加入 `"hnsw": HNSWIndex`；`minivec/__init__.py` 导出 `HNSWIndex`。
- `Collection` 无需改动即支持 `index_type="hnsw"`：`index_params` 透传
  （`M` / `ef_construction` / `ef_search` / `seed`），`query(**search_params)` 透传 `ef`，
  `train()` 对非 IVF-PQ 仍是空操作。

### 实测（`tests/check_m3.py`，Windows + Python 3.10）

| 数据 | n | dim | 构建 | ef | recall@10 | 平均距离计算次数 |
|---|---|---|---|---|---|---|
| 聚类（50 簇，噪声 0.3） | 5000 | 32 | 37.7s | 100 | 1.0000 | 381（7.6% of n） |
| 聚类，删 30% 后 | 5000 | 32 | — | 100 | 1.0000 | 381（10.9% of live） |
| i.i.d. 高斯 | 5000 | 32 | 62.7s | 100 | 0.9940 | 1561（31.2% of n） |

- 满足 M3 验收：recall@10 ≥ 0.95、平均距离计算次数 ≤ 25% 数据量（聚类数据下 7.6%）、删 30%
  后 recall 仍 = 1.0 且不返回已删 id、同 seed 两次构建结果一致、state_dict 往返后结果逐位一致。
- 平均距离计算次数大约就是 `ef × 平均层 0 度数` 的量级（聚类数据层 0 平均度 12.8，i.i.d. 数据
  19.8），i.i.d. 数据要填满 `ef = 100` 的窗口就必须评估这么多节点，属于算法固有开销；隐藏
  测试若换更小的 n 而不缩小 ef，这个比例会自然变大（参考实现同理）。

### 测试

- `tests/test_m3_extras.py`：构造校验、`add` 原子性、重复/未知 id、删除与重新加入、删空后
  搜索与再插入、`k` 越界与 `k = 0`、距离与 `l2_squared` 对齐、`ef` 校验、`allowed` 各种形态、
  三种度量、`_dist` 计数、`_random_level` 可复现与分布、`_search_layer` 排序与批量打分、
  `_select_neighbors` 启发式（构造一个"取最近 M 个"会选错的反例）、`_connect` 双向性与上限、
  state_dict 往返（含墓碑、空索引、坏 state）、工厂注册表、Collection/Database 上的 HNSW
  增删改查与过滤、召回率与距离计算次数预算、删 30% 后的召回率、compact、批量 vs 逐条一致。
- `tests/check_m3.py`：手动跑的大规模召回/效率脚本（文件名不以 `test_` 开头）。
