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
