# Evidence Selection using Greedy and Dynamic Programming

算法课程第五次大作业。已完成 Stage 1 数据预处理、Stage 2 三种算法及基础单元测试、Stage 3 真实小实例 DP 枚举验证；尚未进行正式 benchmark，不包含实验报告。

## 环境和运行

Python 3.9+，仅使用标准库，无需安装第三方依赖。

从项目根目录执行：

```sh
mkdir -p data
curl -fL --retry 3 'https://huggingface.co/datasets/RAGLAB/data/resolve/main/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json' -o data/hotpot_dev_distractor_v1.json
python3 -m src.preprocess
python3 -m unittest discover -s tests -v
```

数据来源为 [HotpotQA 官网](https://hotpotqa.github.io/) 的 **Dev set (distractor)**。
官网原始下载链接为 `https://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json`；[官方仓库](https://github.com/hotpotqa/hotpot) 也列出同路径 HTTP 地址：
`http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json`。
数据许可证为 CC BY-SA 4.0。

实际文件由用户通过 [RAGLAB Hugging Face 镜像](https://huggingface.co/datasets/RAGLAB/data/resolve/main/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json)
手动下载至 `data/hotpot_dev_distractor_v1.json`；上述命令使用该实际来源。
此前官方 HTTP/HTTPS 主机在当前环境中无法解析。

2026-11-26 本地完整性实测：

- 文件大小：46,320,117 字节。
- SHA-256：`4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea`，与用户提供的官方原始文件记录一致。
- JSON 题目总数：7,405。

可从项目根目录复核（任何断言失败都会报错）：

```sh
python3 - <<'PYTHON'
import hashlib
import json
from pathlib import Path
raw = Path('data/hotpot_dev_distractor_v1.json').read_bytes()
assert len(raw) == 46320117
assert hashlib.sha256(raw).hexdigest() == '4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea'
assert len(json.loads(raw)) == 7405
print('Integrity checks passed')
PYTHON
```

## 文件用途

- `data/`：存放原始数据，Git 忽略数据文件；`.gitkeep` 保留目录。
- `src/__init__.py`：Python 包标识。
- `src/preprocess.py`：数据结构、分词、关键词提取、顺序展开、mask 编码和命令行入口。
- `tests/test_preprocess.py`：使用合成数据检查预处理规则及标注隔离。
- `src/algorithms.py`：统一不可变结果类型及三种预算内关键词覆盖算法。
- `tests/test_algorithms.py`：人工用例验证算法、并列规则及回溯。
- `src/validate_dp.py`：固定真实小实例的独立子集枚举及 DP 一致性检查入口。
- `tests/test_validate_dp.py`：枚举规则、并列最优集合及失败检测测试。
- `results/dp_validation.json`：真实验证实例、逐预算结果和全部检查项，不含评测标注。
- `results/sample_ids.json`：原始顺序前 100 题的 ID。
- `results/preprocess_output.txt`：本次真实预处理的完整控制台输出。
- `report/`：仅保留空目录供后续使用，当前没有报告。
- `.gitignore`：忽略原始数据、Python 缓存、虚拟环境和 macOS 文件。

## 预处理规则与接口

读取 JSON 后严格使用 `records[:100]`，不排序、不随机抽样、不过滤。
HotpotQA 的 context 已是句子列表，直接逐段逐句展开，不再次切句。
index 从 0 连续编号；sentence_id 在每段内从 0 编号。

问题和标题、句子都在分词时转为小写，以 `[A-Za-z0-9]+` 匹配。
原始 question、title、sentence 保留原文，方便输出完整问题和与评测标题对齐；
所有匹配和计算只使用小写 token。
问题关键词严格使用题目给定的停用词表，过滤长度小于 3 的非纯数字词，
按首次出现顺序去重，最多保留 12 个。
单元 length 为 `title + ' ' + sentence` 的 token 总数（保留重复词）；
覆盖关键词按问题关键词顺序记录，关键词第 j 位对应 `1 << j`。

`SelectionInput` 仅有 `_id`、question、keywords、evidence_units。
`build_selection_input` 仅接受 `_id`、question、context 三个参数，
不接收完整原始记录或评测标注。
`EvaluationReference` 独立保存 `_id`、answer、supporting_facts。
`preprocess_records` 返回两个独立列表，未来算法只能接收前者中的 SelectionInput。
数据类使用 frozen dataclass，集合字段使用 tuple，防止共享可变标注。

入口打印总题数、选取数、首尾 ID、候选数量的最小/最大/平均值、关键词数量的
最小/最大/平均值及频数分布、第一题完整问题和关键词、前三个证据单元详情，
并保存和打印 `results/sample_ids.json` 的绝对路径。

## 验证状态

Stage 1 预处理测试：10 项通过。
覆盖分词、大小写、精确停用词、短词和数字、去重顺序、12 词上限、标题长度与匹配、
句子编号、候选顺序、mask、标注隔离，以及前 100 条原始顺序。

真实数据预处理已运行成功，独立核对保存的 ID 与原始 JSON 前 100 条完全一致，
并核对全部 100 题候选顺序、句子编号、长度、关键词和 mask。
原始数据路径受 `.gitignore` 排除，不提交 Git。

| 实测项目 | 结果 |
| --- | --- |
| 原始题目总数 | 7405 |
| 实际选取数 | 100 |
| 第一题 ID | 5a8b57f25542995d1e6f1371 |
| 最后一题 ID | 5a84c4135542994c784dda31 |
| 每题候选数量（最小/最大/平均） | 11 / 75 / 41.18 |
| 每题关键词数量（最小/最大/平均） | 4 / 12 / 8.77 |

关键词数量频数（数量: 题数）：
`4: 2, 5: 9, 6: 9, 7: 16, 8: 12, 9: 11, 10: 10, 11: 9, 12: 22`。
第一题完整问题、关键词和前三个单元详见 `results/preprocess_output.txt`。
Stage 1 的代码和数据结果保持不变。


## Stage 2 算法接口与规则

```python
from src.algorithms import static_ranking, greedy, dynamic_programming

# selection_input 为已有预处理得到的 SelectionInput，budget 为非负整数词数。
result = dynamic_programming(selection_input, budget=100)
```

三个函数均仅接受 `(selection_input, budget)`，返回同一个 frozen dataclass
`SelectionResult`，字段为：

- `selected_indices: tuple[int, ...]`：选中单元原始 index，升序排列。
- `total_length: int`：总词数。
- `covered_mask: int`：选中 mask 的按位或。
- `coverage_count: int`：covered_mask 中 1 的数量。

算法模块只导入 `SelectionInput` 和 `EvidenceUnit`，不读取数据文件或评测标注。
假设输入符合预处理约定：index 唯一、length 非负、mask 仅使用问题关键词位。
额外接口约定：负预算抛出 ValueError，非整数预算（含 bool）抛出 TypeError。
Python 3.10+ 使用 int.bit_count；为兼容 Stage 1 的 Python 3.9，旧版本用
`bin(mask).count('1')` 得到相同计数。

### Static Ranking

按自身覆盖数降序、length 升序、index 升序固定排序一次。
跳过零覆盖和无法装入剩余预算的单元，继续扫描后续候选。
允许选择重复覆盖的单元，不根据边际收益重新排序或停止。
最终按所有选中 mask 的并集计数。

### Marginal Gain Greedy

每轮扫描未选中且预算可行的单元，计算 `(mask & ~covered_mask)` 的置位数 gain。
仅考虑 gain > 0 的单元，以整数交叉乘积比较 gain/length，
比例并列按 length、index 升序选取。每次选中后更新预算和覆盖，
不存在正新增覆盖的可行单元时停止。
零长度且正 gain 的单元优先于正长度单元；多个此类单元按 index 升序，避免除零。
真实预处理下零长度单元的 mask 为 0；测试也覆盖人工构造的零长度正覆盖情形。

### Bitmask Dynamic Programming

m 为关键词数量，S = 2^m。完整保存每层 dp 和父指针，不做滚动数组空间优化。
`dp[0][0] = 0`，其余状态为无穷大。
第 i 层先复制上一层全部跳过方案，再按前驱 mask 数值升序，
仅从上一层尝试选入当前单元：`new_mask = mask | unit.mask`、
`new_cost = dp[i-1][mask] + unit.length`。仅保存不超过预算的严格更小代价。
因此同状态同代价时跳过优先；若均为选入，保留最早访问的前驱 mask。
同层转移不会复用当前单元。

最终状态按覆盖数降序、总词数升序、mask 数值升序选择。
每层父指针记录 `(前驱 mask, 是否选入)`，从最终状态逐层回溯到第 0 层，
将选入的原始 index 升序返回，再统一汇总长度和覆盖。
DP 对预算约束下的关键词覆盖数量目标全局最优，并按上述规则确定并列解；
这不保证保留真实支持证据，也不保证问答正确，真实证据保留效果需要后续独立评测。

### 复杂度

令 n 为候选单元数，m <= 12，S = 2^m，k <= n 为返回单元数。
在本项目的小 mask 下按位运算和置位计数视为常数：

| 算法 | 最坏时间 | 辅助空间（含结果） |
| --- | --- | --- |
| Static Ranking | O(n log n) | O(n) |
| Greedy | O(n²) | O(n) |
| Bitmask DP | O((n+1)S + n log n) | O((n+1)S + n) |

DP 的分层转移、初始化、最终扫描和回溯为 O((n+1)S)，
共同结果汇总中对 k 个 index 排序另需 O(k log k)，上表计入其最坏开销。
若不将 m 视为小常数，mask 运算、计数和整数存储还需考虑位数成本。

### 基础验证与人工反例

运行全部单元测试：

```sh
python3 -m unittest discover -s tests -v
```

Stage 2 实测：19 项算法测试及原有 10 项预处理测试，共 29 项通过。
测试均使用人工数据，未执行 100 题 benchmark 或真实题目前 12 个候选的子集枚举。

Greedy 非全局最优反例：关键词为 a、b、c、d，预算为 6。

| index | length | 覆盖关键词 | mask |
| --- | --- | --- | --- |
| 0 | 4 | a,b,c | 7 |
| 1 | 3 | a,b | 3 |
| 2 | 3 | c,d | 12 |

实际运行：Greedy 首选比例 3/4 的单元 0，余下预算 2，返回
`SelectionResult((0,), 4, 7, 3)`；DP 返回
`SelectionResult((1, 2), 6, 15, 4)`。
Stage 2 未实现开放改进方案；Stage 3 验证见下节。


## Stage 3：真实小实例的 DP 枚举验证

固定使用原始 JSON 第一题，检查其 ID 为 `5a8b57f25542995d1e6f1371`，完整问题为
`Were Scott Derrickson and Ed Wood of the same nationality?`。
调用已有 `build_selection_input`，保留完整关键词
`["scott", "derrickson", "wood", "same", "nationality"]` 及原有 bit 编码，
仅将 evidence_units 截取为原始顺序前 12 个，并检查数量恰为 12。
预算固定为 60、120、240。

```sh
python3 -m src.validate_dp
python3 -m unittest discover -s tests -v
```

枚举模块对每个预算独立遍历从 0 到 4095 的子集编号（含空集）。
每个子集重新扫描全部候选，直接累加长度、按位或 mask 并计算覆盖数，
不调用 DP 内部函数，不用 DP 结果引导枚举。
预算过滤后按覆盖数降序、长度升序、最终 mask 升序比较，记录所有仍并列的最优集合。
JSON 中的 optimal_result 为按子集编号升序首次遇到的最优结果，
optimal_selected_indices 列出全部并列集合；不强制 DP 选择该代表集合。

验证逐项比较最优覆盖数、最小长度、最终 mask，并确认 DP 的集合属于枚举最优集合。
另用原始单元直接计算回溯路径的长度及 mask，检查覆盖数、索引有效性、
原始顺序、无重复和预算可行性。任一不一致均在 failure_reasons 中记录失败检查名，
输出 FAIL 并以非零退出码结束。文件缺失或固定实例不匹配也输出失败信息。
控制台打印完整结构化结果，并写入 `results/dp_validation.json`；不保存 answer 或 supporting_facts。

暴力枚举时间复杂度为 **O(n·2^n)**，n 是小实例候选单元数。
逐个产生子集使用 O(n) 临时空间；为保留所有并列最优集合，
最坏结果存储空间为 O(n·2^n)。不缓存全部可行子集。
真实小实例的枚举一致性验证是实验正确性检查，不能替代 DP 状态转移的理论正确性证明。

实际运行结果（每个预算均枚举 4096 个子集）：

| 预算 | 可行子集数 | 枚举选中 index | DP 选中 index | 最优覆盖数 | 最小总长度 | 最终 mask | 并列最优解数 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | 188 | [4, 10] | [4, 10] | 3 | 27 | 7 | 1 | PASS |
| 120 | 1790 | [4, 10] | [4, 10] | 3 | 27 | 7 | 1 | PASS |
| 240 | 4093 | [4, 10] | [4, 10] | 3 | 27 | 7 | 1 | PASS |

三个预算各 11 项一致性检查全部为 true。单元 4 的标题为 Scott Derrickson，
sentence_id 为 1，长度 8，mask 为 3；单元 10 的标题为 Woodson, Arkansas，
sentence_id 为 4，长度 19，mask 为 4。
前 12 个单元的 mask 并集仅为 7，因此即使增大预算也无法覆盖 same 和 nationality。

本阶段新增 11 项测试，加上原有 29 项，共 **40 项全部通过**。
仅验证了上述固定小实例，未进行正式 100 题 benchmark，未实现开放改进方案或 Stage 4。
