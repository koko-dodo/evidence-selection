# Evidence Selection using Greedy and Dynamic Programming

算法课程第五次大作业。当前仅实现 Stage 1 的项目结构与数据预处理；不包含证据选择算法或实验报告。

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
官网链接指向上述 HTTPS 地址；[官方仓库](https://github.com/hotpotqa/hotpot) 也列出同路径 HTTP 地址：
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

`python3 -m unittest discover -s tests -v`：10 项测试通过。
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
本阶段到此为止，不包含 Stage 2。
