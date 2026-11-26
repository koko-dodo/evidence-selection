"""Deterministic HotpotQA preprocessing; no selection algorithms."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'hotpot_dev_distractor_v1.json'
SAMPLE_IDS_PATH = ROOT / 'results' / 'sample_ids.json'
STOPWORDS = frozenset('''a an the of to in on at by for with from and or
is are was were be been being do does did
what which who whom whose where when why how
this that these those it its he she his her
their they them as than have has had'''.split())
TOKEN_PATTERN = re.compile(r'[A-Za-z0-9]+')


@dataclass(frozen=True)
class EvidenceUnit:
    index: int
    title: str
    sentence_id: int
    sentence: str
    length: int
    keywords: tuple[str, ...]
    mask: int


@dataclass(frozen=True)
class SelectionInput:
    _id: str
    question: str
    keywords: tuple[str, ...]
    evidence_units: tuple[EvidenceUnit, ...]


@dataclass(frozen=True)
class EvaluationReference:
    _id: str
    answer: str
    supporting_facts: tuple[tuple[str, int], ...]


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def extract_keywords(question: str) -> tuple[str, ...]:
    keywords = []
    seen = set()
    for token in tokenize(question):
        if token in STOPWORDS or (len(token) < 3 and not token.isdigit()):
            continue
        if token not in seen:
            seen.add(token)
            keywords.append(token)
            if len(keywords) == 12:
                break
    return tuple(keywords)


def build_selection_input(_id: str, question: str,
                          context: list) -> SelectionInput:
    """Accept only observable input fields, never evaluation annotations.

    HotpotQA context already contains sentence lists; do not re-segment them.
    Original text is retained; tokenization alone normalizes case.
    """
    keywords = extract_keywords(question)
    units = []
    for title, sentences in context:
        for sentence_id, sentence in enumerate(sentences):
            tokens = tokenize(title + ' ' + sentence)
            token_set = set(tokens)
            covered = tuple(word for word in keywords if word in token_set)
            mask = sum(1 << bit for bit, word in enumerate(keywords)
                       if word in token_set)
            units.append(EvidenceUnit(len(units), title, sentence_id,
                                      sentence, len(tokens), covered, mask))
    return SelectionInput(_id, question, keywords, tuple(units))


def build_evaluation_reference(_id: str, answer: str,
                               supporting_facts: list) -> EvaluationReference:
    return EvaluationReference(_id, answer,
                               tuple((title, sid) for title, sid in supporting_facts))


def preprocess_records(records: list) -> tuple[list[SelectionInput], list[EvaluationReference]]:
    """Use precisely the first 100 records, with no filtering or sorting."""
    inputs, references = [], []
    for record in records[:100]:
        inputs.append(build_selection_input(record['_id'], record['question'],
                                            record['context']))
        references.append(build_evaluation_reference(record['_id'], record['answer'],
                                                     record['supporting_facts']))
    return inputs, references


def main() -> None:
    with DATA_PATH.open(encoding='utf-8') as stream:
        records = json.load(stream)
    inputs, _references = preprocess_records(records)
    if not inputs:
        raise ValueError('Dataset contains no questions')
    SAMPLE_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_IDS_PATH.write_text(json.dumps([item._id for item in inputs],
                                         indent=2) + '\n', encoding='utf-8')
    print(f'原始数据集题目总数: {len(records)}')
    print(f'实际选取的题目数: {len(inputs)}')
    print(f'第一题 _id: {inputs[0]._id}')
    print(f'最后一题 _id: {inputs[-1]._id}')
    for label, counts in (
        ('候选证据单元数量', [len(item.evidence_units) for item in inputs]),
        ('问题关键词数量', [len(item.keywords) for item in inputs]),
    ):
        print(f'{label}: min={min(counts)}, max={max(counts)}, mean={mean(counts):.2f}')
        if label == '问题关键词数量':
            print('关键词数量频数: ' + json.dumps(dict(sorted(Counter(counts).items()))))
    print('第一题完整 question: ' + inputs[0].question)
    print('第一题关键词: ' + json.dumps(inputs[0].keywords, ensure_ascii=False))
    print('第一题前 3 个证据单元:')
    for unit in inputs[0].evidence_units[:3]:
        print(json.dumps(asdict(unit), ensure_ascii=False))
    print(f'sample_ids.json 保存路径: {SAMPLE_IDS_PATH}')


if __name__ == '__main__':
    main()
