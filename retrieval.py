"""离线笔记检索。例：python retrieval.py "外部验证集有多少条样本？" --explain"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTES = ROOT / "notes" if (ROOT / "notes").is_dir() else ROOT / "samples"
# 改变片段长度或关闭 IDF，其他设置保持一致。
METHODS = {"tfidf": ((2, 3), True), "tf": ((2, 3), False), "char": ((1, 1), True)}
SEARCH_NAMES = {"bge": "BGE 语义", "tfidf": "TF-IDF 字面"}
DEFAULT_SEARCH = "bge"
# 基于教学开发集选的工作点。两个方法的分数尺度不同。
THRESHOLDS = {"bge": 0.40, "tfidf": 0.0, "tf": 0.0, "char": 0.0}


@dataclass(frozen=True)
class Passage:
    source: str
    number: int
    text: str

    @property
    def ref(self):
        return f"{self.source}#{self.number}"


def load_notes(folder=NOTES):
    """分段时就保存出处，不能用检索排序后的名次代替原段号。"""
    passages = []
    for path in sorted(Path(folder).glob("*.md")):
        if path.is_symlink() or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8-sig").strip()
        parts = re.split(r"\n(?:[ \t]*\n)+", text)
        for number, part in enumerate(parts, 1):
            if part.strip():
                passages.append(Passage(path.name, number, part.strip()))
    if not passages:
        raise ValueError("没有可用段落，请检查 notes 下的 UTF-8 Markdown 笔记。")
    return passages


class Retriever:
    """只在笔记上拟合词表。可以反复查询同一个索引。"""

    def __init__(self, passages, method="tfidf"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.passages = list(passages)
        span, use_idf = METHODS[method]
        self.vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=span, use_idf=use_idf, norm="l2"
        )
        if not any(len(p.text) >= span[0] for p in self.passages):
            raise ValueError("文本过短，无法建索引。单字笔记可用 --method char。")
        self.matrix = self.vectorizer.fit_transform(p.text for p in self.passages)

    def search(self, query, k=2, threshold=0.0):
        """返回 (原段落, 余弦相似度) 列表。零分不返回，相同分数按原顺序排列。"""
        if k < 1 or not 0 <= threshold <= 1:
            raise ValueError("k 必须为正整数，阈值应在 0 和 1 之间。")
        q = self.vectorizer.transform([query.strip()])
        # 每行已做 L2 归一化，非零向量的点积等于余弦相似度。
        scores = (self.matrix @ q.T).toarray().ravel().clip(0, 1)
        order = (-scores).argsort(kind="stable")
        return [
            (self.passages[i], float(scores[i]))
            for i in order[:k]
            if scores[i] > 0 and scores[i] >= threshold
        ]

    def ignored(self, query):
        """只用于诊断。词表外片段不会参与打分，不代表问题一定无解。"""
        analyze = self.vectorizer.build_analyzer()
        grams = analyze(query.strip())
        return sorted(set(grams).difference(self.vectorizer.vocabulary_))


def make_index(passages, method=DEFAULT_SEARCH, cancel=None, encoder=None):
    if method == "bge":
        from semantic import SemanticRetriever
        return SemanticRetriever(passages, encoder=encoder, cancel=cancel)
    return Retriever(passages, method)


def main():
    parser = argparse.ArgumentParser(description="检索候选原文，不生成答案")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=2)
    parser.add_argument("--threshold", type=float, help="默认 BGE 0.40，其他方法 0")
    parser.add_argument("--method", choices=THRESHOLDS, default=DEFAULT_SEARCH)
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    try:
        index = make_index(load_notes(), args.method)
        threshold = THRESHOLDS[args.method] if args.threshold is None else args.threshold
        hits = index.search(args.question, args.k, threshold)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    if args.explain:
        print("方法",args.method, "阈值",threshold, "检索单元数 × 特征数", index.matrix.shape)
        if args.method != "bge":
            print("未进词表的片段", " / ".join(index.ignored(args.question)) or "无")
    for passage, score in hits:
        print(f"\n[{passage.ref}]  相似度 {score:.4f}\n{passage.text}")
    if not hits:
        print("没有候选段落。可以改写问题，或检查笔记和阈值。")
    else:
        print("\n以上为候选原文。请核对对象、条件和数值是否支持问题。")


if __name__ == "__main__":
    main()
