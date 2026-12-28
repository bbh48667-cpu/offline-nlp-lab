"""复现小样本实验。题目和证据是人工构造的开发集，只用于诊断。"""

import json
import sys

from retrieval import METHODS, Retriever, load_notes

E1, E2 = "训练记录.md#1", "训练记录.md#2"
D1, D2 = "数据划分.md#1", "数据划分.md#2"
S1, S2 = "检索设计.md#1", "检索设计.md#2"

# 每题列出回答所需的全部原文。空列表表示笔记缺少依据。
CASES = [
    ("第一次实验的学习率是多少？", [E1]),
    ("第二次实验的前三轮训练损失如何变化？", [E2]),
    ("验证集有多少条样本？", [D1]),
    ("用哪个集合比较候选学习率？", [D2]),
    ("笔记怎么分段和定位原文？", [S1]),
    ("每次检索最多返回几段原文？", [S2]),
    ("第一次实验和第二次实验的学习率分别是多少？", [E1, E2]),
    ("第三次实验的学习率是多少？", []),
    ("这两次实验用的显卡型号是什么？", []),
    ("明天会下雨吗？", []),
    ("首次试验把学习率设为多少？", [E1]),
    ("第二次试验中，开头三个回合的损失是否持续降低？", [E2]),
    ("有多少个样本用于验证？", [D1]),
    ("调参时应该参考哪部分数据？", [D2]),
    ("该怎样切开笔记并标记每一块，方便查回出处？", [S1]),
    ("一次查询最多能取回多少个片段？", [S2]),
    ("两次试验的学习率各是多少？", [E1, E2]),
    ("外部验证集有多少条样本？", []),
]
GROUPS = {"原题": range(0, 7), "改写": range(10, 17), "缺依据": [7, 8, 9, 17]}


def evaluate(index):
    rows = []
    for question, required in CASES:
        candidates = index.search(question, k=len(index.passages))
        rows.append({
            "q": question,
            "gold": required,
            "hits": [[p.ref, s] for p, s in candidates],
        })
    return rows


def metrics(rows, k, threshold=0.0):
    """有答案题看是否找齐证据，无答案题单独统计还返回候选的题数。"""
    stats = {}
    for label, indices in GROUPS.items():
        count = 0
        for i in indices:
            row = rows[i]
            found = {ref for ref, score in row["hits"][:k] if score >= threshold}
            if row["gold"]:
                count += set(row["gold"]).issubset(found)
            else:
                count += bool(found)
        stats[label] = count
    return stats


def run():
    passages = load_notes()
    present = {p.ref for p in passages}
    missing = {ref for _, gold in CASES for ref in gold} - present
    if missing:
        raise ValueError(f"请检查原版样例笔记，缺少标注段落 {sorted(missing)}")
    methods = {}
    for method in METHODS:
        index = Retriever(passages, method)
        methods[method] = evaluate(index)
        if method == "tfidf":
            # 只改变“外部”这个条件，直接比较查询向量，而非比较四舍五入后的分数。
            vec = index.vectorizer
            q1, q2 = CASES[2][0], CASES[17][0]
            vectors = vec.transform([q1, q2])
            pair = {
                "shape": list(index.matrix.shape),
                "features": vectors[0].nnz,
                "different": (vectors[0] - vectors[1]).nnz,
                "ignored": sorted(set(index.ignored(q2)) - set(index.ignored(q1))),
            }
    return {"methods": methods, "pair": pair, "groups": {k:list(v) for k,v in GROUPS.items()}}


if __name__ == "__main__":
    data = run()
    if "--json" in sys.argv:
        print(json.dumps(data, ensure_ascii=False))
    else:
        print("人工开发集，标注仅适用于原始 3 篇样例笔记。")
        print("方法     K   原题找齐   改写找齐   缺依据仍返回候选")
        for name, rows in data["methods"].items():
            for k in (1, 2):
                a, b, c = metrics(rows, k).values()
                print(f"{name:7}  {k}   {a}/7       {b}/7       {c}/4")
        print("\n对照问题")
        for n in (2, 17):
            row = data["methods"]["tfidf"][n]
            print(row["q"], [(ref, round(s, 4)) for ref,s in row["hits"][:2]])
        pair = data["pair"]
        print("向量中不相等的维数", pair["different"])
        print("新增但被词表忽略的片段", pair["ignored"])
        print("候选段落不等于答案。修改笔记后，需要重新核对标注。")
