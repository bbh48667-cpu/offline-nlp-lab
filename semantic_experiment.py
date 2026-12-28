"""实验 03。严格使用两套内置的教学材料，不读取 notes 里的真实笔记。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from local_engine import ROOT
from experiment import CASES
from retrieval import Passage, make_index, THRESHOLDS

ORIGINAL = {
    "数据划分.md#1": "练习数据集共有 1000 条样本。训练集有 700 条，验证集有 150 条，测试集有 150 条。三个集合没有重复样本。",
    "数据划分.md#2": "训练集用来更新模型参数。验证集用来比较候选学习率和选择模型。测试集留到方案确定后再做最终评估。",
    "检索设计.md#1": "笔记以空行分段。每段保留文件名和从 1 开始的段落序号，这样可以按出处回到原文。",
    "检索设计.md#2": "初版每次检索最多返回两段原文。找不到足够证据时，助手回答“笔记中没有足够依据”，并且不编造出处。",
    "训练记录.md#1": "第一次实验的学习率是 0.1。前三轮训练损失依次为 0.80、1.05、0.92，先上升后下降。",
    "训练记录.md#2": "第二次实验把学习率改为 0.01，其他设置保持不变。前三轮训练损失依次为 0.80、0.62、0.51，连续下降。这两次实验不足以确定最优学习率。",
}
EXTRA = {
    "观测.md#1": "海岸站每隔 15 分钟采集一次气温，设备由太阳能供电。",
    "观测.md#2": "山地站使用电池供电，温度记录间隔为 30 分钟。每周五更换电池。",
    "存档.md#1": "采集的原始文件保存五年。每周一将新增文件复制到备用硬盘。",
    "存档.md#2": "完成预处理后的中间文件仅保留九十天。超过期限，由管理员清理。",
    "复核.md#1": "两位标注员分别打分。若评分不一致，由第三名评审裁定。",
    "复核.md#2": "正式标注前安排两次培训，每次 45 分钟，超过八十分才可独立操作。",
    "设备.md#1": "显微镜预约须提前两天在实验室登记，周日不开放。",
    "设备.md#2": "频谱仪的预约时段调整为工作日 14 点至 17 点，最多连续使用一小时。",
}
EXTRA_CASES = [
    ("海边多久测一次温度？", ["观测.md#1"]),
    ("哪天要给山上的测量装置换电池？", ["观测.md#2"]),
    ("最初收集的数据要存多少年？", ["存档.md#1"]),
    ("清除到期中间文件的责任人是谁？", ["存档.md#2"]),
    ("两个人给出的分数有分歧时谁做决定？", ["复核.md#1"]),
    ("一次培训时长是多少？", ["复核.md#2"]),
    ("显微镜需要提前几天预约？", ["设备.md#1"]),
    ("频谱仪最长能连续用多久？", ["设备.md#2"]),
    ("海岸站和山地站分别多长时间记一次温度？", ["观测.md#1","观测.md#2"]),
    ("两个站点的海拔分别是多少？", []),
    ("原始文件有几个副本？", []),
    ("标注员每小时的报酬是多少？", []),
    ("明天有没有降雨？", []),
]
SETS = [("原开发集", ORIGINAL, CASES), ("新场景测试", EXTRA, EXTRA_CASES)]


def passages(source):
    return [Passage(k.rsplit("#", 1)[0], int(k.rsplit("#", 1)[1]), v) for k,v in source.items()]


def compare():
    records = []
    encoder = None
    for title, source, cases in SETS:
        docs = passages(source)
        baseline = make_index(docs, "tfidf")
        dense = make_index(docs, "bge", encoder=encoder)
        encoder = dense.encoder
        rows = []
        for question, gold in cases:
            if not set(gold) <= source.keys():
                raise ValueError("标注对应的段落不存在。")
            row = dict(q=question, gold=gold)
            for method,index in (("tfidf",baseline),("bge",dense)):
                row[method] = [[p.ref,s] for p,s in index.search(question,k=len(docs))]
            rows.append(row)
        records.append(dict(title=title, docs=source, rows=rows))
    return records


def metrics(rows, method, k, minimum):
    positive, negative = [], []
    for row in rows:
        retrieved = {ref for ref,score in row[method][:k] if score >= minimum}
        if row["gold"]:
            positive.append(set(row["gold"]) <= retrieved)
        else:
            negative.append(bool(retrieved))
    return f"{sum(positive)}/{len(positive)}", f"{sum(negative)}/{len(negative)}"


def answers():
    """按相同顺序和生成配置对照两种检索。仅从临时教学目录读取段落。"""
    from agent import Agent, MODELS
    data = {}
    for title, source, cases in SETS:
        with TemporaryDirectory(prefix="bge-eval-") as tmp:
            for filename in sorted({key.rsplit("#",1)[0] for key in source}):
                lines = [s for ref,s in source.items() if ref.rsplit("#",1)[0] == filename]
                (Path(tmp) / filename).write_text("\n\n".join(lines), encoding="utf-8")
            agent = Agent(Path(tmp))
            data[title] = {}
            try:
                for name in MODELS:
                    data[title][name] = {}
                    for method in ("bge", "tfidf"):
                        rows = []
                        for q, required in cases:
                            result = agent.ask(q, name, method=method)
                            rows.append(dict(q=q,answer=result.answer,refs=[p.ref for p in result.sources()],
                                             shown=result.grounded))
                        data[title][name][method] = rows
                        print(title,name,method,"有依据且给出短答",
                              sum(bool(gold) and r["shown"] for (_,gold),r in zip(cases,rows)),
                              "缺依据仍给出短答",
                              sum(not gold and r["shown"] for (_,gold),r in zip(cases,rows)),flush=True)
            finally:
                agent.release()
    return data


def refresh(data, element="record"):
    path = ROOT / "语义检索实验.html"
    marker = f'<script type="application/json" id="{element}">'
    before, after = path.read_text(encoding="utf-8").split(marker, 1)
    tail = after.split("</script>", 1)[1]
    sample = json.dumps(data, ensure_ascii=False, separators=(",",":")).replace("<",r"\u003c")
    temp = path.with_suffix(".html.tmp")
    temp.write_text(before + marker + sample + "</script>" + tail, encoding="utf-8")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",help="用本机结果刷新同目录的实验网页")
    parser.add_argument("--with-answers", action="store_true",help="额外运行 124 轮本地问答，配合 --refresh 更新记录")
    options = parser.parse_args()
    data = compare()
    for dataset in data:
        print(dataset["title"],"方法 / 门槛 / K / 找齐全部依据 / 缺依据仍返回候选")
        for method,cutoff in (("tfidf",0),("bge",0),("bge",THRESHOLDS["bge"])):
            for k in (1,2):
                print(method, cutoff, k, *metrics(dataset["rows"],method,k,cutoff))
    if options.refresh:
        refresh(data)
    if options.with_answers:
        outputs = answers()
        if options.refresh:
            refresh(outputs, "live")
