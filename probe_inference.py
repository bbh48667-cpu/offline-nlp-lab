"""复现推理实验。无需联网，不读取 notes，逐个运行两个本地模型。"""
import argparse
import json

from local_engine import MODELS, ROOT, LocalEngine, format_prompt
import numpy as np
from first_layer import first_layer

# 改一项条件，其他内容保持一致。全部是人工构造的教学数据。
RECORD = "训练集有700条样本，验证集有150条样本。"
UNKNOWN = "训练集有700条样本，未记录验证集大小。"
QUESTION = "验证集有多少条样本？"
DIGITS = "根据材料回答，只写数字。"
ALLOW = "根据材料回答，有依据时只写数字，缺少依据时只写未知。"
CASES = [
    ("原始材料", DIGITS, RECORD, QUESTION),
    ("只改数值", DIGITS, RECORD.replace("150","250"), QUESTION),
    ("只改对象", DIGITS, RECORD, QUESTION.replace("验证","训练")),
    ("去掉证据", DIGITS, UNKNOWN, QUESTION),
    ("允许拒答", ALLOW, UNKNOWN, QUESTION),
]


def decode(llm, token):
    return llm.detokenize([int(token)], special=True).decode("utf-8", errors="replace")


def next_tokens(llm, ids, limit=14):
    """读取原始 logits，按概率最大值逐步续写，刻意不加助手的重复惩罚或后处理。"""
    llm.reset()
    llm.eval(ids)
    result, generated = [], []
    for step in range(limit):
        # 当前 runtime 的 logits_all=False，最后一行要从上下文取，不能读未填充的 scores。
        logits = np.ctypeslib.as_array(llm._ctx.get_logits(), shape=(llm.n_vocab(),)).astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        order = np.argpartition(-probs, 5)[:5]
        order = order[np.argsort(-probs[order])]
        best = int(probs.argmax())
        assert best == int(order[0]) and np.isclose(probs.sum(), 1.)
        top = [[decode(llm,i), int(i), float(probs[i]), float(logits[i])] for i in order]
        end = best == llm.token_eos()
        result.append({"top": top, "stop": end})
        if end:
            break
        generated.append(best)
        llm.eval([best])
    return llm.detokenize(generated).decode("utf-8", errors="replace"), result


def measure(engine, name):
    engine.select(name)
    llm = engine.llm
    seqs = []
    for _, instruction, text, question in CASES:
        # 固定答案前缀，比较问题之后第一位数字的预测。
        prompt = format_prompt(name, instruction + text + question) + "答案："
        ids = llm.tokenize(prompt.encode(), add_bos=False, special=True)
        assert llm.detokenize(ids, special=True).decode() == prompt
        seqs.append(ids)
    layers = first_layer(name, llm.metadata, seqs)
    out = []
    for case, ids, (emb, att, context) in zip(CASES, seqs, layers):
        title, instruction, text, question = case
        answer, steps = next_tokens(llm, ids)
        pieces = [decode(llm,i) for i in ids]
        # 选出材料和提问中重复出现的同一词元。
        matches = [i for i,t in enumerate(pieces) if t == "验证"]
        if len(matches) < 2:
            matches = [i for i,t in enumerate(pieces) if t == "训练"]
        if len(matches)<2:
            raise ValueError("当前分词与本实验两份权重不匹配。")
        a,b = matches[-2:]
        assert np.array_equal(emb[a], emb[b])
        similarity = float(context[a] @ context[b] / np.linalg.norm(context[a]) / np.linalg.norm(context[b]))
        print(name, title, "首个", steps[0]["top"][0][:3], "输出",repr(answer),
              "两处",pieces[a], "注意力混合向量余弦", round(similarity,4),flush=True)
        item=dict(title=title, instruction=instruction, text=text, question=question, answer=answer,
                  ids=ids, pieces=pieces, steps=steps, focus=[a,b], similarity=similarity,
                  emb=emb[:,:8].astype(float).round(6).tolist(),
                  mix=context[:,:8].round(6).tolist(),
                  # 离线页面保留跨头均值和两个不同的单头，分别只存下三角。
                  attention=[ [row[:i+1].round(7).tolist() for i,row in enumerate(head)]
                              for head in (att.mean(axis=0), att[0], att[-1]) ])
        out.append(item)
    arch=llm.metadata["general.architecture"]
    return dict(name=name, width=llm.n_embd(), vocab=llm.n_vocab(),
                layers=int(llm.metadata[arch+".block_count"]),
                heads=int(llm.metadata[arch+".attention.head_count"]),
                kv=int(llm.metadata[arch+".attention.head_count_kv"]), cases=out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true",help="用实测结果刷新同目录的推理实验网页")
    args=parser.parse_args()
    engine=LocalEngine()
    try:
        records=[measure(engine,name) for name in MODELS]
    finally:
        engine.close()
    if args.refresh:
        path = ROOT / "推理实验.html"
        page = path.read_text(encoding="utf-8")
        marker = '<script id="samples" type="application/json">'
        before, rest = page.split(marker, 1)
        after = rest.split("</script>", 1)[1]
        safe = json.dumps(records,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
        new = path.with_suffix(".refresh.tmp")
        new.write_text(before+marker+safe+"</script>"+after, encoding="utf-8")
        new.replace(path)
        print("已更新", path)


if __name__ == "__main__":
    main()
