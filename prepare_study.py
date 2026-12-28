"""把内置中文学习请求转换为特征。固定随机种子，不触碰用户笔记或真实学习记录。"""
from local_engine import ROOT
from study_data import examples, validate_splits
from semantic import Encoder

import numpy as np

LAB = ROOT / "study_assets"


def prepare():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    LAB.mkdir(exist_ok=True)
    validate_splits()
    encoder = Encoder()
    arrays = {}
    for split in ("train","valid","test"):
        texts, labels, topics = zip(*examples(split))
        arrays[split+"_x"] = encoder.encode(list(texts))
        arrays[split+"_y"] = np.array(labels, dtype=np.int64)
        arrays[split+"_groups"] = np.array(topics, dtype=np.int64)
        print(split, len(labels), "行，特征", arrays[split+"_x"].shape, flush=True)
    # 选修对照：用相同训练流程做 8×8 手写数字，以比较输入表示。
    x,y = load_digits(return_X_y=True)
    a,b=train_test_split(np.arange(len(y)),test_size=0.4,stratify=y,random_state=42)
    b,c=train_test_split(b,test_size=0.5,stratify=y[b],random_state=42)
    for split,idx in zip(("train","valid","test"),(a,b,c)):
        arrays["digit_"+split+"_x"]=(x[idx]/16).astype(np.float32)
        arrays["digit_"+split+"_y"]=y[idx].astype(np.int64)
    np.savez_compressed(LAB/"data.npz",**arrays)
    print("已写入教学特征", LAB/"data.npz")


if __name__=="__main__":
    prepare()
