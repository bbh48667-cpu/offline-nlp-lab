"""从已训练的权重评测记录构建独立的离线学习手册。"""
import json
from pathlib import Path
import numpy as np

from study_course import COURSE
from study_projects import PROJECTS
from study_grading import display
from local_engine import ROOT

ASSETS=ROOT/"study_assets"


def build():
    courses=[]
    for unit,project in zip(COURSE,PROJECTS,strict=True):
        row={k:v for k,v in vars(unit).items() if k!="exercises"}
        row["project"]=vars(project)
        row["exercises"]=[{**vars(item),"expected":display(item.expected)} for item in unit.exercises]
        courses.append(row)
    data=json.loads((ASSETS/"training.json").read_text(encoding="utf-8"))
    history=json.loads((ASSETS/"teaching.json").read_text(encoding="utf-8"))
    if len(history)!=2 or any(len(r["lessons"])!=len(COURSE) or len(r["demos"])!=len(COURSE)+2 for r in history.values()):
        raise ValueError("讲解记录缺失，请运行 verify_teaching.py --full --record")
    wrong=[]
    with np.load(ASSETS/"data.npz",allow_pickle=False) as raw:
        for image,y,prob in zip(raw["digit_test_x"],data["digits"]["truth"],data["digits"]["test_probs"]):
            pred=int(np.argmax(prob))
            if pred!=y:
                wrong.append(dict(truth=y,pred=pred,prob=prob[pred],pixels=image.tolist()))
    payload=dict(course=courses,training=data,live=history,digits=wrong)
    serialized=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    tmpl=(ROOT/"study_template.html.in").read_text(encoding="utf-8")
    if tmpl.count("DATA_HERE")!=1:
        raise ValueError("页面模板的插入标记不正确。")
    temp=ROOT/"study_assets"/"guide.tmp"
    temp.write_text(tmpl.replace("DATA_HERE",serialized),encoding="utf-8")
    temp.replace(ROOT/"NLP学习手册.html")
    print("已生成 NLP学习手册.html，",len(courses),"课，",len(wrong),"个数字误判例。")


if __name__=="__main__":
    build()
