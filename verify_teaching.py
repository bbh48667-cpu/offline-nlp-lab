"""本机助教回归测试。只向本地引擎提交内置课程，无需用户密钥或真实材料。"""
import sys
import json
import argparse
from pathlib import Path

events=[]
def log_network(event, args):
    if event.startswith(("socket.","http.","urllib.")) and event!="socket.gethostname":
        events.append(event)
sys.addaudithook(log_network)

from local_engine import LocalEngine,MODELS
from study_course import COURSE
from study_tutor import Tutor
from study_extract import EXAMPLE


def check(full):
    results={}
    tutor=Tutor(LocalEngine())
    try:
        for name in MODELS:
            print("模型",name,flush=True)
            results[name]={"demos":[],"lessons":[]}
            tutor.clear()
            for i,u in enumerate(COURSE):
                if not full and i not in (1,3,7,10,11):continue
                r=tutor.answer(i,name,mode="lab")
                if r.action!="lab" or not r.text.strip():
                    raise RuntimeError("实验未运行 "+u.title)
                results[name]["demos"].append(dict(topic=u.title,output=r.text,trace=r.trace))
                if i==11:
                    assert '"answer": "91.3%"' in r.text and '"source": 3' in r.text
                if i==10:
                    assert "0.1" in r.text and "0.01" in r.text
                if i==1:
                    assert "T=1" in r.text
            for variant,phrase in ((EXAMPLE+"\n模型乙在验证集的准确率为90%。","不同数值"),
                                   (EXAMPLE.replace("模型乙 | 验证集", "模型乙 | 外部验证集"),"没有同时匹配")):
                r=tutor.answer(11,name,mode="lab",example=variant)
                assert '"answer": null' in r.text and phrase in r.text
                results[name]["demos"].append(dict(topic="证据检查",output=r.text,trace=r.trace))
            for i in (range(len(COURSE)) if full else [7]):
                u=COURSE[i]
                tutor.memory=[]
                r=tutor.answer(i,name,u.prompt,mode="explain")
                assert r.text and tutor.engine.generated>0
                results[name]["lessons"].append(dict(topic=u.title,answer=r.text,seconds=round(r.seconds,3),trace=r.trace))
                print(i+1,u.title,r.action,round(r.seconds,1),flush=True)
            tutor.memory=[]
            for question,mode in (("对比学习中什么是难负例？","explain"),("我想做一道对比学习的题。","quiz"),
                                 ("对比一下精确率与召回率","compare"),("现场演示意图分类","lab")):
                r=tutor.answer(7,name,question)
                if r.action!=mode:raise AssertionError((question,mode,r))
            project=tutor.answer(9,name,"保持问题和模型不变，对照无检索、自动检索、人工证据。记录证据覆盖和答案对错。",mode="project")
            assert project.action=="project" and project.text and "研究任务核对项" in project.experiment
            results[name]["feedback"]=project.text
            print("动作和拒答检查通过",name,flush=True)
    finally:tutor.engine.close()
    assert not events,events
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true")
    p.add_argument("--record",action="store_true",help="只记录教学问题和两款模型的输出")
    opts=p.parse_args()
    records=check(opts.full)
    if opts.record:
        path=Path(__file__).with_name("study_assets")/("teaching.json" if opts.full else "smoke.json")
        path.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf8")
    print("离线验证通过",len(records),"个模型，联网事件",len(events))
