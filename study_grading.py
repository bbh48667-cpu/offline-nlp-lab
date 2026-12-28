"""离线练习评分与进度。只持久化题号、尝试次数和对错，不保存提问或答题文本。"""
from dataclasses import dataclass
from fractions import Fraction
import json
import re
import unicodedata

from local_engine import ROOT
from study_course import COURSE

ITEMS = [(i,j) for i,u in enumerate(COURSE) for j in range(len(u.exercises))]
DEFAULT_STATE = ROOT / "学习进度.json"


def display(expected):
    if isinstance(expected,dict):
        return json.dumps(expected, ensure_ascii=False, separators=(",",":"))
    if isinstance(expected,tuple):
        return "  ".join(f"{x:.4f}".rstrip("0").rstrip(".") for x in expected)
    return str(expected)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("键重复")
        result[key] = value
    return result


def _number(text):
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?%?",text):
        raise ValueError
    return Fraction(text.removesuffix("%"))/(100 if text.endswith("%") else 1)


@dataclass(frozen=True)
class Grade:
    passed: bool
    valid: bool
    reason: str


def grade(item, answer):
    value=unicodedata.normalize("NFKC",answer).strip().replace("−","-")
    if not value or len(value)>600:
        return Grade(False,False,"请按题目要求输入简短答案。")
    expected=item.expected
    if item.kind=="record":
        try:
            obj=json.loads(value,object_pairs_hook=_unique)
        except (ValueError,RecursionError):
            return Grade(False,False,"请提交单个 JSON 对象，英文双引号，字段不要重复。")
        if not isinstance(obj,dict) or set(obj)!=set(expected):
            return Grade(False,False,"请核对字段名。需要的字段为 " + "、".join(expected))
        exact=all(json.dumps(obj[k])==json.dumps(v) for k,v in expected.items())
        reason="请核对数值、类型和来源，缺依据的字段应按题目要求使用 null。"
    elif item.kind=="tags":
        labels=re.sub(r"[\s,，、→]+"," ",value).strip().upper().split()
        exact=labels==expected.upper().split()
        reason="请检查顺序和边界，尤其注意动作是否已超过预算。" if "search" in expected else "每个字对应一个标签，B 表示开头，I 表示延续。"
    else:
        try:
            inputs=[_number(v) for v in re.split(r"[\s,，、;；]+",value.strip(" ()[]"))]
        except (ValueError,ZeroDivisionError,OverflowError):
            return Grade(False,False,"只需填数值，支持小数、分数或百分数。多个值用空格隔开。")
        if len(inputs)!=len(expected):
            return Grade(False,False,f"这道题需要 {len(expected)} 个数值，按题目顺序用空格隔开。")
        mistakes=[i for i,(a,b) in enumerate(zip(inputs,expected),1)
                  if (a!=b if isinstance(b,int) else abs(a-Fraction(b))>Fraction(51,100000))]
        exact=not mistakes
        reason="请重新检查第 "+"、".join(map(str,mistakes))+" 项。"
    return Grade(exact,True,"核对通过。" if exact else reason)


def key(pos):
    return f"{pos[0]+1}-{pos[1]+1}"


class Progress:
    def __init__(self,path=DEFAULT_STATE):
        self.path=path
        self.results={}
        self.cursor=ITEMS[0]
        self.warning=""
        if path.exists():
            try:
                obj=json.loads(path.read_text(encoding="utf8"))
                if obj.get("version")!=1 or tuple(obj["cursor"]) not in ITEMS:
                    raise ValueError
                known={key(pos) for pos in ITEMS}
                for k,record in obj["results"].items():
                    if k not in known or type(record.get("passed")) is not bool or type(record.get("attempts")) is not int or record["attempts"]<1:
                        raise ValueError
                self.results={k:dict(passed=r["passed"],attempts=r["attempts"]) for k,r in obj["results"].items()}
                self.cursor=tuple(obj["cursor"])
            except (OSError,AttributeError,ValueError,KeyError,TypeError):
                self.warning="原进度无法读取，本次新记录另存，旧文件已保留。"
                self.path=path.with_name(path.stem+"-恢复.json")
                if self.path.exists():
                    try_recover=Progress(self.path)
                    self.results,self.cursor,self.path=try_recover.results,try_recover.cursor,try_recover.path

    def save(self):
        payload=dict(version=1,cursor=list(self.cursor),results=self.results)
        temp=self.path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
            temp.replace(self.path)
            self.warning=""
        except OSError:
            self.warning="文件不可写，进度只保留在本次窗口中。"

    def passed(self,pos):
        return self.results.get(key(pos),{}).get("passed",False)

    def count(self,unit=None):
        return sum(self.passed(pos) for pos in ITEMS if unit is None or pos[0]==unit)

    def first(self,unit):
        return next((pos for pos in ITEMS if pos[0]==unit and not self.passed(pos)),(unit,0))

    def upcoming(self,current):
        parts=ITEMS.index(current)+1
        return next((p for p in ITEMS[parts:]+ITEMS[:parts] if not self.passed(p)),None)

    def review(self):
        return sorted([p for p in ITEMS if key(p) in self.results and not self.passed(p)],
                      key=lambda p:-self.results[key(p)]["attempts"])

    def submit(self,pos,answer,auto=True):
        if pos not in ITEMS:raise ValueError("无效题号")
        result=grade(COURSE[pos[0]].exercises[pos[1]],answer)
        if not result.valid:
            return result
        name=key(pos)
        self.results[name]=dict(passed=result.passed,attempts=self.results.get(name,{}).get("attempts",0)+1)
        self.cursor=(self.upcoming(pos) or pos) if auto and result.passed else pos
        self.save()
        return result
