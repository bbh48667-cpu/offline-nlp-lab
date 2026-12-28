"""NLP 研习室。课程、真实实验和本地助教共享笔记助手的单个生成模型。"""
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from local_engine import MODELS, ROOT
from study_course import COURSE
from study_projects import PROJECTS
from study_grading import Progress, ITEMS, DEFAULT_STATE, display, key
from study_tutor import Tutor, Reply
from ui_common import ACCENT, ALERT, BG, FONT, INK, LINE, MUTED, PAPER, TINT, panel,label,button,reader,write

ACTIONS = {"智能选择":"auto", "问助教":"explain","比较方法":"compare",
           "实验输入":"lab","提交答案":"grade","研究讲评":"project"}
PARAMS = {
    "token":"输入要切分的中文句子，最多 96 字",
    "decode":"输入问题，查看下一个 token 的候选分布",
    "sparse":"输入查询，用教学笔记做 TF-IDF 检索",
    "train":"输入学习请求，观察意图分类器输出",
    "metrics":"本课读取训练结果，直接点击“跑实验”",
    "bio":"对“张明在杭州读书”输入七个 BIO 标签，用空格分隔",
    "attention":"输入三个缩放后得分，空格分隔，例如 0 1.1 2",
    "contrast":"输入学习请求，查看投影空间里最接近的样例",
    "schema":"粘贴针对本课第 1 题的 JSON，检查格式和证据",
    "rag":"输入训练实验或数据划分问题，用固定的三篇教学笔记核对",
    "tools":"输入关于第一次或第二次实验学习率的问题",
    "capstone":"第一行 主体 | 数据集 | 指标，后续每行一句。或询问补查前后答对题数的增量。"
}
PAGES={"token":"推理实验.html","decode":"推理实验.html","attention":"推理实验.html",
       "sparse":"检索实验.html","rag":"语义检索实验.html","tools":"语义检索实验.html",
       "capstone":"语义检索实验.html"}
SECTIONS=("助教","练习","执行过程","模型补充")


class StudyRoom:
    def __init__(self,host,state=DEFAULT_STATE):
        self.host=host
        self.root=host.root
        self.tutor=Tutor(host.bot.engine)
        self.progress=Progress(state)
        self.pos=self.progress.cursor
        self.events=queue.Queue()
        self.busy=self.quitting=self.active=False
        self.last_grade=None
        self.last_lab=""
        self.controls=[]
        self.frame=outer=panel(self.root)

        def btn(parent,text,command,primary=False,**packing):
            b=button(parent,text,command,primary)
            b.pack(**packing)
            self.controls.append(b)
            return b

        top=panel(outer)
        top.pack(fill="x",pady=(0,12))
        label(top,"NLP 研习室",17,INK,True).pack(side="left")
        btn(top,"笔记问答",self.leave,side="right",padx=(6,0))
        btn(top,"释放模型",self.release,side="right")
        self.model=ttk.Combobox(top,values=list(MODELS),textvariable=host.selected,
                                state="readonly",font=(FONT,10),width=20)
        self.model.pack(side="right",padx=10)
        self.model.bind("<<ComboboxSelected>>",self.switch)
        label(top,"离线 CPU",9,ACCENT,True).pack(side="right")

        bottom=panel(outer)
        bottom.pack(side="bottom",fill="x",pady=(8,0))
        self.status=label(bottom,"",9,MUTED,anchor="w")
        self.status.pack(side="left",fill="x",expand=True)
        self.stop_button=button(bottom,"停止生成",self.stop)
        self.stop_button.pack(side="right")
        self.stop_button.configure(state="disabled")
        self.auto=tk.BooleanVar(value=True)
        self.auto_box=tk.Checkbutton(bottom,bg=BG,activebackground=BG,fg=ACCENT,command=self.mode_changed,
            text="答对后自动继续",font=(FONT,10),variable=self.auto)
        self.auto_box.pack(side="right",padx=(4,9))
        self.controls.append(self.auto_box)

        side=panel(outer,"#e3ede9",width=193)
        side.pack(side="left",fill="y",padx=(0,12))
        side.pack_propagate(False)
        self.count=label(side,"",11,ACCENT,True)
        self.count.pack(anchor="w",padx=12,pady=(12,6))
        self.meter=ttk.Progressbar(side,length=150,maximum=len(ITEMS),mode="determinate")
        self.meter.pack(fill="x",padx=12,pady=(0,10))
        btn(side,"学习总览",lambda:self.open_page("NLP学习手册.html"),side="bottom",fill="x",padx=9,pady=(0,9))
        self.review_btn=btn(side,"复习错题",self.review,side="bottom",fill="x",padx=9,pady=(0,6))
        btn(side,"下一项",self.next_item,side="bottom",fill="x",padx=9,pady=6)
        navbox=panel(side,side["bg"])
        navbox.pack(fill="both",expand=True,padx=4)
        self.nav=tk.Listbox(navbox,selectmode="browse",bg=side["bg"],fg=INK,bd=0,
                           highlightthickness=0,selectbackground=ACCENT,selectforeground="white",
                           exportselection=False,font=(FONT,10),activestyle="none",height=4,width=18)
        nav_scroll=ttk.Scrollbar(navbox,orient="vertical",command=self.nav.yview)
        self.nav.configure(yscrollcommand=nav_scroll.set)
        nav_scroll.pack(side="right",fill="y")
        self.nav.pack(side="left",fill="both",expand=True)
        self.nav.bind("<<ListboxSelect>>",self.pick)
        self.nav.bind("<Up>",lambda e:self.step_unit(-1))
        self.nav.bind("<Down>",lambda e:self.step_unit(1))

        workspace=panel(outer)
        workspace.pack(fill="both",expand=True)
        self.title=label(workspace,"",14,INK,True)
        self.title.pack(anchor="w",pady=(0,5))
        editor=panel(workspace,PAPER)
        editor.pack(side="bottom",fill="x",pady=(10,0))
        row=panel(editor,PAPER)
        row.pack(side="bottom",fill="x",padx=9,pady=(2,8))
        self.mode=ttk.Combobox(row,state="readonly",values=list(ACTIONS),font=(FONT,10),width=10)
        self.mode.current(0)
        self.mode.pack(side="left",padx=(2,6))
        self.mode.bind("<<ComboboxSelected>>",self.mode_changed)
        self.send=btn(row,"发送",self.submit,True,side="right")
        self.input_help=label(row,"",9,MUTED,anchor="w",justify="left")
        self.input_help.pack(side="left",fill="x",expand=True)
        self.input_help.bind("<Configure>",lambda event:self.input_help.configure(wraplength=max(100,event.width-8)))
        self.entry=tk.Text(editor,height=2,width=5,wrap="char",font=(FONT,11),padx=11,pady=8,undo=False,
                           relief="flat",fg=INK,insertbackground=INK,highlightthickness=1,
                           highlightbackground=LINE,highlightcolor=ACCENT)
        self.entry.pack(side="top",fill="both",expand=True)
        self.entry.bind("<Control-Return>",self.ctrl_submit)

        panes=panel(workspace)
        panes.pack(fill="both",expand=True)
        panes.columnconfigure(0,weight=43,uniform="lessons")
        panes.columnconfigure(1,weight=57,uniform="lessons")
        panes.rowconfigure(0,weight=1)
        left=panel(panes,PAPER)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,9))
        line=panel(left,PAPER)
        line.pack(fill="x",padx=7,pady=(6,0))
        label(line,"本课要点",11,ACCENT,True).pack(side="left",padx=6)
        btn(line,"实验图表",self.page,side="right")
        btn(left,"开放研究任务",self.project,side="bottom",fill="x",padx=8,pady=(0,7))
        bar=panel(left,PAPER)
        bar.pack(side="bottom",fill="x",padx=7,pady=7)
        btn(bar,"助教带读",self.teach,True,side="left",expand=True,fill="x",padx=(0,3))
        btn(bar,"跑实验",self.run_lab,side="left",expand=True,fill="x")
        self.read=reader(left)
        self.tabs=ttk.Notebook(panes)
        self.tabs.grid(row=0,column=1,sticky="nsew")
        pages=[]
        for name in SECTIONS:
            page=panel(self.tabs,PAPER)
            self.tabs.add(page,text=name)
            pages.append(page)
        chat_actions=panel(pages[0],PAPER)
        chat_actions.pack(side="bottom",fill="x",padx=6,pady=(0,6))
        btn(chat_actions,"本课练习",self.quiz,True,side="left")
        btn(chat_actions,"解读结果",self.interpret,side="left",padx=3)
        btn(chat_actions,"清空",self.clear_chat,side="right")
        quiz_actions=panel(pages[1],PAPER)
        quiz_actions.pack(side="bottom",fill="x",padx=6,pady=(0,6))
        btn(quiz_actions,"提示",self.hint,side="left")
        btn(quiz_actions,"查看解析",self.solution,side="left")
        btn(quiz_actions,"助教讲评",self.critique,side="right")
        self.chat,self.task,self.trace,self.draft=[reader(p) for p in pages]
        self.tabs.bind("<<NotebookTabChanged>>",self.tab_changed)
        self.populate()

    def enter(self):
        self.frame.pack(fill="both",expand=True,padx=16,pady=13)
        self.root.title("NLP 研习室 · 本机学习")
        self.root.protocol("WM_DELETE_WINDOW",self.close)
        self.active=True
        self.entry.focus_set()
        self.schedule()

    def schedule(self):
        if getattr(self,"timer",None):
            self.root.after_cancel(self.timer)
        self.timer=self.root.after(75,self.listen)

    def leave(self):
        if self.busy:return
        self.clear_chat()
        self.draw_question()
        self.set_mode("智能选择")
        self.tabs.select(0)
        self.tutor.clear()
        self.active=False
        self.frame.pack_forget()
        self.host.return_to_notes()

    def close(self):
        if self.busy:
            self.quitting=True
            self.stop()
            return
        self.active=False
        self.tutor.clear()
        self.host.close()

    def page(self):
        self.open_page(PAGES.get(COURSE[self.pos[0]].lab,"NLP学习手册.html"))

    def open_page(self,name):
        path=ROOT/name
        if path.is_file():
            os.startfile(str(path))
        else:
            self.status.configure(text="未找到 "+name,fg=ALERT)

    def entry_text(self):
        return self.entry.get("1.0","end-1c").strip()

    def clear_entry(self):
        self.entry.delete("1.0","end")

    def update_nav(self):
        n=self.progress.count()
        self.count.configure(text=f"课程进度   {n} / {len(ITEMS)}")
        self.meter.configure(value=n)
        self.review_btn.configure(text=f"复习错题   {len(self.progress.review())}")
        self.nav.delete(0,"end")
        for i,u in enumerate(COURSE):
            marker="✓" if self.progress.count(i)==2 else ("◐" if self.progress.count(i)==1 else " ")
            self.nav.insert("end",f" {marker} {i+1:02d}  {u.title}")
        self.nav.selection_set(self.pos[0])
        self.nav.activate(self.pos[0])
        self.nav.see(self.pos[0])

    def populate(self):
        i,j=self.pos
        u=COURSE[i]
        self.title.configure(text=f"{i+1:02d}   {u.title}")
        self.update_nav()
        write(self.read,(u.goal+"\n\n","title"),(u.concept+"\n\n",""),
             ("放进我们的助手\n","title"),(u.example+"\n\n",""),
             ("需要警惕\n","warn"),(u.pitfall,""))
        self.clear_chat()
        self.draw_question()
        self.status.configure(text=self.progress.warning or "本机学习 · 仅保存题号和答题状态",fg=MUTED)
        self.mode_changed()

    def clear_chat(self):
        self.tutor.memory=[]
        self.last_question=""
        self.last_grade=None
        self.last_lab=""
        self.clear_entry()
        u=COURSE[self.pos[0]]
        write(self.chat,("从一个问题开始\n\n","title"),(u.prompt+"\n\n","answer"),
              ("点击“助教带读”让模型讲解，或在下方输入自己的问题。点击“跑实验”查看实际结果，在“执行过程”检查工具选择。\n\n","small"),
              ("每课两项练习和一项研究任务。客观练习由程序判定，模型提供参考意见。可直接输入“下一步”或“复习错题”。","small"))
        write(self.trace,("当前没有工具调用。","small"))
        write(self.draft,("这里显示本地模型的自由生成内容。请先读课程要点，注意小模型可能答错。","small"))

    def draw_question(self,feedback=None):
        i,j=self.pos
        t=COURSE[i].exercises[j]
        state="已通过" if self.progress.passed(self.pos) else "待完成"
        rows=[]
        if feedback:rows.append((feedback+"\n\n","small"))
        rows.extend([(f"第 {i+1} 课 · 第 {j+1} 题 / 2　{state}\n","title"),(t.text+"\n\n","answer"),
                    ("可在下方直接作答。查看提示和解析不会增加通过数。","small")])
        write(self.task,*rows)

    def pick(self,event=None):
        if not self.busy and self.nav.curselection():
            i=self.nav.curselection()[0]
            if i!=self.pos[0]:self.goto(self.progress.first(i))

    def step_unit(self,change):
        nxt=max(0,min(len(COURSE)-1,self.pos[0]+change))
        if not self.busy:self.goto(self.progress.first(nxt))
        return "break"

    def goto(self,pos,quiz=False):
        if self.busy:return
        self.pos=pos
        self.last_grade=None
        self.progress.cursor=pos
        self.progress.save()
        self.populate()
        self.tabs.select(1 if quiz else 0)
        self.set_mode("提交答案" if quiz else "智能选择")

    def review(self):
        todo=self.progress.review()
        if todo:self.goto(todo[0],True)
        else:self.status.configure(text="没有待订正的练习。",fg=ACCENT)

    def next_item(self):
        nxt=self.progress.upcoming(self.pos)
        if nxt is None:
            self.status.configure(text="24 项已全部通过。可以回顾任一章的实验。",fg=ACCENT)
        else:
            self.goto(nxt,True)

    def tab_changed(self,event=None):
        if self.busy:return
        if self.tabs.index("current")==1:
            if self.mode.get()!="提交答案":
                self.clear_entry()
                self.set_mode("提交答案")
        elif self.tabs.index("current")==0 and self.mode.get()=="提交答案":
            self.clear_entry()
            self.set_mode("智能选择")

    def set_mode(self,mode):
        self.mode.set(mode)
        self.mode_changed()

    def mode_changed(self,event=None):
        mode=ACTIONS[self.mode.get()]
        task=COURSE[self.pos[0]].exercises[self.pos[1]]
        if mode=="grade":
            note={"number":"按顺序填数值，支持分数、百分数、三位小数。",
                  "tags":"输入标签或动作，用空格分隔。","record":"输入一个 JSON 对象，保留字段类型。"}[task.kind]
        elif mode=="lab":
            note=PARAMS[COURSE[self.pos[0]].lab]
        elif mode=="project":
            note="输入你的方案，最多 450 字。模型提供建议，不计入客观题进度。"
        else:
            note="输入问题，Ctrl + 回车发送。留空可使用本课示例。"
        self.input_help.configure(text=note)
        self.send.configure(text={"grade":"核对并继续" if self.auto.get() else "核对答案","lab":"执行"}.get(mode,"发送"))
        if event is not None:
            self.tabs.select(1 if mode=="grade" else 0)

    def ctrl_submit(self,event=None):
        if not self.busy:self.submit()
        return "break"

    def quiz(self):
        self.clear_entry()
        self.draw_question()
        self.tabs.select(1)
        self.set_mode("提交答案")
        self.entry.focus_set()

    def hint(self):
        item=COURSE[self.pos[0]].exercises[self.pos[1]]
        write(self.task,("\n\n提示　"+item.hint,"title"),append=True)
        self.task.see("end")

    def solution(self):
        item=COURSE[self.pos[0]].exercises[self.pos[1]]
        write(self.task,("\n\n参考　"+display(item.expected)+"\n","title"),(item.solution,"small"),append=True)
        self.task.see("end")

    def check(self):
        position=self.pos
        item=COURSE[position[0]].exercises[position[1]]
        raw=self.entry_text()
        g=self.progress.submit(position,raw,self.auto.get())
        self.tabs.select(1)
        if not g.valid:
            self.draw_question("格式提示　"+g.reason)
            self.status.configure(text="格式未通过，不计入尝试次数。",fg=ALERT)
            return
        latest=(position,g.reason+" 学生本次作答："+raw[:180])
        self.last_grade=latest
        self.update_nav()
        if not g.passed:
            self.draw_question(g.reason+"\n提示　"+item.hint)
            self.status.configure(text=self.progress.warning or "已加入复习。更正通过后将自动移出。",fg=ALERT)
            self.entry.focus_set()
            self.entry.tag_add("sel","1.0","end-1c")
            return
        self.clear_entry()
        feedback=f"第 {position[0]+1} 课 · 第 {position[1]+1} 题已通过。"+item.solution
        if self.progress.count()==len(ITEMS):
            write(self.task,("全部 24 项已通过\n\n","title"),(feedback+"\n\n",""),
                 ("综合应用已完成。回到“笔记问答”，使用一篇获准的公开资料，写出两个可回答问题和一个缺依据问题，逐条核对引用。","answer"))
            self.status.configure(text=self.progress.warning or "学习记录已保存。可任选章节重做。",fg=ACCENT)
            return
        if self.progress.cursor!=position:
            self.pos=self.progress.cursor
            self.populate()
            self.last_grade=latest
        self.draw_question(feedback)
        self.status.configure(text=self.progress.warning or ("已自动进入下一项。" if self.auto.get() else "已通过。可点击“下一项”。"),fg=ACCENT)
        self.set_mode("提交答案")
        self.entry.focus_set()

    def critique(self):
        if self.last_grade is None:
            self.status.configure(text="请先提交本课的一道练习，再让模型讲评。",fg=ALERT)
            return
        (i,j),reason=self.last_grade
        self.request("review",f"讲评第 {i+1} 课第 {j+1} 题",check=reason,target=(i,j))

    def teach(self):
        self.request("explain",COURSE[self.pos[0]].prompt)

    def project(self):
        challenge=PROJECTS[self.pos[0]]
        self.tabs.select(0)
        self.clear_entry()
        self.set_mode("研究讲评")
        write(self.chat,("开放研究任务\n\n","title"),(challenge.assignment+"\n\n","answer"),
              ("提交前核对\n","title"),("\n".join("· "+r for r in challenge.rubric),""),
              ("\n\n在下方写出思路，点击发送获得模型讲评。任务文本仅在本次运行中使用。","small"))
        self.entry.focus_set()

    def run_lab(self):
        self.request("lab","")

    def interpret(self):
        if not self.last_lab:
            self.status.configure(text="先运行本课实验，再解读实际结果。",fg=ALERT)
            return
        self.request("explain","请结合刚才的实验，说明最重要的现象和一条局限。",example=self.last_lab[:320])

    def submit(self):
        mode=ACTIONS[self.mode.get()]
        if mode in ("auto","compare","explain"):
            command=self.entry_text().strip(" 。！")
            actions={"下一步":self.next_item,"下一项":self.next_item,"复习错题":self.review,
                     "跑实验":self.run_lab,"本课练习":self.quiz,"研究任务":self.project,
                     "下一课":lambda:self.step_unit(1),"上一课":lambda:self.step_unit(-1)}
            if command in actions:
                self.clear_entry()
                actions[command]()
                return
        if mode=="grade":
            self.check()
        elif mode=="project":
            if self.entry_text():
                self.request(mode,self.entry_text())
            else:
                self.project()
        elif mode=="lab":
            self.request(mode,"",example=self.entry_text())
        else:
            text=self.entry_text() or COURSE[self.pos[0]].prompt
            self.request(mode,text)

    def request(self,mode,text,example="",check=None,target=None):
        i,j=target or self.pos
        model=self.model.get()
        self.last_question=text if text else "实验 · "+COURSE[i].title
        self.start(lambda:self.tutor.answer(i,model,text,mode,j,example,
                         lambda s:self.events.put(("step",s)),review=check),"准备学习工具")

    def switch(self,event=None):
        name=self.model.get()
        self.tutor.clear()
        self.start(lambda:self.tutor.engine.select(name),"切换模型 · "+name)

    def release(self):
        self.tutor.clear()
        self.start(self.host.bot.release,"释放本地模型和检索索引")

    def controls_enabled(self,allowed):
        self.busy=not allowed
        for w in self.controls+[self.nav,self.entry]:
            w.configure(state="normal" if allowed else "disabled")
        for w in (self.mode,self.model):
            w.configure(state="readonly" if allowed else "disabled")
        self.stop_button.configure(state="disabled" if allowed else "normal")

    def start(self,operation,message):
        if self.busy:return
        self.controls_enabled(False)
        self.tutor.engine.cancel.clear()
        write(self.trace,(message+"\n","title"))
        self.tabs.select(2)
        self.status.configure(text=message,fg=ACCENT)

        def run():
            try:self.events.put(("done",operation()))
            except InterruptedError:self.events.put(("stop",None))
            except Exception as error:self.events.put(("error",str(error) or type(error).__name__))
        threading.Thread(target=run,daemon=True).start()

    def stop(self):
        self.tutor.engine.cancel.set()
        self.stop_button.configure(state="disabled")
        self.status.configure(text="正在停止本轮计算…",fg=ALERT)

    def listen(self):
        if not self.active:return
        while not self.events.empty():
            kind,result=self.events.get()
            if kind=="step":
                self.status.configure(text=result[:40],fg=MUTED)
                write(self.trace,("• "+result+"\n","small"),append=True)
                continue
            self.controls_enabled(True)
            if self.quitting:
                self.close()
                return
            if kind in ("error","stop"):
                reason=result if kind=="error" else "已经停止。"
                write(self.trace,("\n"+reason,"warn"),append=True)
                self.status.configure(text=reason[:38],fg=ALERT)
                self.tabs.select(2)
            elif not isinstance(result,Reply):
                active=self.tutor.engine.name
                status=f"已加载 {active}" if active else "已释放模型"
                self.status.configure(text=status,fg=ACCENT)
                write(self.trace,(status,"small"),append=True)
            else:
                self.show_reply(result)
            self.entry.focus_set()
        self.schedule()

    def show_reply(self,r):
        model=self.model.get()
        write(self.trace,("本次执行\n\n","title"),
              *((f"{i}.  {msg}\n","small") for i,msg in enumerate(r.trace,1)),
              (f"\n完成 · {r.seconds:.2f} 秒","title"))
        if r.action=="quiz":
            if r.topic!=self.pos[0] and 0<=r.topic<len(COURSE):
                self.goto(self.progress.first(r.topic),True)
                write(self.trace,("选择章节 · "+COURSE[r.topic].title+"\n","title"),
                      *((msg+"\n","small") for msg in r.trace))
            self.quiz()
        elif r.action=="lab":
            self.last_lab=r.text
            self.tabs.select(0)
            write(self.chat,("实验结果 · "+COURSE[r.topic].title+"\n\n","title"),(r.text+"\n\n",""),
                  ("在输入框左下方选“实验输入”可改变输入。点“解读结果”让模型分析。","small"))
            write(self.draft,("本轮显示实验工具的直接结果。","small"))
            self.clear_entry()
            self.set_mode("智能选择")
        else:
            self.tabs.select(0)
            self.clear_entry()
            self.set_mode("智能选择")
            write(self.chat,(self.last_question+"\n\n","title"))
            if r.experiment:
                write(self.chat,("课程核对依据\n","title"),(r.experiment+"\n\n",""),append=True)
            if r.action=="fallback":
                write(self.chat,("模型没有给出有效回答，展示课程参考。\n","warn"),(r.text,""),append=True)
            elif r.action=="review" or self.last_question==COURSE[r.topic].prompt:
                write(self.chat,("打开“模型补充”查看 "+model+" 的独立讲解，并对照上方依据检查定义、数字和例子。","small"),append=True)
            else:
                write(self.chat,(model+" · 模型生成，请对照要点\n","small"),(r.text,""),append=True)
            write(self.draft,(("课程回退" if r.action=="fallback" else "本地生成 · "+model)+"\n\n","title"),(r.text,""),
                  ("\n\n输出供对照阅读，不能代替实验结果或评分依据。","small"))
        self.status.configure(text=f"已完成 · {r.seconds:.1f} 秒　可查看“执行过程”",fg=ACCENT)
