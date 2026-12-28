"""Windows 桌面入口。模型计算只在一个工作线程中排队，界面线程只负责交互。"""
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from agent import Agent, MODELS, DEFAULT
from retrieval import NOTES, SEARCH_NAMES, DEFAULT_SEARCH
from local_engine import ROOT

# pythonw.exe 没有控制台。llama.cpp 初始化期间会临时重定向这两个文件描述符。
for fd, stream in ((1, "stdout"), (2, "stderr")):
    if getattr(sys, stream) is None:
        quiet = open(os.devnull, "w", encoding="utf-8")
        if quiet.fileno() != fd:
            os.dup2(quiet.fileno(), fd)
        setattr(sys, stream, quiet)

from ui_common import (BG,PAPER,INK,MUTED,LINE,ACCENT,TINT,ALERT,FONT,
                       panel,label,button,reader,write)

INTRO = """在下方输入问题。优先检索 notes 目录，若不存在则检索 samples 中的示例，按空行区分段落。

选择 BGE 查找语义相近的段落，或切换到 TF-IDF 对照字面匹配。右侧“运行记录”显示相似度和补查过程。"""
HELP = """01   权重与量化

GGUF 文件保存模型参数和分词信息。Q4_K_M 用分块量化缩小大部分权重。模型在本机 CPU 上运行，每次切换先释放旧模型。

02   检索与补查

BGE 分别将问题和原文编码为 512 维向量，比较两者的余弦相似度。TF-IDF 更依赖字面重合。两种方法的分数不能直接比较。

BGE 的 0.40 门槛来自教学样例。先取最多两段，必要时补读相邻段。高分不能证明材料足以回答问题。

03   生成与核对

模型收到原问题和候选原文，再逐个生成 token。程序检查部分限定条件和数值，并列出原文供复核。数字在材料里出现过，仍可能对应错对象。

04   数据范围

每轮单独提问。助手不使用云端接口，不保存对话文件。请只使用获准放在这台设备上的资料。新增 UTF-8 的 .md 笔记后重新提问即可。"""


class Desktop:
    def __init__(self, root):
        self.root = root
        self.bot = Agent()
        self.busy = self.quitting = False
        self.events = queue.Queue()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        root.title("离线笔记助手")
        root.configure(bg=BG)
        w, h = min(1100, root.winfo_screenwidth()-48), min(795, root.winfo_screenheight()-90)
        root.geometry(f"{w}x{h}+{max(0, (root.winfo_screenwidth()-w)//2)}+{max(0,(root.winfo_screenheight()-h)//2-15)}")
        root.minsize(min(835,w),min(575,h))
        root.option_add("*Font", (FONT,10))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(12,7))
        style.map("TNotebook.Tab", background=[("selected", PAPER)], foreground=[("selected", ACCENT)])
        style.configure("Vertical.TScrollbar", troughcolor=PAPER, background=LINE, borderwidth=0, arrowsize=12)

        self.study = None
        body = self.body = panel(root)
        body.pack(fill="both",expand=True,padx=22,pady=16)
        head = panel(body)
        head.pack(fill="x",pady=(0,12))
        label(head,"离线笔记助手",18,INK,True).pack(side="left")
        self.show_course=button(head,"NLP 研习室",self.open_study,True)
        self.show_course.pack(side="left",padx=18)
        label(head,"本机 CPU   /   无云端接口",10,ACCENT,True).pack(side="right")
        tools = panel(body,PAPER)
        tools.pack(fill="x",pady=(0,14))
        label(tools,"模型",10,MUTED).pack(side="left",padx=(15,9))
        self.selected=tk.StringVar(value=DEFAULT)
        self.selector=ttk.Combobox(tools, values=list(MODELS), state="readonly", width=21,
                                   font=(FONT,11),textvariable=self.selected)
        self.selector.pack(side="left",pady=10,padx=(0,10))
        self.selector.bind("<<ComboboxSelected>>",self.switch)
        self.load_state=label(tools,"首次提问时加载",10,MUTED)
        self.load_state.pack(side="left")
        self.method=ttk.Combobox(tools, values=list(SEARCH_NAMES.values()), state="readonly",
                                 width=13,font=(FONT,10))
        self.method.set(SEARCH_NAMES[DEFAULT_SEARCH])
        self.method.pack(side="left",padx=10)
        self.method.bind("<<ComboboxSelected>>",self.change_mode)
        self.release=button(tools,"释放模型",self.unload)
        self.release.pack(side="right",padx=8)
        self.only_notes=tk.BooleanVar(value=True)
        self.scope=tk.Checkbutton(tools,text="依据笔记回答",variable=self.only_notes,
                                  command=self.change_mode, bg=PAPER,fg=ACCENT,activebackground=PAPER,
                                  cursor="hand2",font=(FONT,10,"bold"))
        self.scope.pack(side="right",padx=7)
        composer=panel(body,PAPER)
        composer.pack(side="bottom",fill="x",pady=(11,0))
        actions=panel(composer,PAPER)
        actions.pack(side="right",padx=(4,12),pady=6)
        self.send=button(actions,"提问",self.ask,True)
        self.send.pack(fill="x")
        self.cancel=button(actions,"停止",self.stop)
        self.cancel.pack(fill="x",pady=(2,0))
        self.cancel.configure(state="disabled")
        self.input=tk.Text(composer,height=3,width=1,wrap="char",relief="flat",
                           padx=15,pady=10,fg=INK,insertbackground=INK,
                           font=(FONT,12),undo=False,highlightthickness=0)
        self.input.pack(side="top",fill="both",expand=True)
        self.input.bind("<Return>",self.submit_enter)
        self.input.bind("<Control-Return>",self.submit_enter)
        self.input.bind("<Shift-Return>", lambda e: None)
        self.hint=label(composer,"回车发送　·　Shift + 回车换行　·　每轮独立，可保留问题换模型重试",9,MUTED)
        self.hint.pack(side="bottom",anchor="w",padx=13,pady=(0,6))
        row=panel(body)
        row.pack(side="bottom",fill="x",pady=(8,0))
        self.message=label(row,"就绪",10,MUTED,anchor="w")
        self.message.pack(side="left",fill="x",expand=True)
        self.clear=button(row,"清空",self.reset)
        self.clear.pack(side="right")
        self.example=button(row,"填入示例问题",self.example_question)
        self.example.pack(side="right",padx=6)
        split=panel(body)
        split.pack(fill="both",expand=True)
        split.grid_rowconfigure(0,weight=1)
        split.grid_columnconfigure(0,weight=55,uniform="pane")
        split.grid_columnconfigure(1,weight=45,uniform="pane")
        left=panel(split,PAPER)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,10))
        self.heading=label(left,"笔记问答",11,ACCENT,True)
        self.heading.pack(anchor="w",padx=15,pady=(10,1))
        self.answer=reader(left)
        self.tabs=ttk.Notebook(split)
        self.tabs.grid(row=0,column=1,sticky="nsew")
        self.refs,self.trace,self.help=[self.new_tab(t) for t in ("候选原文","运行记录","原理")]
        write(self.help,(HELP,"small"))
        self.reset()
        root.after(80,self.handle)
        self.input.focus_set()

    def new_tab(self,name):
        tab=panel(self.tabs,PAPER)
        self.tabs.add(tab,text=name)
        return reader(tab)

    def open_study(self):
        if self.busy:
            return
        if self.study is None:
            from study_ui import StudyRoom
            self.study=StudyRoom(self)
        self.bot.drop_index()
        self.body.pack_forget()
        self.study.enter()

    def return_to_notes(self):
        self.root.title("离线笔记助手")
        self.root.protocol("WM_DELETE_WINDOW",self.close)
        self.body.pack(fill="both",expand=True,padx=22,pady=16)
        self.load_state.configure(text="已加载" if self.bot.engine.name==self.selected.get() else "首次提问时加载")
        self.input.focus_set()

    def reset(self, clear_input=True):
        if self.busy:
            return
        self.bot.drop_index()
        if clear_input:
            self.input.delete("1.0","end")
        write(self.answer,(INTRO if self.only_notes.get() else "本轮仅使用模型已有知识，不读取笔记。生成结果可能有误。","small"))
        write(self.refs,("提问后可在这里核对文件名、段落号和原文。\n\n"+str(NOTES),"small"))
        write(self.trace,("等待操作。","small"))
        self.heading.configure(text="笔记问答" if self.only_notes.get() else "本地通用问答")
        self.message.configure(text="就绪",fg=MUTED)

    def change_mode(self, event=None):
        self.reset(False)
        self.method.configure(state="readonly" if self.only_notes.get() else "disabled")
        if not self.only_notes.get():
            write(self.refs,("本轮未启用笔记检索。","small"))

    def example_question(self):
        self.input.delete("1.0","end")
        self.input.insert("1.0","第二次实验的学习率是多少？" if self.only_notes.get() else "用一句话解释什么是过拟合。")
        self.input.focus_set()

    def submit_enter(self,event):
        self.ask()
        return "break"

    def set_busy(self,busy,cancellable=False):
        self.busy=busy
        for widget in (self.example,self.clear,self.release,self.send,self.scope,self.show_course):
            widget.configure(state="disabled" if busy else "normal")
        self.selector.configure(state="disabled" if busy else "readonly")
        self.method.configure(state="disabled" if busy or not self.only_notes.get() else "readonly")
        self.cancel.configure(state="normal" if cancellable else "disabled")
        self.input.configure(state="disabled" if busy else "normal")
        if not busy:
            self.input.focus_set()
            self.input.tag_add("sel","1.0","end-1c")

    def start(self,operation,status,cancellable=False):
        self.set_busy(True,cancellable)
        self.message.configure(text=status,fg=ACCENT)
        self.load_state.configure(text="处理中…")
        write(self.trace, (status+"\n","title"))
        self.tabs.select(1)
        def run():
            try:
                self.events.put(("done",operation()))
            except InterruptedError:
                self.events.put(("stopped",None))
            except Exception as exc:
                self.events.put(("error",str(exc) or type(exc).__name__))
        threading.Thread(target=run,daemon=True).start()

    def switch(self,event=None):
        model=self.selected.get()
        if self.busy or self.bot.engine.name==model:
            return
        self.change_mode()
        self.start(lambda: self.bot.engine.select(model),"释放原模型，加载 "+model)

    def unload(self):
        self.start(self.bot.release,"释放模型与检索索引")

    def ask(self):
        if self.busy:
            return
        question=self.input.get("1.0","end-1c").strip()
        if not question:
            self.message.configure(text="先输入问题，或点击“填入示例问题”。",fg=ALERT)
            return
        model=self.selected.get()
        use_notes=self.only_notes.get()
        method=list(SEARCH_NAMES)[self.method.current()]
        self.heading.configure(text=("笔记问答" if use_notes else "本地通用问答")+"  /  "+model)
        write(self.answer,(question+"\n\n","title"),("正在本机处理…","small"))
        write(self.refs,("等待本轮结果。","small"))
        self.bot.engine.cancel.clear()
        self.start(lambda: self.bot.ask(question,model,use_notes,
                   lambda text:self.events.put(("step",text)),method=method),"开始本轮",True)

    def stop(self):
        self.bot.engine.cancel.set()
        self.cancel.configure(state="disabled")
        self.message.configure(text="将在当前计算结束后停止…",fg=ALERT)

    def handle(self):
        while not self.events.empty():
            kind,payload=self.events.get()
            if kind=="step":
                self.message.configure(text=payload)
                write(self.trace,("•  "+payload+"\n","small"),append=True)
                continue
            self.set_busy(False)
            active=self.bot.engine.name
            self.load_state.configure(text="已加载" if active else "尚未加载")
            if self.quitting:
                self.close()
                return
            if kind=="error":
                self.message.configure(text="运行未完成，请查看提示",fg=ALERT)
                write(self.answer,("运行未完成\n\n","warn"),(payload,"small"))
            elif kind=="stopped":
                self.message.configure(text="本轮已停止",fg=MUTED)
                write(self.answer,("本轮已停止。","small"))
            elif payload is None or isinstance(payload,float):
                msg=(f"已加载 {active}，用时 {payload:.1f} 秒" if active else "已释放模型，提问时会重新加载")
                self.message.configure(text=msg,fg=ACCENT)
                write(self.trace,(msg,"small"),append=True)
            else:
                r=payload
                self.tabs.select(0)
                write(self.answer,(self.input.get("1.0","end-1c").strip()+"\n\n","title"),(r.answer,"answer"))
                if r.sources():
                    sources = "、".join(f"{p.source} 第{p.number}段" for p in r.sources())
                    write(self.answer,("\n\n参考出处　"+sources,"small"),append=True)
                refs=[]
                if r.evidence:
                    refs.append(("下列顺序与模型输入一致，补查段落紧邻原文。长段落仅显示节选。\n\n","small"))
                    for p in r.evidence:
                        refs.extend([(f"{p.source}  ·  第 {p.number} 段\n","title"),(p.text+"\n\n","small")])
                write(self.refs,*(refs or [("没有使用候选原文。","small")]))
                msg=f"用时 {r.elapsed:.1f} 秒　·　生成 {r.tokens} token　·　本轮结果未写入文件"
                self.message.configure(text=msg,fg=MUTED)
                write(self.trace,("\n"+msg,"small"),append=True)
        self.root.after(80,self.handle)

    def close(self):
        if self.busy:
            self.quitting=True
            self.stop()
            return
        self.bot.release()
        self.root.destroy()


def main():
    root=tk.Tk()
    try:
        import msvcrt
        # 仅锁定桌面程序，防止连续双击同时启动两个模型。
        guard=(ROOT/"runtime"/"desktop.lock").open("a+b")
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            root.withdraw()
            messagebox.showinfo("离线笔记助手","助手已在运行。请从任务栏切回已有窗口。")
            return
        app=Desktop(root)
        if "--study" in sys.argv:
            app.open_study()
        root.mainloop()
    except Exception as error:
        messagebox.showerror("启动失败",str(error))
        raise


if __name__=="__main__":
    main()
