"""回归验证。只用临时学习记录，把窗口移到屏幕外，保持用户进度不变。"""
from pathlib import Path
import sys, tempfile, time, traceback
from desktop import Desktop, tk
from study_ui import StudyRoom
from study_grading import ITEMS, COURSE, Progress, display

errors=[]
events=[]
sys.addaudithook(lambda e,a:events.append(e) if e.startswith(("socket.","urllib.","http.")) and e!="socket.gethostname" else None)
root=tk.Tk()
root.withdraw()
def check():
    root.update()
    assert not errors,errors
    if ui.busy:
        start=time.monotonic()
        while ui.busy:
            root.update()
            if time.monotonic()-start>120:raise RuntimeError("test timed out")
            time.sleep(.04)
        root.update()
    assert not errors,errors
    assert "停止" in ui.status.cget("text") or not ui.trace.tag_ranges("warn"),ui.trace.get("1.0","end")

def run():
    global ui
    root.report_callback_exception=lambda *e:errors.append("".join(traceback.format_exception(*e)))
    app=Desktop(root)
    root.geometry("1110x750+-4000+-4000")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'progress.json'
        app.study=ui=StudyRoom(app,path)
        app.open_study()
        root.deiconify()
        root.update()
        for width,height in ((835,575),(1110,760)):
            root.geometry(f"{width}x{height}+-4000+-4000")
            root.update()
            for widget in (ui.entry,ui.nav,ui.read,ui.chat,ui.model,ui.send):
                assert widget.winfo_ismapped(),[widget,widget.winfo_ismapped()]
            print('geometry',width,ui.chat.winfo_width(),ui.read.winfo_width(),ui.nav.winfo_height(),ui.entry.winfo_width(),flush=True)
            for w in ui.controls:
                if w.winfo_ismapped() and w.winfo_width()<w.winfo_reqwidth()-8:
                    print('narrow',w.cget('text'),w.winfo_width(),w.winfo_reqwidth(),flush=True)
        ui.run_lab()
        check()
        assert "ID" in ui.chat.get("1.0","end")
        ui.quiz()
        check()
        assert ui.mode.get()=="提交答案"
        ui.entry.insert("1.0","1 4")
        ui.submit()
        check()
        assert not ui.progress.passed((0,0)) and ui.progress.review()==[(0,0)]
        ui.review()
        check()
        ui.hint()
        assert '提示' in ui.task.get("1.0","end")
        for pos in ITEMS:
            assert ui.pos==pos,(pos,ui.pos)
            ex=COURSE[pos[0]].exercises[pos[1]]
            ui.clear_entry()
            ui.entry.insert("1.0",display(ex.expected))
            ui.submit()
            check()
            assert ui.progress.passed(pos), (pos,ui.mode.get(),ui.task.get("1.0","end"))
            assert Progress(path).cursor==ui.pos
        assert ui.progress.count()==24 and '全部 24' in ui.task.get('1.0','end')
        assert "gain" not in path.read_text(encoding="utf8")
        assert not ui.progress.review()
        print('PASS 24 exercise flow, wrong-answer review, persistence',flush=True)
        ui.goto((7,0))
        ui.teach()
        check()
        print('tutor',ui.chat.get('1.0','end')[:130],flush=True)
        assert ui.tutor.engine.generated>0
        assert "学习动作" in ui.chat.get('1.0','end')
        assert ui.draft.get('1.0','end').strip()
        ui.project()
        ui.entry.insert("1.0","在判断动作时，把解释精确率当正例，把出一道精确率的题当负例。")
        ui.submit()
        check()
        assert '建议优先复核' in ui.chat.get("1.0","end")
        assert ui.progress.count()==24
        ui.set_mode('智能选择')
        ui.entry.insert("1.0","下一课")
        ui.submit()
        check()
        assert ui.pos[0]==8
        ui.set_mode('智能选择')
        ui.entry.insert("1.0","请出一道对比学习的题。")
        ui.submit()
        check()
        assert ui.pos[0]==7 and ui.tabs.index("current")==1 and ui.mode.get()=="提交答案"
        ui.entry.insert("1.0","0.1 0.2")
        ui.submit()
        check()
        ui.critique()
        check()
        assert ui.tutor.engine.generated>0
        ui.model.current(1)
        ui.model.event_generate("<<ComboboxSelected>>")
        check()
        assert ui.tutor.engine.name=='DeepSeek-R1 1.5B'
        ui.goto((10,0))
        ui.run_lab()
        check()
        assert '0.01' in ui.chat.get("1.0","end")
        ui.goto((11,0))
        ui.set_mode("实验输入")
        ui.entry.insert("1.0","方法乙 | 开发集 | 召回率\n方法甲在开发集的召回率为78%。\n方法乙在开发集的召回率为81%。")
        ui.submit()
        check()
        assert "81%" in ui.chat.get("1.0","end") and '"source": 2' in ui.chat.get("1.0","end")
        print('PASS model switch, tool decision, assessment',flush=True)
        ui.teach()
        ui.stop()
        check()
        ui.release()
        check()
        assert ui.tutor.engine.name is None
        ui.entry.insert("1.0","临时草稿-123")
        ui.tutor.memory=[(2,"model","private","test")]
        ui.last_grade=((1,0),"临时草稿-123")
        ui.leave()
        root.update()
        assert app.body.winfo_ismapped()
        app.open_study()
        root.update()
        assert ui.frame.winfo_ismapped()
        assert ui.last_grade is None and not ui.tutor.memory and not ui.entry_text()
        assert "临时草稿" not in path.read_text(encoding="utf8")
        assert not events,events
        print('PASS return to notes, switch back, no network',flush=True)
try:run()
finally:root.destroy()
