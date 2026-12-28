"""断网自检。用临时教学数据运行真实推理，不打开个人笔记。"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

network_events = []


def audit(event, args):
    if event in ("socket.connect", "socket.bind", "socket.sendto",
                 "socket.getaddrinfo", "http.client.connect", "urllib.Request"):
        network_events.append(event)


def main():
    sys.addaudithook(audit)
    from agent import Agent, DEFAULT, MODELS
    from local_engine import model_path
    with TemporaryDirectory(prefix="note-assistant-") as directory:
        test_dir = Path(directory)
        test_dir.joinpath("示例.md").write_text(
            "第一次实验的学习率是 0.1。前三轮训练损失依次为 0.80、1.05、0.92，先上升后下降。\n\n"
            "第二次实验把学习率改为 0.01，其他设置保持不变。前三轮训练损失依次为 0.80、0.62、0.51，连续下降。"
            "这两次实验不足以确定最优学习率。", encoding="utf-8")
        agent = Agent(test_dir)
        try:
            for model in (*MODELS, DEFAULT):
                print("准备加载", model, flush=True)
                load = agent.engine.select(model)
                if Path(agent.engine.llm.model_path).resolve() != model_path(model):
                    raise RuntimeError("加载的权重与所选模型不符。")
                out = agent.ask("第二次实验的学习率是多少？", model)
                print(f"加载 {load:.2f} 秒，回答 {out.elapsed:.2f} 秒，{out.tokens} token。")
                print(out.answer, [p.ref for p in out.sources()], flush=True)
                if "0.01" not in out.answer or not out.tokens or not any(p.number == 2 for p in out.sources()):
                    raise RuntimeError("答案或出处未通过，请人工复核。")
                missing = agent.ask("第三次实验的学习率是多少？", model)
                if missing.grounded or "依据" not in missing.answer:
                    raise RuntimeError("缺依据测试未通过。")
        finally:
            agent.release()
    if network_events:
        raise RuntimeError(f"发现 Python 网络操作：{network_events}")
    print("通过：两份本地权重、双向切换、数字与出处、缺依据处理。未检测到 Python 联网操作。")


if __name__ == "__main__":
    main()
