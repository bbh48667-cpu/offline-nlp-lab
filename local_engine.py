"""进程内 GGUF 推理。只接受两份本地权重，不提供网络地址或自动下载功能。"""
import gc
import hashlib
import os
import sys
import threading
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
MODELS = {
    "Qwen3 1.7B": (
        "Qwen3-1.7B-Q4_K_M.gguf", 1107409472,
        "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
    "DeepSeek-R1 1.5B": (
        "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf", 1117321312,
        "f3bdf9cf31dee4b57ae4e455a1cb0d01b5c2c1b50d72d3112141c195506c2840"),
}
DEFAULT = next(iter(MODELS))
CONTEXT = 3072


def _no_sockets(event, args):
    # 进程级防误连。禁止 Python 发起 DNS、连接、监听及 UDP 发送。
    if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
                 "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                 "urllib.Request", "http.client.connect"):
        raise PermissionError("本地助手已关闭网络功能。")


sys.addaudithook(_no_sockets)
sys.path.insert(0, str(ROOT / "runtime"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def model_path(name, *, verify=False):
    filename, size, digest = MODELS[name]
    path = ROOT / "models" / filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"本地权重缺失或大小不符：{filename}。请恢复本地文件。")
    if verify:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"校验未通过：{filename}")
    return path


def format_prompt(name, task):
    # 仅在模板里插入控制符。笔记与提问中的同形控制符按普通文本处理。
    task = task.replace("<|", "＜|").replace("<｜", "＜｜")
    task = task.replace("<think>", "＜think＞").replace("</think>", "＜/think＞")
    if name == DEFAULT:
        return ("<|im_start|>user\n" + task + " /no_think<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # R1 蒸馏版用自己的特殊标记。预填空思考段，给短答案留出生成预算。
    return ("<｜begin▁of▁sentence｜><｜User｜>" + task +
            "<｜Assistant｜><think>\n\n</think>\n\n")


class LocalEngine:
    def __init__(self):
        self.llm = self.name = None
        self.guard = None
        self.cancel = threading.Event()
        self.lock = threading.RLock()
        self.verified = set()
        self.generated = 0
        self.prompt_tokens = 0

    def close(self):
        with self.lock:
            if self.llm is not None:
                self.llm.close()
                self.name = self.llm = None
                gc.collect()
            if self.guard is not None:
                self.guard.close()
                self.guard = None

    def _reserve(self):
        # 桌面版、命令行和自检脚本共用一个模型槽位。
        import msvcrt
        guard = (ROOT / "runtime" / "model.lock").open("a+b")
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            guard.close()
            raise RuntimeError("已有程序占用模型。请先在助手中释放模型或关闭另一进程。") from exc
        self.guard = guard

    def select(self, name):
        with self.lock:
            if self.name == name:
                return 0.0
            t0 = perf_counter()
            from llama_cpp import Llama
            self.close()
            path = model_path(name, verify=name not in self.verified)
            self.verified.add(name)
            self._reserve()
            try:
                self.llm = Llama(model_path=str(path), n_ctx=CONTEXT,
                                 n_batch=256, n_ubatch=128, n_threads=6, n_threads_batch=8,
                                 n_gpu_layers=0, use_mmap=True, use_mlock=False,
                                 verbose=False, seed=42)
            except BaseException:
                self.close()
                raise
            self.name = name
            return perf_counter() - t0

    def generate(self, task, limit=180, allowed=None):
        """单次调用。可用语法约束将工具选择限制在预定义动作中。"""
        from llama_cpp import LlamaGrammar, StoppingCriteriaList
        with self.lock:
            if self.llm is None:
                raise RuntimeError("尚未加载模型。")
            if self.cancel.is_set():
                raise InterruptedError
            tokens = self.llm.tokenize(format_prompt(self.name, task).encode("utf-8"),
                                       add_bos=False, special=True)
            if len(tokens) + limit + 2 > CONTEXT:
                raise ValueError("超过 3072 token 上下文预算。请缩短问题，或将长段落拆成几个自然段。")
            grammar = None
            if allowed:
                rule = "root ::= " + " | ".join(f'"{v}"' for v in allowed)
                grammar = LlamaGrammar.from_string(rule, verbose=False)
            # 只取本轮可展示的最终文本，不流式展示中间推理。
            response = self.llm.create_completion(
                prompt=tokens, max_tokens=limit, temperature=0.0, repeat_penalty=1.08,
                stop=["<|im_end|>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<|im_start|>"],
                grammar=grammar, stopping_criteria=StoppingCriteriaList(
                    [lambda *_: self.cancel.is_set()]))
            if self.cancel.is_set():
                raise InterruptedError
            self.generated += response["usage"]["completion_tokens"]
            self.prompt_tokens += response["usage"]["prompt_tokens"]
            answer = response["choices"][0]["text"].split("</think>")[-1].strip()
            if "<think>" in answer:
                return ""
            if response["choices"][0]["finish_reason"] == "length" and not allowed:
                return answer + "\n（达到输出长度上限）"
            return answer
