"""本机中文语义检索。模型与分词器均从已校验的本地文件读取。"""
import hashlib
from dataclasses import replace
from functools import lru_cache

from local_engine import ROOT  # 本地运行库路径与进程网络保护
import numpy as np

DIRECTORY = ROOT / "models" / "bge-small-zh-v1.5"
FILES = {
    "model.onnx": "69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
}
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
DIM = 512


@lru_cache(maxsize=2)
def check_file(path, modified_ns, size):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"{path.name} 未通过本地校验。请恢复权重或改用 TF-IDF。")


def chunks(text, size=448, overlap=64):
    """按字符做重叠窗口，保留原文。中文窗口给特殊符号与查询前缀留出空间。"""
    if not 0 <= overlap < size:
        raise ValueError("窗口长度必须大于重叠长度。")
    for i in range(0, len(text), size-overlap):
        part = text[i:i+size]
        if part.strip():
            yield part
        if i+size >= len(text):
            break


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError("编码器输出无效，无法计算余弦相似度。")
    return x / length


class Encoder:
    def __init__(self):
        for filename in FILES:
            path = DIRECTORY / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"缺少本地 {filename}。请恢复该文件或改用 TF-IDF。")
            stat = path.stat()
            check_file(path, stat.st_mtime_ns, stat.st_size)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(DIRECTORY / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(DIRECTORY / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def encode(self, texts, cancel=None):
        """同一批最多 8 个短文本，取最后一层的 [CLS] 向量并逐行归一化。"""
        vectors = []
        for offset in range(0, len(texts), 8):
            if cancel and cancel.is_set():
                raise InterruptedError
            tokens = self.tokenizer.encode_batch(texts[offset:offset+8])
            if len(tokens[0].ids) > 512:
                raise ValueError("分词后超过 512 个 token，请将超长段落拆短。")
            inputs = {
                field: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
                for field, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                    ("token_type_ids", "type_ids"))
            }
            hidden = self.session.run(["last_hidden_state"], inputs)[0]
            vectors.append(unit(hidden[:, 0, :]))
        return np.concatenate(vectors)

    def question(self, text, cancel=None):
        batch = [QUERY_PREFIX + s for s in chunks(text.strip())]
        if not batch:
            raise ValueError("问题不能为空。")
        return unit(self.encode(batch, cancel).mean(axis=0))


class SemanticRetriever:
    def __init__(self, passages, encoder=None, cancel=None):
        self.passages = list(passages)
        self.parts = [replace(p, text=s) for p in self.passages for s in chunks(p.text)]
        if not self.parts:
            raise ValueError("没有可检索的非空段落。")
        self.encoder = encoder if encoder is not None else Encoder()
        self.matrix = self.encoder.encode([p.text for p in self.parts], cancel)
        if self.matrix.shape != (len(self.parts), DIM):
            raise ValueError("向量维度与本地模型不匹配。")

    def search(self, query, k=2, threshold=0.0):
        """分数是归一化向量的内积。长段落只返回分数最高的一个窗口。"""
        if k < 1 or not 0 <= threshold <= 1:
            raise ValueError("k 应为正整数，阈值应在 0 和 1 之间。")
        if not query.strip():
            return []
        q = self.encoder.question(query)
        scores = np.clip(self.matrix @ q, -1, 1)
        seen = set()
        hits = []
        for i in (-scores).argsort(kind="stable"):
            if scores[i] <= 0 or float(scores[i]) < threshold:
                break
            p = self.parts[i]
            if p.ref in seen:
                continue
            seen.add(p.ref)
            hits.append((p, float(scores[i])))
            if len(hits) == k:
                break
        return hits
