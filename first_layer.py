"""仅对本项目已校验的两份 GGUF 进行第 1 层教学重算。只读权重，采用 NumPy 浮点计算。"""
import ctypes as C
from pathlib import Path

import numpy as np
from local_engine import ROOT, model_path

def tensors(path):
    # GGUF v3，维度存放顺序为最内维在前。
    with path.open("rb") as f:
        def integer(n=4):
            return int.from_bytes(f.read(n), "little")

        def key():
            return f.read(integer(8)).decode("utf-8")

        def skip(kind, count=1):
            if kind == 9:
                skip(integer(), integer(8))
            elif kind == 8:
                for _ in range(count):
                    f.seek(integer(8), 1)
            else:
                size = [1,1,2,2,4,4,4,1,0,0,8,8,8][kind]
                f.seek(size*count,1)

        if f.read(4)!=b"GGUF" or integer()!=3:
            raise ValueError("只读取本项目校验过的 GGUF v3 权重。")
        n, meta = integer(8), integer(8)
        alignment = 32
        for _ in range(meta):
            k, kind = key(), integer()
            if k=="general.alignment":
                alignment = integer()
            else:
                skip(kind)
        index = {}
        for _ in range(n):
            k = key()
            dims = tuple(integer(8) for _ in range(integer()))
            kind, offset = integer(), integer(8)
            index[k] = (dims[::-1], kind, offset)
        start = ((f.tell()+alignment-1)//alignment)*alignment
        return {k:(shape, kind, start+pos) for k,(shape,kind,pos) in index.items()}


def weights(name, ids):
    """读首层矩阵。大词表只取本轮 token 对应的行，不将整份模型展开成 FP32。"""
    path = model_path(name)
    directory = tensors(path)
    import llama_cpp
    lib = C.CDLL(str(Path(llama_cpp.__file__).parent / "lib" / "ggml-base.dll"))
    wanted = {"token_embd.weight", "blk.0.attn_norm.weight",
              "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"}
    for p in "qkv":
        wanted.update((f"blk.0.attn_{p}.weight", f"blk.0.attn_{p}.bias"))
    result = {}
    with path.open("rb") as f:
        for key in sorted(wanted.intersection(directory)):
            shape, kind, offset = directory[key]
            if kind == 0:  # F32
                f.seek(offset)
                result[key] = np.fromfile(f, dtype="<f4", count=int(np.prod(shape))).reshape(shape)
                continue
            symbol, size = {12: ("q4_K", 144), 14: ("q6_K", 210)}[kind]
            dequant = getattr(lib, "dequantize_row_" + symbol)
            dequant.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
            dequant.restype = None
            n, d = shape
            if d % 256:
                raise ValueError("权重的分块宽度不符合预期。")
            stride = d // 256 * size

            def read(row, count):
                if not 0 <= row < row+count <= n:
                    raise IndexError("无效的词表行号。")
                f.seek(offset + row * stride)
                buf = np.fromfile(f, dtype=np.uint8, count=stride * count)
                if buf.size != stride * count:
                    raise ValueError("模型权重不完整。")
                out = np.empty((count, d), dtype=np.float32)
                dequant(buf.ctypes.data, out.ctypes.data, out.size)
                return out

            if key == "token_embd.weight":
                result[key] = np.vstack([read(i, 1) for i in ids])
            else:
                result[key] = read(0, n)
    return result


def first_layer(name, metadata, sequences):
    """按模型的分组查询注意力、旋转位置编码和因果掩码，重算各查询位置的权重。"""
    prefix = metadata["general.architecture"] + "."
    heads = int(metadata[prefix + "attention.head_count"])
    kv_heads = int(metadata[prefix + "attention.head_count_kv"])
    eps = float(metadata[prefix + "attention.layer_norm_rms_epsilon"])
    theta = float(metadata[prefix + "rope.freq_base"])
    unique = sorted({i for seq in sequences for i in seq})
    state = weights(name, unique)
    embedding = dict(zip(unique, state["token_embd.weight"]))

    def norm(x, w):
        return x * w / np.sqrt((x*x).mean(axis=-1, keepdims=True) + eps)

    def project(x, key, nh):
        base = "blk.0.attn_" + key
        a = x @ state[base+".weight"].T
        if base+".bias" in state:
            a += state[base+".bias"]
        a = a.reshape(len(x), nh, -1)
        if base+"_norm.weight" in state:
            a = norm(a, state[base+"_norm.weight"])
        return np.repeat(a, heads//nh, axis=1).transpose(1, 0, 2)

    def rotate(a):
        # Qwen 使用半维配对的 RoPE。
        d = a.shape[-1]
        angles = np.arange(a.shape[1])[:, None] / theta**(np.arange(0,d,2)/d)
        first, second = np.split(a, 2, axis=-1)
        c,s = np.cos(angles), np.sin(angles)
        return np.concatenate((first*c-second*s, first*s+second*c), axis=-1)

    results = []
    for ids in sequences:
        e = np.stack([embedding[tok] for tok in ids])
        x = norm(e, state["blk.0.attn_norm.weight"])
        q = rotate(project(x, "q", heads))
        k = rotate(project(x, "k", kv_heads))
        v = project(x, "v", kv_heads)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(q.shape[-1])
        future = np.triu_indices(len(ids), 1)
        scores[:, future[0], future[1]] = -np.inf
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        assert np.allclose(prob.sum(axis=-1), 1)
        assert not np.triu(prob, 1).any()
        mixed = (prob @ v).transpose(1,0,2).reshape(len(ids), -1)
        assert np.isfinite(e).all() and np.isfinite(mixed).all()
        assert q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
        results.append((e,prob,mixed))
    return results
