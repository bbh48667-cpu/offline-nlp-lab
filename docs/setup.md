# 复现指南

基于 Windows 11 x64、Python 3.13、Tk 和 CPU 验证。桌面程序与生成模型锁使用 Windows 接口。下列 PowerShell 命令从仓库根目录运行。

## 1　无需模型的字面检索

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe retrieval.py "第二次实验的学习率是多少？" --method tfidf --explain
.\.venv\Scripts\python.exe experiment.py
```

默认读取 samples/ 的三篇教学笔记。若存在 notes/，命令行与助手会优先读取此目录。复现实验请使用原始样例。私人笔记和学习记录已配置为忽略。

## 2　语义检索与问答

首次准备依赖和模型需要联网。完成之后可断网。按下表下载对应文件，保留文件名。程序会校验指定版本，其他同名量化文件可能无法通过校验。

| 下载来源 | 本地路径 |
|---|---|
| [Xenova BGE-small-zh-v1.5](https://modelscope.cn/models/Xenova/bge-small-zh-v1.5/files) 的 onnx/model.onnx | models/bge-small-zh-v1.5/model.onnx |
| 同仓库 tokenizer.json | models/bge-small-zh-v1.5/tokenizer.json |
| [Unsloth Qwen3](https://modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF/files) | models/Qwen3-1.7B-Q4_K_M.gguf |
| [Unsloth DeepSeek](https://modelscope.cn/models/unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/files) | models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf |

BGE 单独即可运行检索对比。模型许可与使用条件请查看各来源。手写数字对照实验使用 scikit-learn 的 [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)，来源为 E. Alpaydin 等的 UCI 手写数字数据集。教学手册展示其中的误判样例。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py semantic_experiment.py
& $py prepare_study.py
& $py -m unittest -v test_semantic test_study
& $py -m pip install --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.19
& $py verify_local.py
& $py desktop.py --study
```

关闭桌面程序后可执行 `& $py semantic_experiment.py --refresh --with-answers` 重跑 124 轮。这会刷新语义检索页面。运行 `& $py desktop.py` 可直接进入笔记问答。

## 3　可选的独立 CPU 训练

```powershell
python -m venv learning_env
.\learning_env\Scripts\python.exe -m pip install -r requirements-training.txt
.\learning_env\Scripts\python.exe -B train_study.py
& $py build_study.py
```

先完成上一节的特征生成。训练输入使用项目内置文本和本地手写数字样本，不使用私人笔记。不同环境下浮点结果可能略有变化。训练包与桌面运行库分离，避免多个 OpenMP 运行时冲突。

## 4　验证范围

发布前在 Windows 本机的临时目录中，用本机已安装依赖、已校验权重运行过特征生成、15 项单元测试以及两种生成模型的双向切换。没有从全新 Windows 系统完整安装所有依赖。若只看项目效果，可直接离线打开根目录的 HTML，无需安装。
