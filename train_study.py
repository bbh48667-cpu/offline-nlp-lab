"""实验 04、05 的 CPU 训练流程。使用 learning_env 的 Python，先运行 prepare_study.py。"""
from pathlib import Path
import json
import math
import os
import sys

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "study_assets"
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def deny_network(event,args):
    if event in {"socket.connect","socket.bind","socket.sendto","socket.getaddrinfo",
                 "socket.sendmsg","http.client.connect","urllib.Request"}:
        raise PermissionError("离线训练禁止网络操作。")


sys.addaudithook(deny_network)
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study_data import examples, LABELS, validate_splits

SEED=42
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def gradient_lab():
    """手推、自动微分、中心差分三路验算线性回归。"""
    x=np.linspace(-1,1,20)
    y=2*x+1
    def loss(w,b):
        return np.mean((w*x+b-y)**2)
    def grad(w,b):
        return np.array([2*np.mean(x*(w*x+b-y)),2*np.mean(w*x+b-y)])
    checks=[]
    for w,b in ((0.,0.),(1.5,-.2),(-.5,1.8)):
        h=1e-5
        exact=grad(w,b)
        finite=np.array([(loss(w+h,b)-loss(w-h,b))/(2*h),(loss(w,b+h)-loss(w,b-h))/(2*h)])
        params=torch.tensor([w,b],requires_grad=True,dtype=torch.float64)
        ((params[0]*torch.tensor(x)+params[1]-torch.tensor(y))**2).mean().backward()
        error=max(np.max(np.abs(exact-finite)),np.max(np.abs(exact-params.grad.numpy())))
        if error>1e-8:raise ArithmeticError("三种梯度不一致")
        checks.append(dict(point=[w,b],manual=exact.tolist(),autograd=params.grad.tolist(),finite=finite.tolist(),error=float(error)))
    runs=[]
    for lr in (.01,.1,.8,1.1):
        w=b=0.
        log=[]
        for i in range(101):
            log.append([float(w),float(b),float(loss(w,b))])
            w,b=np.array([w,b])-lr*grad(w,b)
        runs.append(dict(lr=lr,steps=log))
    return dict(checks=checks,runs=runs)


def data(src, split, prefix=""):
    return tuple(torch.from_numpy(src[prefix+split+"_"+s]) for s in ("x","y"))


def metrics(y,p,k):
    cm=torch.bincount(k*y+p,minlength=k*k).reshape(k,k).double()
    f1=2*cm.diag()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return dict(n=len(y),correct=int(cm.diag().sum()),accuracy=float(cm.diag().sum()/len(y)),
                macro=float(f1.mean()),per_label=f1.tolist(),matrix=cm.int().tolist())


def classifier(src,prefix="",epochs=60):
    x,y=data(src,"train",prefix)
    vx,vy=data(src,"valid",prefix)
    k=int(y.max()+1)
    mean=x.mean(0)
    # 单个训练集统计量缩放，避免使用验证集与测试集信息。
    scale=(x-mean).square().mean().sqrt().clamp_min(1e-6)
    x=(x-mean)/scale
    vx=(vx-mean)/scale
    results=[]
    candidates=[]
    for kind,lr in (("linear",.03),("mlp",.003),("mlp",.03),("mlp",.3)):
        torch.manual_seed(SEED)
        n=x.shape[1]
        net=nn.Linear(n,k) if kind=="linear" else nn.Sequential(nn.Linear(n,32),nn.ReLU(),nn.Linear(32,k))
        rng=torch.Generator().manual_seed(SEED)
        history=[]
        best=None
        for epoch in range(epochs+1):
            if epoch:
                # 每轮只用训练样本；每批都清梯度，计算损失，反传，再用 SGD 更新。
                for idx in torch.randperm(len(y),generator=rng).split(32):
                    net.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(net(x[idx]),y[idx])
                    loss.backward()
                    with torch.no_grad():
                        for w in net.parameters():
                            w.add_(w.grad,alpha=-lr)
            with torch.no_grad():
                scores=net(x)
                vs=net(vx)
                tl=F.cross_entropy(scores,y).item()
                vl=F.cross_entropy(vs,vy).item()
                if not math.isfinite(tl+vl):
                    raise RuntimeError("损失发散")
                va=metrics(vy,vs.argmax(1),k)
                history.append([tl,vl,(scores.argmax(1)==y).float().mean().item(),va["accuracy"]])
                # 基于验证集损失选择权重；测试集从未参与选择。
                if epoch and (best is None or vl<best[0]):
                    best=(vl,epoch,{n:t.detach().clone() for n,t in net.state_dict().items()},va)
        vl,ep,params,val=best
        results.append(dict(kind=kind,lr=lr,history=history,best=ep,val=val,vl=vl,params=sum(p.numel() for p in net.parameters())))
        net.load_state_dict(params)
        candidates.append(net)
    pick=min(range(len(results)),key=lambda i:results[i]["vl"])
    # 附带保留最佳 MLP，作为神经网络学习实验产物，即使线性基线更好。
    mlp_pick=min(range(1,len(results)),key=lambda i:results[i]["vl"])
    tx,ty=data(src,"test",prefix)
    with torch.no_grad():
        pred=candidates[pick]((tx-mean)/scale).softmax(dim=-1)
        target=candidates[mlp_pick]((tx-mean)/scale).argmax(dim=-1)
    weights={"mean":mean.numpy(),"scale":scale.numpy()}
    for tag,i in (("best",pick),("mlp",mlp_pick)):
        for key,p in candidates[i].state_dict().items():
            weights[tag+"_"+key]=p.numpy()
    result=dict(runs=results,chosen=pick,mlp=mlp_pick,labels=[str(i) for i in range(k)] if prefix else list(LABELS),
                counts=[len(x),len(vx),len(tx)],test=metrics(ty,pred.argmax(1),k),mlp_test=metrics(ty,target,k),
                test_probs=pred.tolist(),truth=ty.tolist())
    if not prefix:
        result["text"]=[r[0] for r in examples("test")]
    return result,weights

def contrastive(src):
    """同意图不同主题为正例，同主题其他意图为难负例。对照未训练 BGE 表征。"""
    def triples(split):
        x,y=data(src,split)
        z=torch.from_numpy(src[split+"_groups"])
        ids=[]
        for i,label in enumerate(y):
            # 其他主题的同类跨模板正例。每个负例沿用提问主题。
            pos=torch.where((y==label)&(z!=z[i]))[0]
            positive=pos[(i*7+1)%len(pos)]
            neg=[]
            for other in range(4):
                if other!=label:
                    options=torch.where((z==z[i])&(y==other))[0]
                    neg.append(options[(i+other)%len(options)])
            ids.append([int(positive),*(int(v) for v in neg)])
        return x,y,torch.tensor(ids)
    def scores(rep,pairs):
        return (rep[:,None,:]*rep[pairs]).sum(-1)
    def summary(s):
        rank=1+(s[:,1:]>=s[:,:1]).long().sum(1)
        return dict(n=len(s),top1=int((rank==1).sum()),mrr=float((1./rank).mean()),
                    pos=float(s[:,0].mean()),neg=float(s[:,1:].mean()),
                    gap=float((s[:,0]-s[:,1:].max(1).values).mean()))
    x,y,pairs=triples("train")
    val,vy,vpairs=triples("valid")
    mu=x.mean(0)
    # 与分类实验一样仅利用训练集拟合中心。
    torch.manual_seed(SEED)
    head=nn.Linear(512,32,bias=False)
    rep=lambda batch:F.normalize(head(batch-mu), dim=1)
    labels=torch.zeros(len(x),dtype=torch.long)
    history=[]
    best=None
    tau=0.10
    for epoch in range(61):
        sims=scores(rep(x),pairs)
        loss=F.cross_entropy(sims/tau,labels)
        with torch.no_grad():
            vs=scores(rep(val),vpairs)
            validation=F.cross_entropy(vs/tau,torch.zeros(len(val),dtype=torch.long)).item()
            history.append([loss.item(),validation,summary(sims)["top1"]/len(x),summary(vs)["top1"]/len(val)])
            if epoch and (best is None or validation<best[0]):
                best=(validation,epoch,head.weight.detach().clone())
        if epoch<60:
            head.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                head.weight.add_(head.weight.grad,alpha=-.08)
    with torch.no_grad():
        head.weight.copy_(best[2])
        test,ty,tpairs=triples("test")
        raw=scores(test,tpairs)
        trained=scores(rep(test),tpairs)
        centered=scores(F.normalize(test-mu, dim=1),tpairs)
        nearest=rep(test)@rep(x).T
        closest=nearest.argmax(1)
        original=(test@x.T).argmax(1)
        return (dict(temperature=tau,epoch=best[1],history=history,raw=summary(raw),centered=summary(centered),
                     trained=summary(trained),neighborsBefore=metrics(ty,y[original],4),neighborsAfter=metrics(ty,y[closest],4),
                     candidates=tpairs.tolist(),base_scores=raw.tolist(),new_scores=trained.tolist(),
                     train_texts=[r[0] for r in examples("train")],neighbor_ids=closest.tolist()),
                dict(center=mu.numpy(),projection=head.weight.numpy(),reference=rep(x).numpy(),reference_label=y.numpy()))


def main():
    validate_splits()
    with np.load(LAB/"data.npz",allow_pickle=False) as src:
        intent,weights=classifier(src)
        digits,dw=classifier(src,"digit_")
        pairs,projection=contrastive(src)
    report=dict(seed=SEED,torch=str(torch.__version__),regression=gradient_lab(),
                intent=intent,digits=digits,contrast=pairs)
    for name,result in (("intent",intent),("digits",digits)):
        pick=result["chosen"]
        r=result["runs"][pick]
        print(name, result["counts"],r["kind"],r["lr"],r["best"],result["test"]["correct"],result["test"]["macro"])
    print("contrast",pairs["raw"],pairs["trained"])
    print("gradient error", max(c["error"] for c in report["regression"]["checks"]))
    for name,values in (("intent",weights),("digits",dw),("projection",projection)):
        np.savez_compressed(LAB/(name+".npz"),**values)
    (LAB/"training.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")


if __name__=="__main__":
    main()
