import torch, time, torch.nn.functional as F
torch.set_num_threads(2); torch.manual_seed(0)
E,H,I,K=128,2048,768,8
gu=(torch.randn(E,2*I,H)*0.02).bfloat16(); dn=(torch.randn(E,H,I)*0.02).bfloat16()
def q8(w):  # per-row int8
    s=(w.float().abs().amax(-1)/127).clamp(min=1e-10); return torch.round(w.float()/s[...,None]).clamp(-127,127).to(torch.int8), s
gq,gs=q8(gu); dq,ds=q8(dn)
gu32,dn32=gu.float(),dn.float()
x=torch.randn(1,H).bfloat16()
def pick(): return sorted(torch.randperm(E)[:K].tolist())
def bf16_loop(ex):
    out=torch.zeros_like(x)
    for e in ex:
        g,u=F.linear(x,gu[e]).chunk(2,-1); out+=F.linear(F.silu(g)*u,dn[e])
    return out
def bf16_3calls(ex):
    out=torch.zeros_like(x)
    for e in ex:
        g=F.linear(x,gu[e,:I]); u=F.linear(x,gu[e,I:]); out+=F.linear(F.silu(g)*u,dn[e])
    return out
def int8_loop(ex):
    out=torch.zeros_like(x)
    for e in ex:
        g,u=torch._weight_int8pack_mm(x,gq[e],gs[e].bfloat16()).chunk(2,-1)
        out+=torch._weight_int8pack_mm(F.silu(g)*u,dq[e],ds[e].bfloat16())
    return out
def f32_loop(ex):
    xf=x.float(); out=torch.zeros_like(xf)
    for e in ex:
        g,u=F.linear(xf,gu32[e]).chunk(2,-1); out+=F.linear(F.silu(g)*u,dn32[e])
    return out
def gather_bmm(ex):
    idx=torch.tensor(ex); g,u=torch.bmm(gu[idx],x.T.expand(K,H,1)).squeeze(-1).chunk(2,-1)
    return torch.bmm(dn[idx],(F.silu(g)*u).unsqueeze(-1)).sum(0).T
def t(f,n=60):
    ts=[]
    for _ in range(n):
        ex=pick(); a=time.perf_counter(); f(ex); ts.append(time.perf_counter()-a)
    ts.sort(); return ts[n//2]*1e3
active_bytes={"bf16":K*3*I*H*2,"int8":K*3*I*H,"f32":K*3*I*H*4}
with torch.inference_mode():
    for name,f,b in (("bf16 fused gate_up",bf16_loop,"bf16"),("bf16 3 calls",bf16_3calls,"bf16"),("int8 fused",int8_loop,"int8"),("fp32 fused",f32_loop,"f32"),("bf16 gather+bmm",gather_bmm,"bf16")):
        ms=t(f); print(f"{name:20s} {ms:6.2f} ms  {active_bytes[b]/ms/1e6:5.1f} GB/s of expert weights")
