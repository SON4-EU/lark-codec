import subprocess,sys,os,re,json,time,hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator as P
from concurrent.futures import ThreadPoolExecutor
# usage: CLIPS=dir LARK=./lark bench.py PREFIX '-s 1' 21,26,31,36   (scores every PREFIX_*.y4m in CLIPS)
C=os.environ.get('CLIPS','clips').rstrip('/')+'/';B=os.environ.get('WORK','bench_tmp').rstrip('/')+'/';os.makedirs(B,exist_ok=True)
LARK=os.environ.get('LARK','./lark')
def sh(c):
    t=time.time();r=subprocess.run(c,shell=True,capture_output=True,text=True)
    if r.returncode: raise RuntimeError(c+r.stderr[-600:])
    return r.stderr,time.time()-t
def geom(clip):
    l=open(C+clip+'.y4m','rb').readline().decode().split();w=int([x for x in l if x[0]=='W'][0][1:]);h=int([x for x in l if x[0]=='H'][0][1:]);return w,h
def measure(f,clip):
    w,h=geom(clip);n=w*h*3//2;src=B+clip+'.src.yuv'
    if not os.path.exists(src): sh(f'ffmpeg -v error -nostdin -y -i {C}{clip}.y4m -f rawvideo -fps_mode passthrough {src}')
    raw=f+'.yuv';sh(f'ffmpeg -v error -nostdin -y -i {f} -f rawvideo -fps_mode passthrough {raw}')
    assert os.path.getsize(raw)==os.path.getsize(src),(f,os.path.getsize(raw),os.path.getsize(src))
    i=f'-f rawvideo -pix_fmt yuv420p -s {w}x{h} -r 25 -i '
    e,_=sh(f'ffmpeg -hide_banner -nostdin {i}{raw} {i}{src} -lavfi "[0:v]split[a1][a2];[1:v]split[b1][b2];[a1][b1]psnr=stats_file={f}.st;[a2][b2]ssim" -f null -')
    r=np.array([[float(x) for x in re.findall(r'psnr_[yuv]:([\d.]+|inf)',l)] for l in open(f+'.st')]);y,u,v=np.minimum(r,99).mean(0)
    s=float(re.search(r'SSIM Y:([\d.]+)',e).group(1));os.remove(raw);os.remove(f+'.st')
    return dict(y=float(y),yuv=float((6*y+u+v)/8),ssim=float(-10*np.log10(1-s)))
def ref(clip,codec='x264',preset='veryslow',crfs=(18,22,26,30,34,38),tune='psnr'):
    k=f'{B}{clip}.{codec}.{preset}.{tune}.json'
    if os.path.exists(k): return json.load(open(k))
    o=[]
    for q in crfs:
        f=f'{B}{clip}.{codec}.{q}.'+('264' if codec=='x264' else 'hevc')
        x='-x265-params log-level=error:keyint=250' if codec=='x265' else ''
        _,t=sh(f'ffmpeg -v error -nostdin -y -i {C}{clip}.y4m -c:v lib{codec} -preset {preset} -tune {tune} -crf {q} -g 250 {x} {f}')
        d=measure(f,clip);d.update(q=q,bytes=os.path.getsize(f),t=t);o.append(d)
    json.dump(o,open(k,'w'));return o
def lark(clip,args,qs):
    o=[]
    for q in qs:
        tag=f'{B}{clip}.{q}.{os.getpid()}'
        _,t=sh(f'{LARK} enc {args} -q {q} {C}{clip}.y4m {tag}.lark');_,td=sh(f'{LARK} dec {tag}.lark {tag}.y4m')
        d=measure(tag+'.y4m',clip);d.update(q=q,bytes=os.path.getsize(tag+'.lark'),t=t,td=td);o.append(d)
        os.remove(tag+'.y4m');os.remove(tag+'.lark')
    return o
def bd(a,b,k):
    def f(o):
        z=sorted((d[k],np.log(d['bytes'])) for d in o);return [x for x,_ in z],[y for _,y in z]
    xa,ya=f(a);xb,yb=f(b);lo,hi=max(xa[0],xb[0]),min(xa[-1],xb[-1])
    if hi<=lo: return float('nan')
    g=np.linspace(lo,hi,200);return (np.exp(np.mean(P(xb,yb)(g)-P(xa,ya)(g)))-1)*100
if __name__=='__main__':
    which=sys.argv[1];args=sys.argv[2] if len(sys.argv)>2 else '-s 1';qs=[int(x) for x in (sys.argv[3] if len(sys.argv)>3 else '20,26,32,38').split(',')]
    clips=sorted(f[:-4] for f in os.listdir(C) if f.startswith(which+'_'))
    if which=='all': clips=sorted(f[:-4] for f in os.listdir(C))
    r={};S=[]
    for c in clips:
        a=ref(c);b=lark(c,args,qs);r[c]=b
        row=[bd(a,b,k) for k in('y','yuv','ssim')];S.append(row+[sum(d['t'] for d in b),sum(d['t'] for d in a)/len(a)*len(b)])
        print(f"{c:12s} Y {row[0]:6.1f}%  YUV {row[1]:6.1f}%  SSIM {row[2]:6.1f}%   enc {S[-1][3]:.1f}s (x264 {S[-1][4]:.1f}s)",flush=True)
    m=np.mean(S,0);print(f"{'MEAN':12s} Y {m[0]:6.1f}%  YUV {m[1]:6.1f}%  SSIM {m[2]:6.1f}%   enc {m[3]:.1f}s (x264 {m[4]:.1f}s)")
