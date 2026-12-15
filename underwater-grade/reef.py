"""Self-calibrating underwater grade with a selective 'reef pop' stage.

Pipeline (per image / frame):
  1. chroma denoise (R,B guided by G)
  2. veil removal in raw linear light: I = J*t + A*(1-t), A = open-water colour, t from a dark channel over G,B
  3. red / blue rebuild from green (Ancuti et al. 2018, range-aware)
  4. white balance + exposure anchored on bright seafloor (sand, rubble)
  5. soft black point, then OKLab: open water -> clean ocean blue, selective chroma boost for coral/fish hues,
     clipped-highlight repair, local contrast, tone curve, vignette
analyze(img) -> calibration dict (on a 640px proxy).  grade(img, cal) -> float sRGB in [0,1].
For video, analyze every frame, smooth the calibration over time, then grade.
"""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
def s2l(x): x=np.asarray(x,np.float32); return np.where(x <= 0.04045, x/12.92, ((np.maximum(x,0)+0.055)/1.055)**2.4).astype(np.float32)
def l2s(x): x=np.maximum(x,0); return np.where(x <= 0.0031308, x*12.92, 1.055*np.power(x,1/2.4)-0.055).astype(np.float32)
def smoothstep(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
M1=np.array([[0.4122214708,0.5363325363,0.0514459929],[0.2119034982,0.6806995451,0.1073969566],[0.0883024619,0.2817188376,0.6299787005]],np.float32)
M2=np.array([[0.2104542553,0.7936177850,-0.0040720468],[1.9779984951,-2.4285922050,0.4505937099],[0.0259040371,0.7827717662,-0.8086757660]],np.float32)
M1i=np.linalg.inv(M1).astype(np.float32); M2i=np.linalg.inv(M2).astype(np.float32)
def lin2ok(c): return np.cbrt(np.maximum(c @ M1.T, 0)) @ M2.T
def ok2lin(o): return ((o @ M2i.T)**3) @ M1i.T
def box(img,r): return cv2.blur(img,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT)
def guided(I,p,r,eps):
    mI,mp=box(I,r),box(p,r); a=(box(I*p,r)-mI*mp)/(box(I*I,r)-mI*mI+eps); b=mp-a*mI
    return box(a,r)*I+box(b,r)
def huedist(h,c): return (h-c+180)%360-180

P0 = dict(
    dn_r=0.004, dn_eps=0.0004, dn_amt=1.0,
    wm_lo=0.84, wm_hi=0.97,              # soft open-water mask from raw B/G (water ~0.9-1.1, sand ~0.7-0.85)
    water_min_frac=0.03, ref_p=5.0, ref_mode='bright', ref_q=60,                 # need this much open water to estimate the veil colour
    up_h=0.12, up_floor=0.3, wm_eps=4e-4, wm_r0=0.18, wm_r1=0.30, isl_top=0.03, isl_area=0.02, wm_t0=0.015, wm_t1=0.03,
    water_dn=0.0035,
    dehaze=0.85, t_min=0.55, dh_red_t=0.92, dh_red0=0.06, dh_red1=0.16, dh_bright0=0.80, dh_bright1=0.88, dh_r=0.012, dh_water_keep=1.0,
    aR=0.75, aB=0.25, rg0=0.30, rg_k=2.5, rg_min=0.35, water_red=0.6,
    warm=(1.0, 0.965, 0.90), ref_Y=0.55,
    black_pct=0.4, black_amt=0.9, black_cap=0.30,
    curve_in =(0.0, 0.20, 0.40, 0.60, 0.75, 0.85, 0.93, 1.06),
    curve_out=(0.0, 0.06, 0.24, 0.50, 0.69, 0.81, 0.89, 0.975),
    water_target=238.0, water_ct=0.085, water_mix=0.75, water_L=0.93,
    pop_warm=0.9, pop_purple=0.3, pop_cmin=0.012, pop_cmax=0.20,
    vib=0.20, sat=1.0, haze_guard=0.85, far_r0=0.02, far_r1=0.08, ab_dn=0.7, ab_dn_r=0.0025, ab_dn_eps=1e-3,
    exposure=1.0, veil_tint=0.0, veil_pow=2.0, veil_L=0.70, split_c=0.0, split_sh_hue=225.0, split_hi_hue=75.0, split_hi_k=0.6, clarity=0.45, clarity_r=0.018, detail=0.15,
    clipG=0.97, hl_rec=0.0, hl_max=1.8, hl_pop_cut=0.0, hl_fill=0.0, wg_dL=0.0, wg_span=0.45, wg_dh=0.0, wg_dc=0.0, prop_k=0.8, clip_hue=305.0, clip_sig=55.0, clip_kill=1.0, video_wb_band=0.35,
    vignette=0.10,
)

def denoise(x,P):
    if P['dn_amt']<=0: return x
    W=x.shape[1]; r=max(1,int(round(P['dn_r']*W))); e=P['dn_eps']; k=P['dn_amt']
    R,G,B=x[...,0],x[...,1],x[...,2]
    return np.stack([R+k*(guided(G,R,r,e)-R),G,B+k*(guided(G,B,r,e)-B)],-1)

def water_bg(x):
    """B/G of the bluest bright pixels: the open-water colour if there is any"""
    G=x[...,1]; bg=x[...,2]/np.maximum(G,1e-3); m=G>0.4
    return float(np.percentile(bg[m],92)) if m.sum()>100 else 1.0

def water_mask(x,P,bgw=None,m_in=None):
    """soft open-water mask. Colour alone confuses far sand with water, so require open water *above* as well:
    sand patches inside the reef have reef directly above them, real open water has more water above."""
    H,W=x.shape[:2]
    if m_in is not None:   # video: the mask was decided over neighbouring frames; only snap it to this frame's edges
        g=(0.5*x[...,1]+0.5*x[...,2]).astype(np.float32)
        return np.clip(guided(g,m_in.astype(np.float32),max(3,W//160),P['wm_eps']),0,1)
    s=min(1.0,480/W); xs=cv2.resize(x,(int(W*s),int(H*s)),interpolation=cv2.INTER_AREA) if s<1 else x
    h,w=xs.shape[:2]; sg=max(1.0,w/120)
    Gb=cv2.GaussianBlur(xs[...,1],(0,0),sg); Bb=cv2.GaussianBlur(xs[...,2],(0,0),sg)
    if bgw is None: bgw=water_bg(xs)
    lo=max(P['wm_lo'],0.86*bgw); hi=max(P['wm_hi'],0.98*bgw)   # adapt to this frame's water colour
    bg=Bb/np.maximum(Gb,1e-3)
    c=(smoothstep(lo,hi,bg)*smoothstep(0.3,0.5,Gb)).astype(np.float32)
    # bright sand with green blown out also reads blue-ish (B/G high), but open water has lost its red and is
    # featureless; sand that still has red AND texture is not water
    Rb=cv2.GaussianBlur(xs[...,0],(0,0),sg)
    texB=np.sqrt(np.maximum(cv2.GaussianBlur(Bb*Bb,(0,0),2*sg)-cv2.GaussianBlur(Bb,(0,0),2*sg)**2,0))
    notw=(smoothstep(P['wm_r0'],P['wm_r1'],Rb)*smoothstep(P['wm_t0'],P['wm_t1'],texB)).astype(np.float32)
    c=c*(1-notw)
    # where green is blown out B/G reads too low; featureless blown-out haze is still water
    tex=np.sqrt(np.maximum(cv2.GaussianBlur(Gb*Gb,(0,0),2*sg)-cv2.GaussianBlur(Gb,(0,0),2*sg)**2,0))
    # (only right next to clearly identified open water, so blown-out sand elsewhere stays sand)
    r=max(1,int(0.04*w)); near=cv2.dilate((c>0.5).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))).astype(np.float32)
    near=cv2.GaussianBlur(near,(0,0),r/2)
    clip=smoothstep(0.95,0.985,Gb)*(1-smoothstep(0.006,0.014,tex))*near*(1-notw)
    c=np.maximum(c,(clip*smoothstep(lo-0.06,hi-0.06,bg)).astype(np.float32))
    # open water is big or reaches the top of the frame; a small island inside the reef is blown-out sand
    n,lab,st,_=cv2.connectedComponentsWithStats((c>0.5).astype(np.uint8),connectivity=8)
    isl=[j for j in range(1,n) if st[j,1]>P['isl_top']*h and st[j,4]<P['isl_area']*h*w]
    if isl:
        rr=max(2,int(0.01*w)); drop=cv2.dilate(np.isin(lab,isl).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(4*rr+1,4*rr+1)))
        c=c*(1-np.clip(2*cv2.GaussianBlur(drop.astype(np.float32),(0,0),rr),0,1))
    k=max(2,int(P['up_h']*h)); cs=np.vstack([np.zeros((1,w),np.float32),np.cumsum(c,0)])
    y=np.arange(h); y0=np.maximum(y-k,0); n=np.maximum(y-y0,1)
    up=(cs[y]-cs[y0])/n[:,None]; up[0]=c[0]
    up=cv2.GaussianBlur(up,(0,0),w/40)
    m=c*(P['up_floor']+(1-P['up_floor'])*smoothstep(0.35,0.75,up))
    m=cv2.GaussianBlur(m,(0,0),w/100)
    if s<1: m=cv2.resize(m,(W,H),interpolation=cv2.INTER_LINEAR)
    # snap the soft mask to real edges (reef top vs water) so the water treatment doesn't glow onto the reef
    g=(0.5*x[...,1]+0.5*x[...,2]).astype(np.float32)
    return np.clip(guided(g,m.astype(np.float32),max(3,W//160),P['wm_eps']),0,1)

def dehaze(lin,A,wm,P):
    """lin: raw linear RGB; A: veil colour (raw linear). Dark channel over G,B only (red is gone)."""
    H,W=lin.shape[:2]; s=min(1.0,640/W)
    small=cv2.resize(lin,(int(W*s),int(H*s)),interpolation=cv2.INTER_AREA) if s<1 else lin
    n=np.minimum(small[...,1]/A[1], small[...,2]/A[2])
    r=max(1,int(P['dh_r']*small.shape[1])); dc=cv2.erode(n,np.ones((2*r+1,2*r+1),np.uint8))
    t=1-P['dehaze']*dc
    lum=(small@LUMA).astype(np.float32)
    t=guided(lum,t.astype(np.float32),4*r,1e-3)
    if P['dh_red_t']>0:
        # dark-channel dehaze mistakes bright, close sand for haze and strips its blue (orange blotches).
        # Red dies within a few metres of water, so surviving red (above the veil's own) means close -> little veil.
        ex=guided(lum,(l2s(small[...,0])-float(l2s(np.array(A[0])))).astype(np.float32),2*r,1e-3)
        # only on bright surfaces (sunlit sand: the bright-object failure case); mid-tone reef in murky water still
        # has real backscatter in front of it and keeps its veil removal
        bright=smoothstep(P['dh_bright0'],P['dh_bright1'],guided(lum,l2s(lum).astype(np.float32),2*r,1e-3))
        t=np.maximum(t,P['dh_red_t']*smoothstep(P['dh_red0'],P['dh_red1'],ex)*bright)
    if s<1: t=cv2.resize(t,(W,H),interpolation=cv2.INTER_LINEAR)
    t=np.clip(t,P['t_min'],1); t_veil=t   # veil estimate before open water is spared (used to re-tint far haze)
    if P['dh_water_keep']>0:   # spare open water (veil + noise only), with an edge-aware mask so reef edges keep their veil removal
        g=(lin@LUMA).astype(np.float32); we=np.clip(guided(g,wm.astype(np.float32),max(2,W//200),1e-4),0,1)
        t=np.maximum(t,P['dh_water_keep']*smoothstep(0.5,0.9,we))
    t=t[...,None]
    J=np.maximum((lin-A*(1-t))/t,0)
    return (J,t_veil) if P.get('_want_t') else J

def rebuild(x,cal,P,wm):
    R,G,B=x[...,0],x[...,1],x[...,2]
    # range-aware: rebuild less where real red survives (close subjects, R/G above rg0)
    w=np.clip(1-(R/np.maximum(G,1e-3)-P['rg0'])*P['rg_k'],P['rg_min'],1)*(1-P['water_red']*wm)
    Rc=R+P['aR']*max(cal['mG']-cal['mR'],0)*(1-R)*G*w
    Bc=B+P['aB']*max(cal['mG']-cal['mB'],0)*(1-B)*G
    return np.stack([Rc,G,Bc],-1)

def to_scene(x,cal,P,wm):
    """denoised sRGB float -> white-balanced linear scene (before black point)"""
    lin=s2l(x); t=None
    if cal.get('A') is not None and P['dehaze']>0:
        r=dehaze(lin,np.array(cal['A'],np.float32),wm,dict(P,_want_t=True)); lin,t=r; x=l2s(np.minimum(lin,P['hl_max'] if P['hl_rec']>0 else 1))
    out=s2l(rebuild(x,cal,P,wm))
    return (out,t) if P.get('_want_t') else out

def analyze(img_u8,P=P0,valid=None):
    """img_u8: RGB uint8. valid: optional bool mask of usable pixels (excludes corrupt bars)."""
    h,w=img_u8.shape[:2]; s=640/w
    x=cv2.resize(img_u8,(640,int(round(h*s))),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    v=np.ones(x.shape[:2],bool) if valid is None else cv2.resize(valid.astype(np.uint8),(x.shape[1],x.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    cal={'bgw':water_bg(x)}; wm=water_mask(x,P,cal['bgw'])
    wsel=v&(wm>0.5); cal['water_frac']=float(wsel.mean())
    lin=s2l(x); cal['A']=None
    if wsel.mean()>P['water_min_frac']:
        cal['A']=np.median(lin[wsel],axis=0).astype(np.float32).tolist()
        lin=dehaze(lin,np.array(cal['A'],np.float32),wm,P)
    xd=l2s(np.minimum(lin,1))
    cal.update(mR=float(xd[...,0][v].mean()),mG=float(xd[...,1][v].mean()),mB=float(xd[...,2][v].mean()))
    lin=s2l(rebuild(xd,cal,P,wm)); Y=lin@LUMA
    unclip=v&(x[...,1]<P['clipG'])&(x[...,2]<0.985); floor=unclip&(wm<0.5)
    sel=floor if floor.sum()>200 else (unclip if unclip.sum()>50 else v)
    if P['ref_mode']=='pnorm':
        p=P['ref_p']; ref=np.power(np.mean(np.power(np.maximum(lin[sel],0),p),0),1/p)   # shades-of-grey (Minkowski)
    else:   # bright seafloor (sand, rubble, bleached rock): brightest 40%, then its least water-tinted half
        sel=sel&(Y>=np.percentile(Y[sel],P['ref_q']))
        keep=100-50*float(smoothstep(0.0,0.08,cal['water_frac']))   # wide shots: drop the pixels most tinted by the veil
        bg=x[...,2]/np.maximum(x[...,1],1e-3); sel=sel&(bg<=np.percentile(bg[sel],keep))
        ref=lin[sel].mean(0)
    cal['ref']=ref.astype(np.float32).tolist(); cal['ref_frac']=float(sel.mean())
    g=np.array(P['warm'],np.float32)/np.maximum(ref,1e-4); g=g/((ref*g)@LUMA)*P['ref_Y']; cal['gain']=g.tolist()
    blk=np.percentile((lin*g)[v].reshape(-1,3),P['black_pct'],axis=0)
    cal['black']=np.minimum(blk,P['black_cap']*P['ref_Y']).astype(np.float32).tolist()
    return cal

def confidence(cal):
    """how much to trust a frame's own white balance: lots of visible seafloor -> 1, mostly hazy water -> ~0"""
    return float(1-smoothstep(0.05,0.45,cal['water_frac']))

def prior_gain(cals):
    w=np.array([0.05+confidence(c) for c in cals]); g=np.log(np.array([c['gain'] for c in cals]))
    return np.exp((w[:,None]*g).sum(0)/w.sum()).tolist()

def constrain(cal,prior_gain,lo=None,hi=None):
    """keep a frame's white balance within a band around a shared (dive / clip) prior, colour only.
    The band is wide when the frame has plenty of seafloor to judge from, narrow when it is mostly hazy water."""
    if lo is None:
        band=0.06+0.24*confidence(cal); lo,hi=1-band,1+band
    g=np.array(cal['gain'],np.float32); p=np.array(prior_gain,np.float32)
    rg=lambda v: np.array([v[0]/v[1],1,v[2]/v[1]],np.float32)
    c=rg(p)*np.clip(rg(g)/rg(p),lo,hi)
    ref=np.array(cal['ref'],np.float32); g2=c/((ref*c)@LUMA)*((ref*g)@LUMA)
    out=dict(cal); out['gain']=g2.tolist(); out['black']=(np.array(cal['black'],np.float32)*g2/np.maximum(g,1e-6)).tolist()
    return out

_LUTS={}
def tone(y,P):
    key=(P['curve_in'],P['curve_out'])
    if key not in _LUTS:
        xs=np.linspace(-0.1,1.3,4097,dtype=np.float32)
        f=PchipInterpolator(np.array(key[0]),np.array(key[1]))
        ys=f(np.clip(xs,key[0][0],key[0][-1])).astype(np.float32)
        ys=np.where(xs>key[0][-1],key[1][-1]+(1-key[1][-1])*(1-np.exp(-(xs-key[0][-1])*3)),ys)
        _LUTS[key]=(xs,np.maximum.accumulate(ys))
    xs,ys=_LUTS[key]; return np.interp(y,xs,ys).astype(np.float32)

_VIG={}
def recover_green(x,P,wm=None):
    """Rebuild green where the sensor clipped it, from the blue that survived there and the green/blue ratio of
    the same surface just outside the clipped area (nearest first, coarser only where nothing is near).
    Clipped green otherwise leaves flat, colourless plateaus: grey blotches in yellow coral, textureless sand."""
    H,W=x.shape[:2]; l=np.maximum(s2l(x),0); G,B=l[...,1],l[...,2]+l[...,0]
    cw=smoothstep(P['clipG']-0.05,P['clipG'],x[...,1])
    cw=cw*(1-smoothstep(0.92,0.98,x[...,2]))               # blue clipped too: nothing left to rebuild from
    if wm is not None: cw=cw*(1-wm)                         # open water is a flat colour, not a surface
    don=(x[...,1]<P['clipG']-0.06)&(B>0.02)
    wd=don*smoothstep(0.45,0.85,x[...,1])                   # bright unclipped pixels: the same surface, just short of clipping
    lq=np.log((G+1e-3)/(B+1e-3))
    sm=(W//4,H//4); ws=cv2.resize(wd.astype(np.float32),sm,interpolation=cv2.INTER_AREA)
    qs=cv2.resize((lq*wd).astype(np.float32),sm,interpolation=cv2.INTER_AREA)
    est=None
    for sg in (W/30,W/90,W/270):                           # coarse to fine: the nearest surface wins where it has support
        bw=cv2.GaussianBlur(ws,(0,0),sg/4); q=cv2.GaussianBlur(qs,(0,0),sg/4)/(bw+1e-6)
        est=q if est is None else est+smoothstep(0.02,0.15,bw)*(q-est)
    est=cv2.resize(est,(W,H),interpolation=cv2.INTER_LINEAR)
    Gr=np.minimum(B*np.exp(est),P['hl_max'])
    Gn=np.maximum(G,G+P['hl_rec']*cw*(Gr-G))
    y=x.copy(); y[...,1]=l2s(Gn); return y

def grade(img_u8,cal,P=P0):
    H,W=img_u8.shape[:2]
    x=denoise(img_u8.astype(np.float32)/255,P)
    wm=water_mask(x,P,cal.get('bgw'),cal.get('_wm_t'))
    clipm=smoothstep(P['clipG']-0.04,P['clipG']+0.02,x[...,1])
    clipm=cv2.GaussianBlur(cv2.dilate(clipm,np.ones((5,5),np.uint8)),(0,0),max(1.0,W/800))
    xs=recover_green(x,P,wm) if P['hl_rec']>0 else x
    lin,tmap=to_scene(xs,cal,dict(P,_want_t=True),wm)
    lin=lin*np.array(cal['gain'],np.float32)*P['exposure']
    blk=np.array(cal['black'],np.float32)*P['black_amt']
    lin=np.maximum(lin,0); lin=lin*lin/(lin+blk+1e-6)*(1+blk/P['ref_Y'])
    ok=lin2ok(lin); L,a,b=ok[...,0],ok[...,1],ok[...,2]
    C=np.hypot(a,b); h=np.degrees(np.arctan2(b,a))%360
    # open water -> clean ocean blue; chroma eases off toward the bright surface haze
    wv=wm*smoothstep(0.25,0.45,L); wx=wv
    if P['veil_tint']>0 and tmap is not None:
        # the veil in front of distant reef IS water: give it the graded water's colour and brightness, by how much
        # veil there was (one combined weight with the open water, so nothing overlaps halfway at the edge)
        v=np.clip((1-tmap)/max(1-P['t_min'],1e-3),0,1); wx=1-(1-wv)*(1-P['veil_tint']*v**P['veil_pow'])
        sw=wv>0.5; wfr=cal.get('water_frac_s',sw.mean())      # video: water share smoothed over time
        fw=float(smoothstep(0.005,0.04,wfr))                    # blend, so it never jumps as water enters the frame
        Lw=fw*(float(np.median(L[sw]))*P['water_L'] if sw.any() else P['veil_L'])+(1-fw)*P['veil_L']
        L=L+(wx-wv)*(Lw-L)
    # blend toward the target in a,b (not by hue rotation, which swings warm tones through purple)
    Ct=P['water_ct']*(1-0.7*smoothstep(0.80,1.0,L)); ht=np.radians(P['water_target']); k=P['water_mix']*wx
    if P['wg_dL']>0:
        # open water is not one flat colour: it gets lighter and a little more cyan toward the surface. Measure how far
        # above the reef line each pixel is (water below it in its column) and grade along that, so the gradient
        # follows the reef line as the camera tilts. (A clipped source has no water detail to keep, so this matters.)
        sq=(max(8,W//8),max(8,H//8)); wq=cv2.resize(wv.astype(np.float32),sq,interpolation=cv2.INTER_AREA)
        dq=np.flipud(np.cumsum(np.flipud(wq),0))/sq[1]
        dq=cv2.GaussianBlur(dq,(0,0),sq[0]/12)
        gw=cv2.resize(smoothstep(0,P['wg_span'],dq),(W,H)).astype(np.float32)
        ht=np.radians(P['water_target']-P['wg_dh']*gw); Ct=Ct+P['wg_dc']*gw
    a=a+k*(Ct*np.cos(ht)-a); b=b+k*(Ct*np.sin(ht)-b)
    L=L*(1-(1-P['water_L'])*wv)
    if P['wg_dL']>0: L=L+wx*P['wg_dL']*gw
    C=np.hypot(a,b); h=np.degrees(np.arctan2(b,a))%360
    # chroma noise: smooth a,b along the luminance edges (JPEG 4:2:2 blocks get amplified by the rebuild)
    if P['ab_dn']>0:
        r=max(2,int(W*P['ab_dn_r'])); Lg=L.astype(np.float32)
        a=a+P['ab_dn']*(guided(Lg,a.astype(np.float32),r,P['ab_dn_eps'])-a); b=b+P['ab_dn']*(guided(Lg,b.astype(np.float32),r,P['ab_dn_eps'])-b)
        C=np.hypot(a,b); h=np.degrees(np.arctan2(b,a))%360
    # clipped green: the sensor lost green, so these pixels can only err toward magenta/pink (green deficit).
    # Remove that error (hue-selective, so a blown-out yellow coral stays yellow) and fill with the colour of
    # bright, near-neutral, unclipped neighbours (sand stays sand; nothing bleeds in from colourful objects).
    # (the error lands anywhere from blue-violet to pink, ~270-345 deg, depending on how much blue survived)
    ck=clipm*(1-wv)*np.exp(-0.5*(huedist(h,P['clip_hue'])/P['clip_sig'])**2)
    if P['prop_k']>0:
        sm=(W//4,H//4); vw=(1-clipm)*smoothstep(0.45,0.62,L)*(1-smoothstep(0.03,0.07,C))
        valid=cv2.resize(vw,sm,interpolation=cv2.INTER_AREA)
        sa=cv2.resize(a*vw,sm,interpolation=cv2.INTER_AREA); sb=cv2.resize(b*vw,sm,interpolation=cv2.INTER_AREA)
        sg=W/120; bv=cv2.GaussianBlur(valid,(0,0),sg)
        fa=cv2.GaussianBlur(sa,(0,0),sg)/(bv+1e-4); fb=cv2.GaussianBlur(sb,(0,0),sg)/(bv+1e-4); conf=smoothstep(0.03,0.25,bv)
        # donors just below the clip point carry the same (smaller) error: drop any fill tint in that direction
        fw=1-np.exp(-0.5*(huedist(np.degrees(np.arctan2(fb,fa))%360,P['clip_hue'])/P['clip_sig'])**2)
        fa=cv2.resize(fa*conf*fw,(W,H)); fb=cv2.resize(fb*conf*fw,(W,H))
    else: fa=fb=0
    kk=P['clip_kill']*ck; a=a*(1-kk)+kk*P['prop_k']*fa; b=b*(1-kk)+kk*P['prop_k']*fb
    C=np.hypot(a,b); h=np.degrees(np.arctan2(b,a))%360
    if P['hl_fill']>0:
        # green AND blue blown: no colour left to rebuild. Such spots are the brightest thing there, so they must not
        # come out darker or greyer than the rebuilt sand around them: lift to the nearby bright level, take its colour
        dc=smoothstep(P['clipG']-0.04,P['clipG'],x[...,1])*smoothstep(0.92,0.98,x[...,2])
        dc=cv2.GaussianBlur(cv2.dilate(dc,np.ones((5,5),np.uint8)),(0,0),max(1.0,W/800))*(1-wv)
        sm=(W//4,H//4)
        vd=(1-dc)*smoothstep(0.80,0.92,L)*(1-smoothstep(0.03,0.07,C))     # bright, near-neutral, not blown: lit sand
        vs=cv2.resize(vd,sm,interpolation=cv2.INTER_AREA)
        qs=[cv2.resize(ch*vd,sm,interpolation=cv2.INTER_AREA) for ch in (L,a,b)]
        est=None
        for sg in (W/30,W/90,W/270):                       # coarse to fine, so a blown patch of any size is filled
            bw=cv2.GaussianBlur(vs,(0,0),sg/4); e=np.stack([cv2.GaussianBlur(q,(0,0),sg/4) for q in qs],-1)/(bw[...,None]+1e-6)
            est=e if est is None else est+smoothstep(0.02,0.15,bw)[...,None]*(e-est)
        est=cv2.resize(est,(W,H)); kf=P['hl_fill']*dc
        L=L+kf*np.maximum(est[...,0]-L,0); a=a+kf*(est[...,1]-a); b=b+kf*(est[...,2]-b)
        C=np.hypot(a,b); h=np.degrees(np.arctan2(b,a))%360
    # haze guard: pale violet can only come from rebuilt red on top of blue veil (distant sand / water edge);
    # turn it toward the water blue. Real purple sponges and fans are darker and more saturated, so they are spared.
    near=smoothstep(0.02,0.15,cv2.GaussianBlur(wm,(0,0),W/25))          # close to open water / far haze
    # far haze with no open water in frame (camera tilted down): no red left at all = long water path
    AR=float(l2s(np.array(cal['A'][0]))) if cal.get('A') is not None else 0.0
    far=1-smoothstep(P['far_r0'],P['far_r1'],cv2.GaussianBlur(x[...,0],(0,0),max(1.0,W/240))-AR)
    pg=np.exp(-0.5*(huedist(h,315.0)/38.0)**2)*P['haze_guard']*(1-clipm)*np.maximum(
        smoothstep(0.55,0.72,L)*(1-smoothstep(0.05,0.09,C))*np.maximum(near,far),  # pale violet: water edge / far haze
        near*smoothstep(0.40,0.55,L)*(1-smoothstep(0.12,0.18,C)))           # violet blotches in the haze band
    h=h-pg*huedist(h,P['water_target']+5)
    # reef pop: warm hues (sponges, coral, fish) and purples (sponges, sea fans); spare neutrals and already-vivid colour
    warm=np.exp(-0.5*(huedist(h,60.0)/50.0)**2); purp=np.exp(-0.5*(huedist(h,340.0)/30.0)**2)
    gate=smoothstep(P['pop_cmin'],3*P['pop_cmin'],C)*(1-smoothstep(0.5*P['pop_cmax'],P['pop_cmax'],C))*(1-ck)*(1-wv)
    if P['hl_rec']>0: gate=gate*(1-P['hl_pop_cut']*clipm)        # recovered colour is an estimate: don't boost it further
    C=C*(1+gate*(P['pop_warm']*warm+P['pop_purple']*purp))
    C=C*(1+P['vib']*(1-smoothstep(0,0.12,C)))*P['sat']
    hr=np.radians(h); a=C*np.cos(hr); b=C*np.sin(hr)
    nw=1-wx
    if P['water_dn']>0:                # open water is flat: smooth sensor/JPEG noise there, keep diver edges
        r=max(2,int(P['water_dn']*W))
        L=L+wv*(guided(L,L,r,2e-4)-L); a=a+wv*(guided(L,a.astype(np.float32),r,2e-4)-a); b=b+wv*(guided(L,b.astype(np.float32),r,2e-4)-b)
    if P['clarity']>0:
        r=max(2,int(P['clarity_r']*W)); L=L+P['clarity']*nw*(L-guided(L,L,r,0.01))
    if P['detail']>0:
        L=L+P['detail']*nw*(L-cv2.GaussianBlur(L,(0,0),max(1.0,W/1300)))
    L=tone(L,P)
    if P['split_c']>0:   # keep some underwater feel: cool water tint in shadows and haze, warm sunlight on bright surfaces
        wsh=(1-smoothstep(0.25,0.75,L))*(1-wv); whi=smoothstep(0.55,0.95,L)*(1-wv)
        for hue,cc,wt in ((P['split_sh_hue'],P['split_c'],wsh),(P['split_hi_hue'],P['split_c']*P['split_hi_k'],whi)):
            hr=np.radians(hue); a=a+wt*cc*np.cos(hr); b=b+wt*cc*np.sin(hr)
    out=ok2lin(np.stack([L,a,b],-1))
    if P['vignette']>0:
        key=(H,W,P['vignette'])
        if key not in _VIG:
            yy,xx=np.mgrid[0:H,0:W].astype(np.float32); r2=((xx-(W-1)/2)/(W/2))**2+((yy-(H-1)/2)/(H/2))**2
            _VIG[key]=(1-P['vignette']*smoothstep(0.35,2.0,r2))[...,None].astype(np.float32)
        out=out*_VIG[key]
    return np.clip(l2s(out),0,1)

_RNG=np.random.default_rng(7)
def to_u8(x):
    x=x*255+(_RNG.random(x.shape,np.float32)-_RNG.random(x.shape,np.float32))
    return np.clip(x+0.5,0,255).astype(np.uint8)
