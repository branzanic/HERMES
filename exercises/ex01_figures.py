#!/usr/bin/env python3
"""Figures for Exercise 01. Writes SVG into figures/. matplotlib + numpy only."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG="#0d1117"; FG="#e6edf3"; MUT="#8b949e"; BL="#58a6ff"; GR="#3fb950"
PU="#d2a8ff"; WA="#d29922"; RD="#f85149"; BR="#30363d"
plt.rcParams.update({
    "figure.facecolor":BG,"axes.facecolor":BG,"savefig.facecolor":BG,
    "text.color":FG,"axes.labelcolor":FG,"xtick.color":MUT,"ytick.color":MUT,
    "axes.edgecolor":BR,"grid.color":"#21262d","font.size":9,
    "axes.titlecolor":FG,"axes.titlesize":10,"legend.frameon":False,
    "legend.labelcolor":FG,"svg.fonttype":"none"})
import os
FMT=os.environ.get("FIGFMT","svg"); DIR=os.environ.get("FIGDIR","figures")
def save(fig,name):
    out=f"{DIR}/{name.rsplit('.',1)[0]}.{FMT}"
    fig.savefig(out, format=FMT, bbox_inches="tight", dpi=130)
    plt.close(fig); print("  wrote "+out)

# ---- A1: sqrt(E) is multi-valued -------------------------------------
fig,ax=plt.subplots(1,2,figsize=(8.6,3.9))
th=np.linspace(0,4*np.pi,900); rho=1.0
E=rho*np.exp(1j*th); R=np.sqrt(rho)*np.exp(1j*th/2)
ax[0].plot(E.real,E.imag,color=BL,lw=2.4)
ax[0].plot([0],[0],marker='x',ms=11,mew=2.5,color=RD)
ax[0].annotate("branch point\n$E=0$",(0,0),xytext=(0.15,-0.62),color=RD,fontsize=8.5,
               arrowprops=dict(arrowstyle="->",color=RD,lw=1.2))
ax[0].plot(E[0].real,E[0].imag,'o',ms=11,color=GR,zorder=5)
ax[0].annotate(r"$\theta=0$, $2\pi$ and $4\pi$"+"\nare the SAME point $E$",
               (E[0].real,E[0].imag),xytext=(-1.12,0.74),color=GR,fontsize=8.5,
               arrowprops=dict(arrowstyle="->",color=GR,lw=1.2))
ax[0].set_title("the path in the $E$ plane\n(one circle, walked twice)")
ax[0].set_xlabel("Re $E$"); ax[0].set_ylabel("Im $E$"); ax[0].set_aspect('equal')
ax[0].axhline(0,color=BR,lw=.7); ax[0].axvline(0,color=BR,lw=.7)
seg=len(th)//2
ax[1].plot(R[:seg].real,R[:seg].imag,color=WA,lw=2.6,label=r"first lap  $0\to2\pi$")
ax[1].plot(R[seg:].real,R[seg:].imag,color=PU,lw=2.6,ls='--',label=r"second lap  $2\pi\to4\pi$")
ax[1].plot(R[0].real,R[0].imag,'o',ms=10,color=GR,zorder=5)
ax[1].plot(R[seg].real,R[seg].imag,'o',ms=10,color=WA,zorder=5)
ax[1].annotate(r"$+\sqrt{\rho}$  start",(R[0].real,R[0].imag),xytext=(0.25,0.55),
               color=GR,fontsize=8.5,arrowprops=dict(arrowstyle="->",color=GR,lw=1.2))
ax[1].annotate(r"$-\sqrt{\rho}$  after ONE lap",(R[seg].real,R[seg].imag),xytext=(-1.35,-0.68),
               color=WA,fontsize=8.5,arrowprops=dict(arrowstyle="->",color=WA,lw=1.2))
ax[1].set_title(r"the value of $\sqrt{E}$"+"\none lap does not bring it home")
ax[1].set_xlabel(r"Re $\sqrt{E}$"); ax[1].set_ylabel(r"Im $\sqrt{E}$"); ax[1].set_aspect('equal')
ax[1].axhline(0,color=BR,lw=.7); ax[1].axvline(0,color=BR,lw=.7); ax[1].legend(loc='upper left',fontsize=8)
fig.tight_layout(); save(fig,"fig01_sqrt_multivalued.svg")

# ---- A2: pole vs branch point ----------------------------------------
fig,ax=plt.subplots(1,2,figsize=(8.6,3.7))
t=np.linspace(0,2*np.pi,400)
ax[0].plot([0],[0],marker='o',ms=10,color=RD)
ax[0].plot(0.55*np.cos(t),0.55*np.sin(t),color=BL,lw=2.2)
ax[0].annotate("",xy=(0.55*np.cos(0.4),0.55*np.sin(0.4)),xytext=(0.55*np.cos(0.1),0.55*np.sin(0.1)),
               arrowprops=dict(arrowstyle="-|>",color=BL,lw=2.4))
ax[0].text(0.10,0.20,"pole",color=RD,fontsize=10)
ax[0].text(-1.25,-1.15,r"$\oint G\,dE = 2\pi i\,\times$ residue"+"\ncontour closes; value returns",
           color=GR,fontsize=8.8)
ax[0].set_title("around a POLE")
ax[1].plot([0],[0],marker='x',ms=12,mew=2.6,color=RD)
ax[1].plot([0,1.5],[0,0],color=WA,lw=6,alpha=.55,solid_capstyle='butt')
ax[1].text(0.80,0.17,"branch cut",color=WA,fontsize=9)
ax[1].plot(0.55*np.cos(t),0.55*np.sin(t),color=BL,lw=2.2,ls='--')
ax[1].plot([0.55],[0],marker='*',ms=15,color=PU,zorder=6)
ax[1].text(-1.25,-1.15,"the circuit crosses the cut and lands\non the other sheet: no residue exists",
           color=RD,fontsize=8.8)
ax[1].text(-0.72,0.30,"branch point",color=RD,fontsize=9)
ax[1].set_title("around a BRANCH POINT")
for a in ax:
    a.set_xlim(-1.3,1.6); a.set_ylim(-1.35,1.3); a.set_aspect('equal')
    a.axhline(0,color=BR,lw=.7); a.axvline(0,color=BR,lw=.7)
    a.set_xlabel("Re $E$"); a.set_ylabel("Im $E$")
fig.tight_layout(); save(fig,"fig02_pole_vs_branch.svg")

# ---- A3: many poles merge into a cut ---------------------------------
fig,ax=plt.subplots(1,3,figsize=(10.4,3.2),sharey=True)
Eax=np.linspace(-0.35,1.35,2500); eta=0.02
for k,(N,lab) in enumerate([(6,"6 states"),(24,"24 states"),(400,"400 states")]):
    ev=np.linspace(0,1,N)
    G=sum(1.0/(Eax-e+1j*eta) for e in ev)/N
    ax[k].fill_between(Eax,0,-G.imag/np.pi,color=BL,alpha=.30)
    ax[k].plot(Eax,-G.imag/np.pi,color=BL,lw=1.7)
    ax[k].plot(ev,np.full(N,-0.06),'|',color=RD,ms=9,mew=1.4)
    ax[k].set_title(lab); ax[k].set_xlabel("$E$"); ax[k].set_ylim(-0.15,2.0)
    ax[k].grid(alpha=.18)
ax[0].set_ylabel(r"$-\frac{1}{\pi}\,$Im$\,G$   (density of states)")
for a in ax: a.set_ylim(-0.15,2.0)
ax[2].text(0.5,1.80,"a CUT",color=WA,fontsize=11,ha='center',fontweight='bold')
ax[0].text(0.5,1.80,"separate poles",color=RD,fontsize=9.5,ha='center')
fig.suptitle("a branch cut is what infinitely many poles, infinitely close, look like",
             color=FG,fontsize=10.5,y=1.04)
fig.tight_layout(); save(fig,"fig03_poles_to_cut.svg")

# ---- A4: analytic structure, free particle vs hydrogen ---------------
fig,ax=plt.subplots(1,2,figsize=(9.2,3.6),sharey=True)
ax[0].plot([0,2.4],[0,0],color=WA,lw=7,alpha=.55,solid_capstyle='butt')
ax[0].plot([0],[0],marker='x',ms=13,mew=2.6,color=RD)
ax[0].text(1.0,0.16,"branch cut: the continuum $E>0$",color=WA,fontsize=8.8)
ax[0].text(-2.3,0.52,"NO poles anywhere\n(no normalisable state)",color=GR,fontsize=9)
ax[0].set_title("free particle:  $H=p^2/2m$")
ax[1].plot([0,2.4],[0,0],color=WA,lw=7,alpha=.55,solid_capstyle='butt')
ns=np.arange(1,9); Ebound=-0.5/ns**2
ax[1].plot(Ebound,np.zeros_like(Ebound),'o',ms=8,color=RD,zorder=5)
ax[1].annotate("$n=1$\n$-0.5$ Ha",(Ebound[0],0),xytext=(-1.85,0.42),color=RD,fontsize=8.5,
               ha='center',arrowprops=dict(arrowstyle="->",color=RD,lw=1.0))
ax[1].annotate("$n=2$",(Ebound[1],0),xytext=(-0.95,0.62),color=RD,fontsize=8.5,
               ha='center',arrowprops=dict(arrowstyle="->",color=RD,lw=1.0))
ax[1].annotate("$n=3,4,\\dots$ accumulate at $E=0^{-}$",(Ebound[3],0),xytext=(-0.30,-0.52),
               color=RD,fontsize=8.5,ha='center',
               arrowprops=dict(arrowstyle="->",color=RD,lw=1.0))
ax[1].text(1.0,0.16,"branch cut: ionised continuum",color=WA,fontsize=8.8)
ax[1].set_title("hydrogen:  $H=p^2/2m-e^2/r$")
for a in ax:
    a.set_xlim(-2.4,2.5); a.set_ylim(-0.75,0.85)
    a.axhline(0,color=BR,lw=.7); a.axvline(0,color=BR,lw=.7)
    a.set_xlabel("Re $E$  (Ha)"); a.grid(alpha=.15)
ax[0].set_ylabel("Im $E$")
fig.tight_layout(); save(fig,"fig04_analytic_structure.svg")

# ---- A5: oscillation above threshold, decay below --------------------
def radial_H(N=1200,R=60.0):
    h=R/(N+1); r=np.arange(1,N+1)*h
    main=np.ones(N)/h**2; off=-0.5*np.ones(N-1)/h**2
    return np.diag(main)+np.diag(off,1)+np.diag(off,-1), r
H,r=radial_H(); I=np.eye(len(H)); i0=60
fig,ax=plt.subplots(1,2,figsize=(9.4,3.5))
for E,c,lab in [(0.5,BL,"$E=+0.5$ Ha"),(2.0,PU,"$E=+2.0$ Ha")]:
    G=np.linalg.inv((E+1e-4j)*I-H)
    ax[0].plot(r,G[i0,:].real,color=c,lw=1.3,label=lab)
ax[0].set_title("above threshold: oscillation, no decay")
ax[0].set_xlim(0,40); ax[0].legend(fontsize=8); ax[0].grid(alpha=.18)
ax[0].set_xlabel("$r$  (bohr)"); ax[0].set_ylabel("Re $G(r_0,r;E)$")
for E,c in [(-0.1,GR),(-0.5,BL),(-2.0,PU)]:
    G=np.linalg.inv(E*I-H); y=np.abs(G[i0,:])
    k=np.sqrt(2*abs(E))
    ax[1].semilogy(r,y,color=c,lw=1.5,label=rf"$E={E}$,  $\kappa={k:.3f}$")
ax[1].set_xlim(0,30); ax[1].set_ylim(1e-14,None); ax[1].legend(fontsize=8); ax[1].grid(alpha=.18)
ax[1].set_title(r"below threshold: $e^{-\kappa r}$,  straight on a log axis")
ax[1].set_xlabel("$r$  (bohr)"); ax[1].set_ylabel(r"$|G(r_0,r;E)|$")
fig.tight_layout(); save(fig,"fig05_oscillate_vs_decay.svg")

# ---- A6: what a contour integral is, and Cauchy's theorem ------------
fig,ax=plt.subplots(1,3,figsize=(10.6,3.5))
t=np.linspace(0,2*np.pi,500)

# (a) analytic inside -> zero
blob=(0.85+0.17*np.cos(3*t)+0.08*np.sin(2*t))
ax[0].fill(blob*np.cos(t),blob*np.sin(t),color=GR,alpha=.10)
ax[0].plot(blob*np.cos(t),blob*np.sin(t),color=GR,lw=2.3)
i=90; ax[0].annotate("",xy=(blob[i+12]*np.cos(t[i+12]),blob[i+12]*np.sin(t[i+12])),
    xytext=(blob[i]*np.cos(t[i]),blob[i]*np.sin(t[i])),
    arrowprops=dict(arrowstyle="-|>",color=GR,lw=2.6))
ax[0].text(0,-0.1,"nothing\nsingular\nin here",color=GR,fontsize=9,ha='center')
ax[0].set_title("(a)  analytic inside")
ax[0].text(0,-1.62,r"$\oint f\,dE = 0$",color=GR,fontsize=11,ha='center')

# (b) deform freely down to a small circle
ax[1].plot(blob*np.cos(t),blob*np.sin(t),color=BL,lw=2.0,ls='--',alpha=.65)
ax[1].plot(0.33*np.cos(t),0.33*np.sin(t),color=BL,lw=2.6)
for a0 in np.linspace(0,2*np.pi,9)[:-1]:
    r0=(0.85+0.17*np.cos(3*a0)+0.08*np.sin(2*a0))
    ax[1].annotate("",xy=(0.40*np.cos(a0),0.40*np.sin(a0)),
                   xytext=(0.93*r0*np.cos(a0),0.93*r0*np.sin(a0)),
                   arrowprops=dict(arrowstyle="->",color=MUT,lw=0.9,alpha=.75))
ax[1].plot([0],[0],marker='o',ms=10,color=RD,zorder=6)
ax[1].set_title("(b)  deform without crossing")
ax[1].text(0,-1.62,"same value: shrink to a circle",color=BL,fontsize=9.5,ha='center')

# (c) several poles
pos=[(-0.45,0.18),(0.48,-0.22)]
ax[2].plot(1.08*np.cos(t),1.08*np.sin(t),color=PU,lw=2.4)
for (x,y) in pos:
    ax[2].plot(0.26*np.cos(t)+x,0.26*np.sin(t)+y,color=PU,lw=1.8,ls='--')
    ax[2].plot([x],[y],marker='o',ms=9,color=RD,zorder=6)
ax[2].set_title("(c)  more than one pole")
ax[2].text(0,-1.62,r"$\oint = 2\pi i\,\sum_n\,$residues",color=PU,fontsize=10.5,ha='center')

for a in ax:
    a.set_xlim(-1.35,1.35); a.set_ylim(-1.75,1.35); a.set_aspect('equal')
    a.axhline(0,color=BR,lw=.6); a.axvline(0,color=BR,lw=.6)
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
fig.tight_layout(); save(fig,"fig06_contour_rules.svg")
print("done")
