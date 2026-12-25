"""All plots for the manuscript. Run after compare.py, harmonic_sectors.py, polarization.py and revision_checks.py."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, LogLocator, FixedLocator, NullFormatter
from matplotlib.text import Text
from matplotlib.colors import to_rgba

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'figures'
DATA=HERE.parent/'data'
OUT.mkdir(exist_ok=True)
EXPORT=None
def data(f):
    return json.loads((HERE/f).read_text())
H,strict,N48,N60=data('comparison.json')['records']
boson=data('harmonic_sectors.json')['records']
spin=data('sector_weights.json')
history=np.genfromtxt(DATA/'enlargements.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
audit=np.genfromtxt(DATA/'external_blocks.csv',delimiter=',',names=True,dtype=None,encoding='utf8')

# Sizes at the final one- and two-column widths. Bars in Fig. 4 use
# identical outlines and distinct lightness levels for monochrome printing.
BLACK='black'
BLUE='#1758A1'
RED='#CB421B'
GREEN='#007461'
DASH=(0,(4.4,2.35))
FILLS=['#77A6D2','#F7C592','#FFFFFF','#555555']
grams=data('sector_gram.json')
polar=data('polarization.json')['clusters']
mpl.rcParams.update({
    'font.family':'STIXGeneral','mathtext.fontset':'stix',
    'font.size':9.5,'axes.labelsize':10.5,'axes.linewidth':.75,
    'axes.edgecolor':BLACK,'axes.labelcolor':BLACK,'text.color':BLACK,
    'xtick.color':BLACK,'ytick.color':BLACK,'legend.labelcolor':BLACK,
    'legend.frameon':False,'legend.fontsize':9.5,
    'xtick.labelsize':9.1,'ytick.labelsize':9.1,
    'xtick.major.pad':3,'ytick.major.pad':3,
    'xtick.direction':'in','ytick.direction':'in',
    'xtick.top':True,'ytick.right':True,
    'xtick.major.size':3.3,'ytick.major.size':3.3,
    'xtick.minor.size':1.9,'ytick.minor.size':1.9,
    'xtick.major.width':.7,'ytick.major.width':.7,
    'xtick.minor.width':.55,'ytick.minor.width':.55,
    'axes.labelpad':3.0,'axes.grid':False,'axes.axisbelow':True,
    'axes.unicode_minus':True,'pdf.fonttype':42,'ps.fonttype':42,
    'figure.facecolor':'white','axes.facecolor':'white',
    'savefig.facecolor':'white','lines.solid_capstyle':'butt'})

def panel(fig,x,y,k):
    fig.text(x,y,'('+k+')',ha='left',va='center',fontsize=11)

def finish(fig,name):
    # Check the full artist tree, including legends and axis ticks.
    fig.canvas.draw()
    assert all(not ax.get_title() for ax in fig.axes)
    labels=[obj for obj in fig.findobj(Text) if obj.get_visible() and obj.get_text()]
    assert all(to_rgba(obj.get_color())==to_rgba(BLACK) for obj in labels)
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None,'Title':name})
    if name=='orthogonality':
        fig.savefig(OUT/(name+'.png'),dpi=265)
    if EXPORT is not None:
        fig.savefig(EXPORT/(name+'.eps'),format='eps')
        fig.savefig(EXPORT/(name+'.png'),dpi=600)
    print(name,len(labels),'black labels')
    plt.close(fig)

def amplitudes(t):
    return np.array(t['amplitude_real'])+1j*np.array(t['amplitude_imag'])

def main_figure():
    fig=plt.figure(figsize=(7.03,2.66))
    panel(fig,.005,.946,'a')
    panel(fig,.448,.946,'b')
    panel(fig,.729,.946,'c')
    handles=[Line2D([],[],color=BLACK,lw=1.3,label='L'),
             Line2D([],[],color=GREEN,lw=1.35,ls=DASH,label='H')]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.255,.948),ncol=2,
               handlelength=2.6,columnspacing=1.7,handletextpad=.5,borderpad=0)
    xs=[.135,.25,.365]
    for x,letter,sign in zip(xs,'ABC',['+','-','+']):
        fig.text(x,.825,f'{letter}  $({sign})$',ha='center',va='center',size=10)
    for r,(n,rec,check) in enumerate(zip([48,60],[N48,N60],polar)):
        yc=.658-.398*r
        fig.text(.042,yc,f'$N={n}$',ha='center',va='center',size=9.65)
        for k,x in enumerate(xs):
            w=.111
            h=w*fig.get_figwidth()/fig.get_figheight()
            ax=fig.add_axes((x-.5*w,yc-.5*h,w,h))
            ax.axis('off')
            ax.set(xlim=(-1.13,1.13),ylim=(-1.13,1.13),aspect='equal')
            t=np.linspace(0,2*np.pi,501)
            for j in [0,1]:
                tr=rec['transitions'][j+1]
                p,m=amplitudes(tr)[k]
                z=(p*np.exp(1j*t)+np.conj(m)*np.exp(-1j*t))/(abs(p)+abs(m))
                sign=np.sign(tr['eta'][k])
                assert sign == -np.sign(np.angle(np.vdot(z[:-1],z[1:])))
                zz=np.roll(z[:-1],-z.imag[:-1].argmax())
                zz=np.r_[zz,zz[0]]
                if j==0:
                    ax.plot(zz.real,zz.imag,c=BLACK,lw=1.2)
                else:
                    ax.plot(zz.real,zz.imag,c=GREEN,lw=1.55,ls=(0,(3.25,2.15)))
            phi=-sign*np.linspace(-.15*np.pi,1.27*np.pi,100)
            u=.438*np.exp(1j*phi)
            ax.plot(u.real[:-5],u.imag[:-5],lw=.92,c=BLACK)
            ax.annotate('',xy=(u[-1].real,u[-1].imag),xytext=(u[-11].real,u[-11].imag),
                        arrowprops=dict(arrowstyle='-|>',mutation_scale=9.4,lw=.95,
                                        color=BLACK,shrinkB=0,shrinkA=0))
            val=check['pair']['F_site'][k]
            fig.text(x,yc-.189,'$>0.99999$' if val>.99999 else f'{val:.5f}',
                     size=9.1,ha='center',va='center')
        fig.text(.042,yc-.189,r'$F_s$',ha='center',va='center',size=10.2)
    fig.legend(handles=size_key(False),loc='center',bbox_to_anchor=(.593,.948),
               ncol=2,columnspacing=1.1,handlelength=1.2,handletextpad=.38,borderpad=0)
    # Separate the weak-site comparison from the constraint on a two-mode fit.
    b=fig.add_axes([.508,.166,.201,.661])
    c=fig.add_axes([.783,.166,.201,.661])
    for j,(rec,check) in enumerate(zip([N48,N60],polar)):
        colour,shape,face = (BLUE,'o',BLUE) if not j else (RED,'s','white')
        xx=np.arange(3)+(-.105 if not j else .105)
        opts=dict(color=colour,marker=shape,ms=5,mec=colour,mew=1.0,mfc=face,ls='none')
        B=[check['pair']['F_site'][1]]+[p['F_site'][1] for p in check['vs_upper_neighbor']]
        C=[t['polarization_cosine_sq'] for t in rec['transitions'][1:3]]
        limit=check['pair']['max_smaller_fit']
        b.plot(xx,B,**opts)
        c.plot(xx[:2],C,**opts)
        c.plot(xx[2],limit,**opts)
        c.annotate('',xy=(xx[2],limit-.16),xytext=(xx[2],limit-.032),
                   arrowprops=dict(arrowstyle='-|>',color=colour,lw=1.,mutation_scale=8.5))
    for ax,lab,tt in [(b,r'$F_B$', ['L,H','L,U','H,U']),
                      (c,'Squared overlap',[r'$\mathcal{C}_{\rm L}$',r'$\mathcal{C}_{\rm H}$',r'$s_{*}$'])]:
        ax.set(xlim=(-.48,2.48),ylim=(-.025,1.065),xticks=[0,1,2],xticklabels=tt,
               yticks=np.linspace(0,1,6),ylabel=lab)
        ax.tick_params(axis='x',length=0,pad=4)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel(lab,labelpad=1.5)
    finish(fig,'orthogonality')


def geometry():
    fig=plt.figure(figsize=(3.39,1.79))
    panel(fig,.003,.916,'a')
    panel(fig,.48,.916,'b')
    ax=fig.add_axes([.002,.058,.465,.786])
    e=np.array([[1.,0.],[.5,np.sqrt(3)/2]])
    r=np.array([[0.,0.],e[0],e[1]])
    a=2*e
    pts={}
    for origin,sgn in [(a[0],1),(a[1],1),(a[0],-1),(a[0]+a[1],1),
                       (a[0]+a[1],-1), (np.zeros(2),1)]:
        tri=origin+sgn*r
        ax.plot(*np.vstack([tri,tri[0]]).T,c='#414141',lw=.75)
        for k,p in enumerate(tri):
            pts[tuple(p.round(5))]=k
    # Close the hexagon between C and A in the cell translated by a2.
    ax.plot(*np.array([e[1],a[1]]).T,c='#414141',lw=.75)
    sites=np.asarray(list(pts))
    nn=sum(abs(np.linalg.norm(u-v)-1)<2.e-5 for i,u in enumerate(sites) for v in sites[i+1:])
    bonds=set()
    for ln in ax.lines:
        p=ln.get_xydata().round(5)
        for u,v in zip(p[:-1],p[1:]):
            assert abs(np.linalg.norm(u-v)-1)<2.e-5
            bonds.add(tuple(sorted((tuple(u),tuple(v)))))
    assert len(pts)==13 and len(bonds)==nn==19
    ax.fill(*r.T,fc='#c2d9ee',ec=BLACK,lw=.82,zorder=3)
    for p in pts:
        ax.plot(*p,'o',ms=3.25,mec=BLACK,mew=.5,mfc=BLACK)
    for k,p in enumerate(r):
        ax.scatter(*p,s=160,fc='white',ec=BLACK,lw=.7,zorder=5)
        ax.text(p[0],p[1]-.012,'ABC'[k],ha='center',va='center',size=9.,zorder=6)
    for i,(offset,shift) in enumerate([([0,-1.12],[0,-.31]),([-.475,-.077],[-.337,.095])]):
        p=np.array(offset)
        ax.annotate('',xy=p+a[i],xytext=p,
            arrowprops=dict(arrowstyle='-|>',color=BLACK,lw=.9,shrinkA=0,shrinkB=0))
        ax.text(*(p+e[i]+shift),r'$\mathbf{a}_%d$'%(i+1),ha='center',va='center',size=9.55)
    ax.set(xlim=(-.635,4.135),ylim=(-1.78,2.78),aspect='equal')
    ax.axis('off')
    b=fig.add_axes([.573,.297,.407,.507])
    vals=abs(amplitudes(H['transitions'][1]))**2
    y=np.arange(3)[::-1]
    for i,yy in enumerate(y):
        b.plot(vals[i],[yy,yy],lw=.7,color='#383838')
    for j,(mark,c,label) in enumerate([('^',BLACK,r'$w_s^+$'),('v',BLACK,r'$w_s^-$')]):
        b.plot(vals[:,j],y,marker=mark,ls='',ms=5.65,mew=1.1,mfc='white' if j else c,
               mec=c,label=label)
    b.set(xscale='log',xlim=(1.65e-5,4.25),ylim=(-.53,2.53),yticks=y,yticklabels=list('ABC'))
    b.set_xticks([1e-4,1e-2,1.])
    b.xaxis.set_minor_locator(FixedLocator([1.e-3,1.e-1]))
    b.xaxis.set_minor_formatter(NullFormatter())
    b.tick_params(axis='y',length=0,pad=3)
    b.tick_params(axis='x',pad=2)
    b.set_xlabel('Circular weight',labelpad=1.7,fontsize=10.)
    b.legend(ncol=2,loc='center',bbox_to_anchor=(.52,1.2),handlelength=1.,
             borderaxespad=0,columnspacing=.9,handletextpad=.4,fontsize=9.3)
    finish(fig,'geometry')

def size_key(lines=True):
    return [Line2D([],[],c=BLUE,lw=1.1 if lines else 0,marker='o',ms=4.6,label=r'$N=48$'),
            Line2D([],[],c=RED,lw=1.1 if lines else 0,ls=(0,(3.25,1.75)),marker='s',ms=4.7,mew=1.05,
                   mfc='white',label=r'$N=60$')]

def spectrum():
    fig=plt.figure(figsize=(7.03,2.62))
    panel(fig,.006,.946,'a')
    panel(fig,.514,.946,'b')
    a=fig.add_axes([.579,.202,.405,.667])
    pre=fig.add_axes([.075,.202,.409,.667])
    records=np.genfromtxt(DATA/'initial_N60.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    assert len(records)==3 and tuple(records['stage'])==('preliminary','step 0','step 61')
    xx=np.arange(3)
    curves=[('L','fraction_L',BLACK,'o','-'),('H','fraction_H',GREEN,'^',DASH),
            ('L + H','fraction_sum','#565656','s',(0,(1.2,1.7)))]
    for j,(label,key,col,marker,ls) in enumerate(curves):
        y=100*records[key]
        pre.plot(xx,y,color=col,marker=marker,mfc=col if j!=1 else 'white',ms=5.2,
                 mew=1.05,ls=ls,lw=1.25,label=label)
        for p,v in enumerate(y):
            up=((p==0) if not j else (p!=0) if j==1 else True)
            pre.annotate(f'{v:.2f}',(p,v),xytext=(0,4.6 if up else -4.6),
                textcoords='offset points',ha='center',va='bottom' if up else 'top',size=9.1)
    pre.set(xlim=(-.36,2.36),xticks=xx,xticklabels=['Preliminary','Step 0','Step 61'],
            ylabel=r'Fraction of $B^+$ weight (%)',xlabel=r'Basis for $N=60$',
            ylim=(0,80),yticks=[0,20,40,60,80])
    pre.tick_params(axis='x',length=0)
    pre.yaxis.set_minor_locator(AutoMinorLocator(4))
    pre.legend(loc='center',bbox_to_anchor=(.51,1.115),ncol=3,handlelength=1.75,
               columnspacing=1.3,handletextpad=.51,borderpad=0)
    for i,(rec,mark,c,ls) in enumerate([(H,'D',BLACK,'-'),(N48,'o',BLUE,'-'),(N60,'s',RED,DASH)]):
        for j,t in enumerate(t for t in rec['transitions'] if t['in_window']):
            x,y=t['energy'],t['Bplus_fraction']*100
            a.plot([x,x],[0,y],lw=1.25,ls=ls,color=c)
            a.plot(x,y,marker=mark,ms=5.4,mew=.96,mec=c,mfc='white' if i==2 else c)
            right=i==2
            a.annotate(f'{y:.2f}',(x,y),xytext=(4.75 if right else (-5.9 if not i else -5),0),
                       textcoords='offset points',ha='left' if right else 'right',
                       va='center',fontsize=9.0)
    a.text(9.884,30,'L',ha='center',size=10.5)
    a.text(10.0275,60,'H',ha='center',size=10.5)
    a.set(xlim=(9.8375,10.0715),ylim=(0,80),xticks=[9.85,9.9,9.95,10,10.05],
          yticks=[0,20,40,60,80],xlabel=r'$E/J$',ylabel=r'Fraction of $B^+$ weight (%)')
    a.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    a.xaxis.set_minor_locator(AutoMinorLocator(5))
    a.yaxis.set_minor_locator(AutoMinorLocator(4))
    handles=[Line2D([],[],marker='D',lw=1.0,color=BLACK,ms=4.5,label='SW')]+size_key()
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.779,.944),ncol=3,handlelength=1.7,
               columnspacing=1.2,handletextpad=.48,borderpad=0)
    finish(fig,'spectra')


def sectors():
    fig=plt.figure(figsize=(7.03,2.72))
    panel(fig,.005,.945,'a')
    panel(fig,.495,.945,'b')
    b=fig.add_axes([.093,.217,.250,.628])
    for x,h in [(1.106,r'$p_1$'),(1.306,r'$p_{(2,1)}$')]:
        b.text(x,1.004,h,ha='center',va='bottom',size=9.2,transform=b.transAxes)
    labels=[r'$m=1$','(2,1)',r'Other $m=3$',r'$m\geq 5$']
    fig.legend(handles=[Patch(fc=c,ec=BLACK,lw=.65,label=l) for c,l in zip(FILLS,labels)],ncol=4,
               loc='center',bbox_to_anchor=(.257,.944),borderpad=0,handlelength=1.2,
               handleheight=.88,handletextpad=.38,columnspacing=.8,fontsize=9.15)
    ticks,names=[],[]
    for i,(n,s,h) in enumerate(zip([48,60],spin,boson)):
        for j in [0,1,2]:
            if j==0:
                p1,p3,d=h['P1'],h['P3'],h['P3_two_sites']
            else:
                v=s['response'][j]
                p1,p3=[v['normalized_by_m'][str(k)] for k in [1,3]]
                d=next(k['probability'] for k in v['by_m_and_double_sites'] if k['m']==3 and k['sites_Sz_minus_one']==1)
            y=5.51-i*3.51-j
            ticks.append(y)
            names.append(['SW','L','H'][j])
            left=0
            for u,(w,col) in enumerate(zip([p1,d,p3-d,1-p1-p3],FILLS)):
                b.barh(y,w*100,height=.735,left=left,fc=col,ec=BLACK,lw=.56)
                if u<2:
                    b.text(1.106+u*.200,y,f'{100*w:.1f}',ha='center',va='center',size=9.1,transform=b.get_yaxis_transform())
                left+=100*w
        b.text(-.289,4.51-i*3.51,f'$N={n}$',rotation=90,ha='center',va='center',
               transform=b.get_yaxis_transform(),fontsize=9.55)
    b.set(xlim=(0,100),ylim=(-.73,6.24),yticks=ticks,yticklabels=names,
          xticks=np.arange(0,101,20),xlabel='Probability (%)')
    b.tick_params(axis='y',length=0)
    b.xaxis.set_minor_locator(AutoMinorLocator(2))
    for r,(n,g) in enumerate(zip([48,60],grams)):
        ax=fig.add_axes((.548+.231*r,.217,.208,.628))
        one,three,more,total=g['sectors']
        double,single=g['m3_patterns']
        z=np.array([u['overlap_real'] for u in [one,double,single,more]])
        assert np.isclose(sum(z),total['overlap_real'],atol=1.e-12)
        cs=np.r_[0,np.cumsum(z)]
        ax.set(ylim=(-.018,.564),xlim=(-.56,3.77),yticks=[0,.1,.2,.3,.4,.5],
               xticks=[0,1,2,3],xticklabels=['1','(2,1)','(1,1,1)',r'$\geq 5$'])
        ax.tick_params(axis='x',length=0,pad=4.0,labelsize=9.1)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis='y',pad=2.6,labelleft=not r)
        if not r:
            ax.set_ylabel(r'Cumulative Re $\langle\mathrm{L}|\mathrm{H}\rangle$',labelpad=4)
        ax.axhline(0,lw=.68,color=BLACK)
        ax.text(.94,.966,f'$N={n}$',transform=ax.transAxes,ha='right',va='top',fontsize=10.)
        for j,(delta,color) in enumerate(zip(z,FILLS)):
            ax.bar(j,delta,bottom=cs[j],width=.72,color=color,ec=BLACK,lw=.65,zorder=3)
            if j<3:
                ax.plot([j+.36,j+.64],[cs[j+1]]*2,color=BLACK,lw=.74,zorder=4)
            else:
                ax.plot([j+.36,3.54],[cs[-1]]*2,c=BLACK,lw=.8)
                ax.plot(3.54,cs[-1],'o',color=BLACK,ms=3.8,clip_on=False)
            y=max(cs[j],cs[j+1])+.014
            ax.text(j,y,f'{delta:+.3f}'.replace('-','−'),ha='center',va='bottom',
                    rotation=90,fontsize=9.1)
        ax.plot([.58,.58,2.46,2.46],[-.146,-.179,-.179,-.146],color=BLACK,lw=.64,
                transform=ax.get_xaxis_transform(),clip_on=False)
        ax.text(1.52,-.253,r'$m=3$',transform=ax.get_xaxis_transform(),
                ha='center',va='center',size=9.6)
    finish(fig,'sectors')

def certification():
    fig=plt.figure(figsize=(7.03,2.34))
    axs=[fig.add_axes([x,.222,.241,.628]) for x in [.083,.414,.745]]
    for k,x in zip('abc',[.006,.342,.678]):
        panel(fig,x,.938,k)
    fig.legend(handles=size_key(),loc='center',bbox_to_anchor=(.517,.938),
               ncol=2,handlelength=2.25,columnspacing=1.6,handletextpad=.65,borderpad=0)
    zoom=axs[2].inset_axes([.618,.101,.331,.40])
    zoom.set_xlim(-.55,1.55)
    zoom.set_ylim(.959,1.084)
    zoom.set_yticks([.97,1,1.06])
    zoom.set_xticks([])
    zoom.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    zoom.axhline(1,color=BLACK,lw=.78,ls=(0,(1.45,2.15)))
    zoom.tick_params(axis='y',length=2.1,pad=1.8,labelsize=9.15)
    for j,(n,c,mark) in enumerate([(48,BLUE,'o'),(60,RED,'s')]):
        rows=history[history['N']==n]
        r=rows['round']
        gap=rows['gap']
        dgap=abs(gap[:-1]-gap[-1])
        df=100*np.maximum(*[abs(rows[k][:-1]-rows[k][-1]) for k in ['fraction_L','fraction_H']])
        style=dict(color=c,ls=DASH if j else '-',marker=mark,mfc='white' if j else c,mec=c,mew=.9)
        for ax,d in zip(axs[:2],[dgap,df]):
            ax.plot(r[:-1],d,markevery=3 if not j else 6,ms=3.6,lw=1.05,**style)
            ax.set(xlim=(-3,64),xticks=[0,20,40,60],yscale='log',xlabel=r'Enlargement step $r$')
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(2,5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        v=audit[audit['N']==n]
        parts=[np.sqrt(np.cumsum(v['norm'][v['vector']=='response_'+k]**2)) for k in ['1','2']]
        y=(parts[0]+parts[1])/gap[-1]
        x=np.arange(1,len(y)+1)
        zoom.plot(j,y[-1],ms=4.7,**style)
        axs[2].plot(x,y,lw=1.25,ms=4.95,markevery=[len(y)-1],**style)
        axs[2].annotate(f'{len(x)}/64',(x[-1],y[-1]),xytext=((-2,-17) if not j else (6,2.9)),
                        textcoords='offset points',ha='right' if not j else 'left',
                        va='center',fontsize=9.05)
    axs[0].set(ylabel=r'$|\Delta_r-\Delta_{\rm end}|/J$',ylim=(1.e-6,5.e-3))
    axs[1].set(ylabel=r'$\delta f_{\rm max}$ (pp)',ylim=(1.e-4,3.))
    axs[2].set(xlim=(0,68),ylim=(0,1.26),xlabel=r'Audited blocks $s$',
               ylabel=r'$(b_{\rm L}+b_{\rm H})/\Delta_{\rm end}$',
               xticks=[0,16,32,48,64],yticks=[0,.5,1.])
    axs[2].xaxis.set_minor_locator(AutoMinorLocator(2))
    axs[2].yaxis.set_minor_locator(AutoMinorLocator(5))
    axs[2].axhline(1,color=BLACK,lw=.86,ls=(0,(1.45,2.15)),zorder=1)
    finish(fig,'convergence')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-dir',type=Path,help='Optional directory for EPS and 600 dpi PNG copies')
    EXPORT=parser.parse_args().export_dir
    if EXPORT is not None:
        EXPORT.mkdir(parents=True,exist_ok=True)
    main_figure()
    geometry()
    spectrum()
    sectors()
    certification()
