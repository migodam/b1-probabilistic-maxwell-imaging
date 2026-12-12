"""Hardware accounting. Explicitly separates a replay time from a charged decision."""
from plotstyle import *
def draw():
    scores=read(EV/'decisions.csv')
    q=read(U/'cavity/rounds.csv')
    events=read(EV/'host_clock.csv')
    fig=plt.figure(figsize=(10.6,6.35))
    ax=fig.add_axes([.095,.598,.407,.335])
    title(ax,'a','Measured wall time per online decision')
    axes_grid(ax)
    data=[]
    for b,c,label in [('serial_native',TEAL,'Open · native'),('serial',BLUE,'Open · NumPy')]:
        data.append(([r['wall_ms'] for r in scores if r['arm']==b],c,label))
    data.append(([1.e3*r['decision_s'] for r in q if r['arm']=='serial'],RED,'PEC · online'))
    for w,c,label in data:
        x=np.sort(w)
        ax.step(x,100*(1-np.arange(len(x))/len(x)),where='pre',lw=1.6,color=c,label=label)
        ax.plot(x[-1],100/len(x),'o',ms=3.7,color=c)
    ax.set_xscale('log');ax.set_yscale('log')
    ax.axvline(15,c=INK,ls='--',lw=.9)
    ax.text(14,112,'15 ms',ha='right',color=INK,fontsize=8.5)
    ax.set_xticks([.1,.3,1,3,10,30,60],['0.1','0.3','1','3','10','30','60'])
    ax.set_yticks([.5,1,3,10,30,100],['0.5','1','3','10','30','100'])
    ax.set_xlim(.094,63);ax.set_ylim(.3,180)
    ax.set_xlabel('Decision latency (ms)');ax.set_ylabel('Decisions at or above (%)')
    ax.legend(loc='lower left',fontsize=7.8,labelspacing=.32)
    ax=fig.add_axes([.623,.598,.35,.335])
    title(ax,'b','CPU time and scheduling delays')
    for arm,c,label in [('serial_native',TEAL,'Serial'),('pipe_native',BLUE,'Pipeline')]:
        items=[r for r in scores if r['arm']==arm]
        x=np.array([r['cpu_ms'] for r in items]);y=np.array([r['wall_ms'] for r in items])
        ax.scatter(x,y,s=11,c=c,edgecolors='none',alpha=.64,label=label,zorder=3)
    ax.set_yscale('log');ax.set_ylabel('Wall time (ms)');ax.set_xlabel('Controller CPU time (ms)')
    ax.set_yticks([.2,.5,1,2,5,10,15],['0.2','0.5','1','2','5','10','15'])
    ax.set_ylim(.13,22);ax.set_xlim(.12,1)
    ax.axhline(15,ls='--',c=INK,lw=.9);ax.plot(np.linspace(.13,1),np.linspace(.13,1),c=SLATE,lw=.8,ls=':')
    ax.legend(loc='upper right',bbox_to_anchor=(1,.91),labelspacing=.3)
    axes_grid(ax)
    ax=fig.add_axes([.095,.15,.878,.263])
    title(ax,'c','What a 48 s host replay can use at each decision')
    ax.set_xlim(0,48.25);ax.set_ylim(-.05,2.6)
    for i,(arm,c) in enumerate([('pipe',BLUE),('serial',TEAL)]):
        y=.22+1.17*i
        ax.broken_barh([(0,4.128)],(y,.65),facecolor='#dbe2e7',edgecolor='white')
        ax.text(2.064,y+.325,'Cal.',fontsize=8.5,ha='center',va='center')
        for j in range(6):
            t=4.128+j*7.312
            ax.broken_barh([(t,7.312)],(y,.65),facecolor=c,edgecolor='white',alpha=.91 if j%2==0 else .78)
            ax.text(t+3.656,y+.325,f'{4*j+1}–{4*j+4}',color='white',fontsize=8.6,ha='center',va='center',weight='bold')
        for r in [r for r in events if r['arm']==arm and r['session'].startswith('sparse_05')]:
            t=r['release_s'];q=r['completion_s']
            ax.plot(q,y+.68,marker='v',color=INK,ms=4,clip_on=False)
            start=int(r['committed']+1)
            text=f'{int(r["prefix"])} → {start}–{start+3}'
            ax.text(t+.13,y+.81,text,fontsize=7.4,ha='left',color=c)
    ax.set_yticks([.545,1.715],['Pipeline','Serial']);ax.set_xlabel('Elapsed time (s)')
    ax.set_xticks([0,4.128,11.44,18.752,26.064,33.376,40.688,48],
                  ['0','4.13','11.44','18.75','26.06','33.38','40.69','48'])
    ax.tick_params(axis='y',length=0)
    fig.text(.096,.018,'Labels above the bars show the last received code → the next command.  Markers show command completion on the host.',fontsize=8.4,color=SLATE)
    emit(fig,'timing')
if __name__=='__main__':draw()
