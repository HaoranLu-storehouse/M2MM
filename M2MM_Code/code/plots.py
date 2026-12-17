"""Data-driven figures. Reference image supplies style, never numerical values."""
from common import *
from geometry import grid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator

COLORS={'AA':'#ef4141','AB':'#2929eb','BA':'#00adef','AB_BA':'#2929eb','AC':'#e2af25','CA':'#00b95d','Wall':'#999999'}
CHANNELS={'direct':'#e64b35','soft':'#3b78ba','total':'#222222'}
plt.rcParams.update({'font.family':'Arial','font.size':14,'axes.labelsize':17,'axes.titlesize':19,'xtick.labelsize':13,'ytick.labelsize':13,'axes.linewidth':1.1,'svg.fonttype':'none','savefig.dpi':300,'lines.linewidth':1.7,'lines.markersize':4})
audit=[]

# Write PNG and SVG versions of a panel and close its Matplotlib figure.
def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):fig.savefig(path.with_suffix('.'+ext),dpi=300,facecolor='white')
    plt.close(fig)

# Load a per-state grid from the projection output.
def field(m,state):return dict(np.load(RESULT/f'{case(m)}/fields/{state}.npz'))

# Discover available Total state times from the generated statistics.
def total_times(m):
    d=pd.read_csv(RESULT/case(m)/'statistics.csv')
    return sorted(d.loc[d.channel.eq('total'),'time_fs'].dropna().astype(int).unique())

# Render a periodic scalar or categorical map in physical cell coordinates, with an optional
# displacement-vector overlay.
def map_plot(f,values,title,bar,path,vmin=None,vmax=None,u=None,arrow_multiplier=None,categorical=False):
    c=f['cell'];n=int(np.sqrt(len(values)));verts=np.array([[0,0],[1,0],[1,1],[0,1],[0,0]])@c
    width=np.ptp(verts[:,0]);height=np.ptp(verts[:,1]);aspect=width/height
    fw,fh=7.2,4.7;rect=[.125,.16,.705,.705*fw/aspect/fh];fig=plt.figure(figsize=(fw,fh));ax=fig.add_axes(rect);cx=fig.add_axes([.85,rect[1],.032,rect[3]])
    p,q=np.meshgrid(np.arange(n+1)/n,np.arange(n+1)/n,indexing='ij');xy=np.stack([p,q],axis=-1)@c
    kw=dict(cmap='viridis',vmin=vmin,vmax=vmax)
    # Use fixed integer bins and stacking-family colors for domain labels.
    if categorical:kw=dict(cmap=ListedColormap([COLORS[x] for x in FAMILIES]),norm=BoundaryNorm(np.arange(7)-.5,6))
    im=ax.pcolormesh(xy[:,:,0],xy[:,:,1],values.reshape(n,n),shading='flat',rasterized=True,**kw)
    poly=Polygon(verts,facecolor='none',edgecolor='black',lw=1.2);ax.add_patch(poly)
    # Sample a sparse set of grid points for the quiver overlay and clip the arrows to the
    # supercell.
    if u is not None:
        stride=max(1,n//19);ix=np.arange(stride//2,n,stride);idx=(ix[:,None]*n+ix[None,:]).ravel();pos=f['frac'][idx]@c
        ar=ax.quiver(pos[:,0],pos[:,1],u[idx,0],u[idx,1],angles='xy',scale_units='xy',scale=1/arrow_multiplier,width=.0033,headwidth=3.1,headlength=4.1,color='black');ar.set_clip_path(poly)
    ax.set(xlim=(verts[:,0].min(),verts[:,0].max()),ylim=(verts[:,1].min(),verts[:,1].max()));ax.set_xlabel('x (Å)',fontsize=23);ax.set_ylabel('y (Å)',fontsize=23);ax.set_title(title,fontsize=25,pad=9);ax.tick_params(labelsize=17);ax.set_aspect('equal',adjustable='box')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(4));cb=fig.colorbar(im,cax=cx);cx.set_title(bar,fontsize=15,pad=10);cx.tick_params(labelsize=15)
    if categorical:cb.set_ticks(range(6));cb.set_ticklabels(FAMILIES)
    else:cb.locator=MaxNLocator(4);cb.update_ticks()
    fig.canvas.draw();ap=ax.get_position();cp=cx.get_position()
    assert abs(ap.height-cp.height)<1e-10
    audit.append(dict(file=str(path.relative_to(FIGURE)),main_width_height_ratio=aspect,colorbar_height_matches=True,main_height_fraction=ap.height,colorbar_height_fraction=cp.height,vmin=float(im.norm.vmin),vmax=float(im.norm.vmax),arrow_multiplier=arrow_multiplier,font='Arial',cmap='domain_fixed' if categorical else 'viridis'))
    save(fig,path)

# Export the map grid in fractional and Cartesian coordinates with the available field and
# response columns.
def export_map(f,path):
    xy=f['frac']@f['cell'];d=dict(f1=f['frac'][:,0],f2=f['frac'][:,1],x_A=xy[:,0],y_A=xy[:,1],u_relative_x_A=f['u_relative'][:,0],u_relative_y_A=f['u_relative'][:,1],u_material_x_A=f['u_material'][:,0],u_material_y_A=f['u_material'][:,1],theta_reconstruction_deg=f['theta_material_deg'],domain_label=f['domain_label'])
    for k in ('inner_I_I_height_A','GS_stacking_potential_meV','delta_theta_material_deg'):
        if k in f:d[k]=f[k]
    if 'delta_u_material' in f:
        d['delta_u_x_A']=f['delta_u_material'][:,0];d['delta_u_y_A']=f['delta_u_material'][:,1];d['delta_u_magnitude_A']=np.linalg.norm(f['delta_u_material'],axis=1)
    table(pd.DataFrame(d),path)

# Render GS benchmark comparisons and reconstruction maps from the collected tables and the
# saved field bundle.
def fig2():
    d=pd.read_csv(PAPER/'Figure2/structure_similarity.csv');d=d[d.dimensions.eq('xyz')].sort_values('theta_nominal_deg')
    fig,ax=plt.subplots(figsize=(7.2,4.7));fig.subplots_adjust(left=.14,right=.84,bottom=.20,top=.91);other=ax.twinx()
    for sp,color in [('Cr','#ef4141'),('I','#2929eb'),('All','#e2af25')]:
        s=d[d.species.eq(sp)];ax.plot(s.theta_nominal_deg,s.cosine_similarity,'o-',color=color,label=sp);other.plot(s.theta_nominal_deg,s.coordinate_RMS_A,'o:',color=color)
    ax.set(xlabel='Twist angle (°)',ylabel='Displacement cosine similarity');other.set_ylabel('Coordinate RMS (Å)');ax.legend(frameon=False,fontsize=12,loc='best');fig.text(.16,.955,'Solid: cosine similarity   Dotted: coordinate RMS',fontsize=10);save(fig,FIGURE/'Figure2/b_similarity')
    d=pd.read_csv(PAPER/'Figure2/domain_area_wide.csv');fig,ax=plt.subplots(figsize=(7.2,4.7));fig.subplots_adjust(left=.15,right=.96,bottom=.20,top=.91)
    for fam in ('AA','AB_BA','AC','CA','Wall'):
        ax.plot(d.theta_deg,d[fam+'_benchmark_percent']/100,'o-',color=COLORS[fam],label=fam.replace('_','+'))
        ax.plot(d.theta_deg,d[fam+'_prediction_percent']/100,'o:',alpha=.65,color=COLORS[fam])
    ax.set(xlabel='Twist angle (°)',ylabel='Area fraction',ylim=(0,1));ax.legend(frameon=False,fontsize=11,ncol=2,loc='upper left',bbox_to_anchor=(0,.89));ax.text(.02,.98,'Solid: benchmark   Dotted: prediction',transform=ax.transAxes,va='top',fontsize=10);save(fig,FIGURE/'Figure2/c_domain_area')
    example=14 if 14 in available_result_cases() else available_result_cases()[0]
    # Use the m14n13 GS field if present and scale the displayed arrows with a robust
    # displacement magnitude.
    f=field(example,'GS');u=f['u_relative'];mag=np.linalg.norm(u,axis=1);scale=.045*np.linalg.norm(f['cell'][0])/np.quantile(mag,.95)
    map_plot(f,mag,'Relaxation field',r'$|u_{rel}|$ (Å)',FIGURE/'Figure2/d_relaxation',0,mag.max(),u,scale)
    for key,title,bar,name in [('inner_I_I_height_A','Inner I–I height field','Height (Å)','d_height'),('GS_stacking_potential_meV','Stacking energy field','Energy (meV)','d_energy')]:map_plot(f,f[key],title,bar,FIGURE/f'Figure2/{name}')
    map_plot(f,f['domain_label'],'Domain distribution','Domain',FIGURE/'Figure2/d_domain',categorical=True)
    # Export the same grid used by the Figure 2 maps for downstream plotting.
    export_map(f,PAPER/f'Figure2/{case(example)}_GS_maps.csv.gz')
    # Composite uses the finished, consistently sized panels; source figures stay editable.
    fig,axes=plt.subplots(3,2,figsize=(14.4,14.1));fig.subplots_adjust(0,0,1,1,wspace=0,hspace=0)
    for ax,name in zip(axes.ravel(),['b_similarity','c_domain_area','d_relaxation','d_height','d_energy','d_domain']):ax.imshow(plt.imread(FIGURE/f'Figure2/{name}.png'));ax.axis('off')
    save(fig,FIGURE/'Figure2/Figure2_complete')

# Render a sequence of available Total-state stacking maps with the same periodic cell and
# category palette.
def domain_series():
    """Five total-state snapshots; identical labels, palette and physical aspect."""
    times=[t for t in (0,50,100,150,200) if t in total_times(14)]
    reference=None
    for t in times:
        f=field(14,f'{t:03d}fs_total')
        if reference is None:reference=f['cell']
        np.testing.assert_array_equal(f['cell'],reference)
        assert np.isin(f['domain_label'],np.arange(len(FAMILIES))).all()
        map_plot(f,f['domain_label'],f'Domains at {t} fs','Domain',FIGURE/f'Figure4/domain_{t:03d}fs',categorical=True)
    # Overview only: editable text remains in the five individual SVG panels.
    fig=plt.figure(figsize=(21.6,9.4))
    for t,(x,y) in zip(times,[(0,1),(1,1),(2,1),(.5,0),(1.5,0)]):
        ax=fig.add_axes([x/3,y/2,1/3,.5]);ax.imshow(plt.imread(FIGURE/f'Figure4/domain_{t:03d}fs.png'));ax.axis('off')
    save(fig,FIGURE/'Figure4/domain_0_50_100_150_200fs_overview')

# Render the time-series maps and aggregate diagnostics for m14n13. Its historical radial-peak
# panel is separate from the final Figure 4c helper.
def fig4():
    times=[t for t in (0,50,100,150,200) if t in total_times(14)]
    fs={t:field(14,f'{t:03d}fs_total') for t in times}
    later=[t for t in times if t>0]
    vmax=max((np.linalg.norm(fs[t]['delta_u_material'],axis=1).max() for t in later),default=0.)
    # Share a single arrow scale across the nonzero-time displacement maps.
    scale=.045*np.linalg.norm(fs[0]['cell'][0])/max(vmax,1e-12)
    for t in later:
        f=fs[t];u=f['delta_u_material'];map_plot(f,np.linalg.norm(u,axis=1),f'Δu at {t} fs',r'$|\Delta u|$ (Å)',FIGURE/f'Figure4/delta_u_{t:03d}fs',0,vmax,u,scale);export_map(f,PAPER/f'Figure4/maps/{t:03d}fs_total.csv.gz')
    f=fs[0];u=f['u_material'];mag=np.linalg.norm(u,axis=1);map_plot(f,mag,'0 fs relative to rigid',r'$|u_{rel}|$ (Å)',FIGURE/'Figure4/u_000fs_relative_rigid',0,mag.max(),u,.045*np.linalg.norm(f['cell'][0])/mag.max());export_map(f,PAPER/'Figure4/maps/000fs_total.csv.gz')
    twist_times=[t for t in (0,100,200) if t in times]
    lo=min(fs[t]['theta_material_deg'].min() for t in twist_times);hi=max(fs[t]['theta_material_deg'].max() for t in twist_times)
    for t in twist_times:
        f=field(14,f'{t:03d}fs_total');map_plot(f,f['theta_material_deg'],f'Local twist at {t} fs','Angle (°)',FIGURE/f'Figure4/local_twist_{t:03d}fs',lo,hi)
    domain_series()
    r=pd.read_csv(PAPER/'Figure4/radial_twist.csv');fig,axes=plt.subplots(2,2,figsize=(11,8));fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.95,hspace=.40,wspace=.32)
    for ax,fam in zip(axes.ravel(),('AA','AB_BA','AC','CA')):
        for t,col in [(0,'#333333'),(100,'#3b78ba'),(200,'#e64b35')]:
            s=r[(r.channel=='total')&(r.time_fs==t)&(r.family==fam)];ax.plot(s.r_A,s.theta_deg,label=f'{t} fs',color=col)
        ax.set(xlabel='r (Å)',ylabel='Local twist (°)',title=fam.replace('_','+'));ax.legend(frameon=False,fontsize=11)
    save(fig,FIGURE/'Figure4/radial_twist')
    s=pd.read_csv(PAPER/'Figure4/statistics.csv');a=pd.read_csv(PAPER/'Figure4/domain_area.csv');fig,axs=plt.subplots(2,2,figsize=(12,8.8));fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.94,hspace=.42,wspace=.36)
    for ch,col in CHANNELS.items():
        g=s[s.channel.eq(ch)];axs[0,0].plot(g.time_fs,g.theta_RMS_delta0_deg,'o-',color=col,label=ch);axs[0,1].plot(g.time_fs,g.u_RMS_delta0_A,'o-',color=col,label=ch);axs[1,1].plot(g.time_fs,g.wall_width_A,'o-',color=col,label=ch)
    for fam in FAMILIES:
        g=a[a.channel.eq('total')&a.family.eq(fam)];axs[1,0].plot(g.time_fs,g.delta_area_pp,color=COLORS[fam],label=fam)
    for ax,title,y in zip(axs.ravel(),['Twist response','Displacement response','Domain response','Mask-based wall width'],['Δθ RMS (°)','Δu RMS (Å)','Area change (pp)','A_wall / L_skeleton (Å)']):ax.set(xlabel='Time (fs)',ylabel=y,title=title);ax.legend(frameon=False,fontsize=10,ncol=2)
    save(fig,FIGURE/'Figure4/time_statistics')
    # Plot the historical moving radial peak diagnostic. Use analysis/figure4c_fixed_radius.py
    # for the accepted fixed-radius time trace.
    d=pd.read_csv(PAPER/'Figure4/theta_peak.csv');fig,axs=plt.subplots(2,2,figsize=(11,8));fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.94,hspace=.40,wspace=.34)
    for ax,fam in zip(axs.ravel(),('AA','AB_BA','AC','CA')):
        for ch,col in CHANNELS.items():
            g=d[d.family.eq(fam)&d.channel.eq(ch)];ax.plot(g.time_fs,g.theta_peak_delta0_deg,color=col,label=ch)
        ax.set(xlabel='Time (fs)',ylabel='Radial peak |Δθ| (°)',title=fam.replace('_','+'));ax.legend(frameon=False,fontsize=10)
    save(fig,FIGURE/'Figure4/radial_peak_response')

# Render the cross-angle RMS responses, domain populations, and mask-based wall widths from the
# collected endpoints.
def fig5():
    s=pd.read_csv(PAPER/'Figure5/statistics.csv').sort_values('theta_nominal_deg');a=pd.read_csv(PAPER/'Figure5/domain_area_0to200fs_wide.csv');fig,axs=plt.subplots(2,2,figsize=(12,8.8));fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.94,hspace=.42,wspace=.36)
    for ch,col in CHANNELS.items():
        g=s[s.channel.eq(ch)&s.time_fs.eq(200)];axs[0,0].plot(g.theta_nominal_deg,g.theta_RMS_delta0_deg,'o-',color=col,label=ch);axs[0,1].plot(g.theta_nominal_deg,g.u_RMS_delta0_A,'o-',color=col,label=ch)
    for fam in ('AA','AB_BA','AC','CA','Wall'):axs[1,0].plot(a.theta_deg,a[fam+'_delta_total_pp'],'o-',color=COLORS[fam],label=fam.replace('_','+'))
    for state,col,lab in [('GS','#777777','GS'),('000fs_total','#3b78ba','0 fs'),('200fs_total','#e64b35','200 fs')]:
        g=s[s.state.eq(state)];axs[1,1].plot(g.theta_nominal_deg,g.wall_width_A,'o-',color=col,label=lab)
    for ax,title,y in zip(axs.ravel(),['Twist response: 0 → 200 fs','Displacement response: 0 → 200 fs','Domain response: 0 → 200 fs','Mask-based wall width'],['Δθ RMS (°)','Δu RMS (Å)','Area change (pp)','A_wall / L_skeleton (Å)']):ax.set(xlabel='Twist angle (°)',ylabel=y,title=title);ax.legend(frameon=False,fontsize=10,ncol=2)
    save(fig,FIGURE/'Figure5/angle_statistics')
    fig,axs=plt.subplots(1,2,figsize=(12,4.7));fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.89,wspace=.37)
    g=s[s.state.eq('GS')];axs[0].plot(g.theta_nominal_deg,g.theta_RMS_rigid_deg,'o-',color='#777777',label='GS')
    for ch,col in CHANNELS.items():
        g=s[s.channel.eq(ch)&s.time_fs.eq(200)];axs[0].plot(g.theta_nominal_deg,g.theta_RMS_rigid_deg,'o-',color=col,label='200 fs '+ch)
    for fam in ('AA','AB_BA','AC','CA','Wall'):
        axs[1].plot(a.theta_deg,a[fam+'_0fs_total_percent']/100,':',color=COLORS[fam]);axs[1].plot(a.theta_deg,a[fam+'_200fs_total_percent']/100,'o-',color=COLORS[fam],label=fam.replace('_','+'))
    axs[0].set(xlabel='Twist angle (°)',ylabel='Local twist RMS (°)',title='Reconstruction relative to rigid');axs[1].set(xlabel='Twist angle (°)',ylabel='Area fraction',title='Dotted: 0 fs   Solid: 200 fs')
    for ax in axs:ax.legend(frameon=False,fontsize=10,ncol=2)
    save(fig,FIGURE/'Figure5/absolute_state_comparison')

# Render the available figures and save a machine-readable map styling audit.
def main():
    fig2()
    if 14 in available_result_cases():fig4()
    fig5();dump(audit,FIGURE/'style_and_scale_audit.json');print('Rendered',len(audit),'standardized maps for supplied cases/times',flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--domains-only',action='store_true',help='Render m14n13 total domains at 0/50/100/150/200 fs without recomputing projections')
    args=parser.parse_args()
    if args.domains_only:
        domain_series();path=FIGURE/'style_and_scale_audit.json';previous=json.loads(path.read_text(encoding='utf8')) if path.exists() else []
        updated={x['file'] for x in audit};dump([x for x in previous if x['file'] not in updated]+audit,path)
        print('Rendered supplied total-state domain maps and overview',flush=True)
    else:main()
