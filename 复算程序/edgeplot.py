"""图 4　用统一色标显示完整阵列的初始速率，斜邻示意只保留局部。"""
from plots import plt,mpl,navy,teal,red,save,Rectangle,np,layout,LinearSegmentedColormap
from matplotlib.collections import LineCollection

def illustration(ax):
    ax.set_aspect('equal')
    ax.set_xlim(-1.25,1.25);ax.set_ylim(-1.92,1.92)
    ax.axis('off')
    for y,edge in [(1.07,True),(-.84,False)]:
        ax.text(0,y-.95,'外沿有 2 根近邻' if edge else '内部有 4 根近邻',
                ha='center',va='center',size=11.8,weight='bold',color=navy)
        ax.plot([-.95,.95],[y,y],lw=.85,color='#B6C8CF',zorder=0)
        for x in [-.53,.53]:
            for sign in (-1,1):
                miss=edge and sign==1
                mid=y+sign*.47
                ax.plot([0,x],[y,mid],ls=(0,(1.8,1.8)),lw=1.12,color='#B7C9CD',zorder=0)
                if miss:
                    ax.add_patch(Rectangle((x-.056,mid-.28),.112,.56,fc='white',ec='#91A4AC',lw=1.15,linestyle=(0,(2,1.5))))
                else:
                    ax.plot([x,x],[mid-.245,mid+.245],lw=5.8,color=teal,solid_capstyle='round')
        ax.plot([-.30,.30],[y,y],color=red,lw=6.6,solid_capstyle='round',zorder=4)
    ax.text(0,2.13,'同一方向的目标磁体',ha='center',va='center',size=12.1,weight='bold')

def draw():
    fig=plt.figure(figsize=(9.12,3.55))
    a=fig.add_axes([.005,.145,.224,.78])
    illustration(a)
    cmap=LinearSegmentedColormap.from_list('rate',['#186E78','#68AFA6','#E9CD86','#D77937','#AF3218'])
    norm=mpl.colors.Normalize(0,.09)
    for p,left in [(0,.242),(1,.61)]:
        ax=fig.add_axes([left,.16,.383,.78])
        k=8+2*p
        xy,v,_,J=layout(k,1.)
        w=1/(1+np.exp(2*J.sum(1)/1.6))
        seg=np.stack([xy-.335*v,xy+.335*v],1)
        ax.add_collection(LineCollection(seg,linewidths=3.28,colors=cmap(norm(w)),capstyle='round'))
        ax.set_aspect('equal');ax.axis('off')
        ax.set_xlim(-.48,k+.48);ax.set_ylim(k+.48,-.48)
        if p:
            ax.add_patch(Rectangle((.74,.74),8.52,8.52,fill=False,ls=(0,(3,2)),lw=1.25,ec='#354B6A',zorder=10))
        ax.set_title('原阵列  8 × 8' if not p else '向外补一圈  10 × 10',size=12.3,pad=4.6)
    bar=fig.add_axes([.457,.085,.494,.034])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=bar,orientation='horizontal',ticks=[0,.03,.06,.09])
    cb.ax.tick_params(labelsize=10.3,pad=3)
    cb.outline.set_visible(False)
    fig.text(.425,.092,'单根初始翻转速率',va='center',ha='right',color=navy,size=11.2)
    save(fig,'04_边界效应')

if __name__=='__main__':draw()