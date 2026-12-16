"""Two additional fixed azimuths. Only change framing if a body would be clipped."""
from mine import *
from clean import cfg
def main():
    src=np.load(P/'back.npz')['source']
    recipes=json.loads((H/'recipes.json').read_text())
    ex=np.load(P/'extra.npz');j=ex['j'];y=ex['labels']
    views=[];labels=[];indices=[]
    for i in src:
        for sign in (-1,1):
            c=recipes[i].copy()
            delta=sign*np.pi/2
            c.update(theta=c['theta']+delta,index=len(views),seed=16000000+int(np.where(src==i)[0][0]))
            theta=c['theta']
            co,si=np.cos(theta),np.sin(theta)
            u=j[i,:, :,0]*co-j[i,:,:,2]*si
            dep=c['distance']-j[i,:,:,0]*si-j[i,:,:,2]*co
            if dep.min()<1:continue
            c['offset']=float((u.max()+u.min())*.5)
            min_span=2.1*c['distance']*max(((abs(u-c['offset'])+.12)/dep).max()*16/9,((abs(j[i,:,:,1]-c['height'])+.16)/dep).max())
            c['fov']=max(c['fov'],float(np.rad2deg(2*np.arctan(min_span/(2*c['distance'])))))
            if checks(j[i],c)['flags']:continue
            t=y[i].copy()
            t[:,32]=-sign*y[i,:,33];t[:,33]=sign*y[i,:,32]
            t[:,34]=sign*y[i,:,35];t[:,35]=-sign*y[i,:,34];t[:,39]-=90*sign
            views.append(c);labels.append(t);indices.append(i)
    print(len(views),len(set(indices)))
    np.savez(P/'sides.npz',labels=np.stack(labels),source=indices,ids=ex['ids'][indices])
    (H/'sides.json').write_text(json.dumps(views,indent=1))
if __name__=='__main__':main()
