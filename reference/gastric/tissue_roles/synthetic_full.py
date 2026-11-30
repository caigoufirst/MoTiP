from tissue_engine import *
from original_geometry_functions import contact_segments
from original_numeric import iter_numeric_window

def main():
    examples={
        'no_merge':([(0,0),(0,1),(0,2)],[2,2,3]),
        'merge_with_existing_S19':([(0,0),(0,1),(0,2)],[2,19,3]),
        'split_S02':([(0,0),(0,1),(0,2)],[2,2,2]),
        'simultaneous_split_merge':([(0,0),(0,1),(0,2),(1,1)],[2,2,2,19]),
        'partial_and_restore':([(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)],[2,2,2,19,2,19])}
    rows=[];kernel=APKernal()
    for name,(xy,ss) in examples.items():
        xy=np.asarray(xy,int);ss=np.asarray(ss,int);ids=np.array(['p%d'%i for i in range(len(ss))]);source=np.flatnonzero(ss==2)
        edges=np.array([(i,j) for i,j in itertools.combinations(range(len(ss)),2) if abs(xy[i]-xy[j]).sum()==1],int).reshape(-1,2)
        box=(0,0,int(xy[:,1].max()+1)*224,int(xy[:,0].max()+1)*224)
        def measure(labels):
            pp=partition(ids,labels,edges);ps=np.unique(pp);states=np.array([labels[np.flatnonzero(pp==p)[0]] for p in ps])
            rr=np.zeros((len(ps),len(ps)),np.uint8);direct=np.zeros_like(rr)
            raster=np.full((box[3],box[2]),-1,np.int32)
            patchrect=[]
            for i,(y,x) in enumerate(xy):raster[y*224:(y+1)*224,x*224:(x+1)*224]=pp[i];patchrect.append((x*224,y*224,(x+1)*224,(y+1)*224))
            seg=contact_segments(raster,box);rect=rectangles_by_region(raster,box)
            for a,b in itertools.combinations(map(int,ps),2):
                membersa=np.flatnonzero(pp==a);membersb=np.flatnonzero(pp==b)
                contact=any(tuple(sorted((int(i),int(j)))) in {tuple(v) for v in edges} for i in membersa for j in membersb)
                dist=min(rect_witness(patchrect[i],patchrect[j])[0] for i in membersa for j in membersb)
                rr[a,b]=rr[b,a]=1 if contact else 2 if dist<=224**2 else 0
                if (a,b) in seg:direct[a,b]=direct[b,a]=1
                elif nearest_minimum(rect[a],rect[b],224) is not None:direct[a,b]=direct[b,a]=2
            assert np.array_equal(rr,direct)
            relations={(a,b):'0CP'[rr[a,b]] for a,b in itertools.combinations(map(int,ps),2) if rr[a,b]}
            obs=list(iter_numeric_window(dict(enumerate(states)),relations,0));obs=np.concatenate(obs) if obs else np.empty((0,8),int)
            keys,masks=kernel.enumerate(states,rr)
            return pp,rr,Counter(map(int,obs[:,5])),Counter(map(int,keys)),np.array([sum(int(k>>np.uint64(60))==o for k in keys) for o in [4,5,6]])
        original=measure(ss)
        for bit in range(1<<len(source)):
            chosen=source[[bool(bit>>j&1) for j in range(len(source))]];edited=ss.copy();edited[chosen]=19;result=measure(edited)
            restored=edited.copy();restored[chosen]=ss[chosen];replay=measure(restored)
            assert np.array_equal(restored,ss) and np.all(restored[ss==19]==19)
            for a,b in zip(original,replay):assert np.array_equal(a,b) if isinstance(a,np.ndarray) else a==b
            rows.append(dict(layout=name,edit_bits=bit,edited_units=len(chosen),parent_count=len(set(result[0])),raster_vs_union_CP_exact=True,all_induced23_measured=True,all_AP46_measured=True,opportunities_measured=True,full_restore_graph_counts_exact=True))
    save('synthetic_full_measurement.tsv',rows);js(OUT/'SYNTHETIC_FULL_MEASUREMENT.json',dict(passed=True,layouts=list(examples),exhaustive_edit_states=len(rows),no_model_predictions=True,no_scientific_samples=True))
    say('SYNTHETIC_FULL_MEASUREMENT_COMPLETE',states=len(rows))

if __name__=='__main__':main()
