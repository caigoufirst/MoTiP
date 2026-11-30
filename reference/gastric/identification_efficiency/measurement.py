"""Actual relation overrides, complete C/P/U reenumeration and spatial regrouping."""
from repository import *
from original_numeric import iter_numeric_window, _window_locus_components, decode_type
import ctypes
from types import SimpleNamespace

def numeric_key(n):
    v,ss,ee=decode_type(n)
    return v+'|'+'.'.join('S%02d'%s for s in ss)+'|'+''.join('0CP'[x] for x in ee)

class APKernal:
    def __init__(self):
        self.lib=ctypes.CDLL(str(track(CFG['sources']['AP_kernel'])))
        self.ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        self.bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        self.up=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
        self.hp=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS')
        self.lib.enumerate_graph.argtypes=[ctypes.c_int,self.ip,self.bp,self.bp,self.up,self.up,self.hp,self.hp]
        self.lib.enumerate_graph.restype=ctypes.c_int
    def enumerate(self,states,rr):
        n=len(states)
        if n<4:return np.empty(0,np.uint64),np.empty(0,np.uint64)
        assert n<=16
        cap=sum(math.comb(n,k) for k in [4,5,6] if n>=k)
        keys=np.empty(cap,np.uint64);masks=np.empty(cap,np.uint64)
        aa=np.empty(cap,np.uint16);mm=np.empty(cap,np.uint16)
        num=self.lib.enumerate_graph(n,np.ascontiguousarray(states,np.int32),np.ascontiguousarray(rr,np.uint8),np.zeros(n,np.uint8),keys,masks,aa,mm)
        assert 0<=num<=cap
        return keys[:num].copy(),masks[:num].copy()

class PatientGraph:
    def __init__(self,ds,record,kernel=None):
        self.ds=ds;self.record=SimpleNamespace(**record._asdict());self.patient=record.patient_id;self.pi=int(record.row_index)
        self.here=Path(record.graph_path).parent;self.kernel=kernel or APKernal()
        self.cache=RUN/'cache'/self.patient;self.cache.mkdir(exist_ok=True)
        self.task=read(record.task_path)
        con=connect(record.graph_path);con.row_factory=sqlite3.Row
        self.regions=[dict(r) for r in con.execute('SELECT * FROM regions ORDER BY region_id')]
        self.windows=[dict(r) for r in con.execute('SELECT * FROM windows ORDER BY i,j')]
        self.np=len(self.regions);self.nw=len(self.windows)
        assert all(w['status']=='complete' for w in self.windows)
        assert self.nw==self.task['expected_windows']
        assert [r['region_id'] for r in self.regions]==list(range(self.np))
        self.states=np.array([r['state'] for r in self.regions],int)
        self.parent_area=np.array([r['area_px']*.25 for r in self.regions])
        self.windex={w['window_id']:i for i,w in enumerate(self.windows)}
        wn=defaultdict(list)
        for r in con.execute('SELECT * FROM window_nodes ORDER BY window_id,region_id'):wn[self.windex[r['window_id']]].append(r['region_id'])
        self.nodes={w:np.array(wn[w],int) for w in range(self.nw)}
        self.pos={w:{int(p):j for j,p in enumerate(self.nodes[w])} for w in range(self.nw)}
        self.rel={w:{} for w in range(self.nw)};self.edge_witness={};self.profiles=defaultdict(dict)
        codes={'none':0,'C':1,'P':2}
        for r in con.execute('SELECT * FROM pair_decisions'):
            w=self.windex[r['window_id']];a,b=int(r['a']),int(r['b']);assert a<b and r['relation'] in codes
            self.profiles[(a,b)][w]=codes[r['relation']]
            if codes[r['relation']]:self.rel[w][(a,b)]=r['relation']
        for r in con.execute('SELECT * FROM edges'):
            r=dict(r);w=self.windex[r['window_id']];ab=(int(r['a']),int(r['b']))
            assert self.rel[w][ab]==r['relation']
            if r['relation']=='C':assert r['length_px']>0 and self.states[ab[0]]!=self.states[ab[1]]
            else:assert r['distance_sq']>=0
            self.edge_witness[(w,*ab)]=r
        for w in range(self.nw):
            ps=self.nodes[w];j=json.loads(self.windows[w]['graph_json'])
            assert j['completeness']['unknown_pairs']==0 and j['completeness']['node_pairs']==math.comb(len(ps),2)
            assert set(map(int,j['nodes']))==set(ps)
            assert {(int(e['a']),int(e['b'])):e['relation'] for e in j['edges']}==self.rel[w]
            for ab in itertools.combinations(ps,2):assert w in self.profiles[tuple(map(int,ab))]
        con.close()
        self.coarse_nw=self.nw
        raw=load(BASE/f'features/patients/{self.patient}/raw.pkl')
        coords={(w['i'],w['j']):i for i,w in enumerate(self.windows)}
        rebuilt_path=BASE/f'features/patients/{self.patient}/reconstructed_boundary_window_graphs.pkl'
        rebuilt=load(rebuilt_path) if rebuilt_path.exists() else []
        rebuilt={tuple(map(int,row['indices'])):row['graph'] for row in rebuilt}
        self.ap_windows=[];self.ap_original_ordinals={}
        for aw,xy in enumerate(raw['window_indices']):
            ij=tuple(map(int,2*xy))
            if ij not in coords:
                original=rebuilt[ij];w=len(self.windows);coords[ij]=w
                box=original['box_px'];wid=self.patient+'__AP_boundary_i%d_j%d'%ij
                self.windows.append(dict(window_id=wid,i=ij[0],j=ij[1],x0=box[0],y0=box[1],x1=box[2],y1=box[3],status='complete',graph_json=json.dumps(clean(original)),AP_only=True))
                ps=raw['observation_parent'][raw['observation_window']==aw].astype(int)
                self.nodes[w]=ps;self.pos[w]={int(p):j for j,p in enumerate(ps)}
                er={(int(e['a']),int(e['b'])):e for e in original['edges']}
                self.rel[w]={ab:e['relation'] for ab,e in er.items()}
                for a,b in itertools.combinations(map(int,ps),2):
                    code={'C':1,'P':2}.get(self.rel[w].get((a,b)),0);self.profiles[(a,b)][w]=code
                    if code:self.edge_witness[(w,a,b)]=er[(a,b)]
            w=coords[ij];self.ap_windows.append(w);self.ap_original_ordinals[w]=aw
            assert np.array_equal(self.nodes[w],raw['observation_parent'][raw['observation_window']==aw])
        self.ap_window_set=set(self.ap_windows);self.nw=len(self.windows)
        self.matrices={w:self.matrix(w) for w in range(self.nw)}
        self.atoms=frame(self.here/'support/atoms.parquet')
        self.atom_lookup={(int(r.region_id),int(r.cell_i),int(r.cell_j)):int(r.atom_id) for r in self.atoms.itertuples()}
        self.atom_vals=self.atoms[['area_px','x_moment2','y_moment2']].to_numpy(np.int64)
        self.support_summary=read(self.here/'support/factorization.json')
        assert int(self.atoms.area_px.sum())==self.task['support_pixels']
        assert self.task['support_pixels']*.25/1e6==self.ds.m['areas'][self.pi]
        assert np.array_equal(raw['parent_state'],self.states) and np.array_equal(raw['parent_area_um2'],self.parent_area)
        self.identity=dict(states=ah(self.states),parent_area=ah(self.parent_area),atoms=sha(self.here/'support/atoms.parquet'),window_grid=ah(np.array([[w[k] for k in ['i','j','x0','y0','x1','y1']] for w in self.windows])),relations=hashlib.sha256(json.dumps(clean(sorted((a,b,sorted(v.items())) for (a,b),v in self.profiles.items()))).encode()).hexdigest())
        self.base_obs=None;self.base_groups=None;self.base_loci=None;self.base_ap=None;self.base_features=None
        self.support_cache={}
    def matrix(self,w,overrides=None):
        rr=np.zeros((len(self.nodes[w]),len(self.nodes[w])),np.uint8)
        for (a,b),rel in self.rel[w].items():
            i,j=self.pos[w][a],self.pos[w][b];rr[i,j]=rr[j,i]='0CP'.index(rel)
        if overrides:
            for (ww,a,b),v in overrides.items():
                if ww!=w:continue
                i,j=self.pos[w][a],self.pos[w][b];rr[i,j]=rr[j,i]=v
        return rr
    def enumerate23(self,w,rr):
        if w>=self.coarse_nw:return np.empty((0,8),np.int64)
        ps=self.nodes[w]
        if len(ps)<2:return np.empty((0,8),np.int64)
        aa,bb=np.nonzero(np.triu(rr,1));rel={(int(ps[i]),int(ps[j])):'0CP'[int(rr[i,j])] for i,j in zip(aa,bb)}
        rows=list(iter_numeric_window({int(p):int(self.states[p]) for p in ps},rel,w))
        return np.concatenate(rows) if rows else np.empty((0,8),np.int64)
    def ap(self,w,rr):
        if w not in self.ap_window_set:return np.empty(0,np.uint64),np.empty(0,np.uint64)
        return self.kernel.enumerate(self.states[self.nodes[w]],rr)
    def groups(self,arrays):
        arrays=[x for x in arrays if len(x)]
        if not arrays:return {}
        a=np.concatenate(arrays)
        order=np.lexsort(tuple(a[:,k] for k in [6,4,3,2,1,0]));a=a[order]
        cuts=np.flatnonzero(np.r_[True,np.any(a[1:,:5]!=a[:-1,:5],axis=1),True])
        return {tuple(map(int,a[s,:5])):(int(a[s,5]),tuple(map(int,a[s:e,6]))) for s,e in zip(cuts[:-1],cuts[1:])}
    def components(self,ws):
        remaining=set(ws);out=[]
        while remaining:
            seed=min(remaining);remaining.remove(seed);todo=[seed];comp=[]
            while todo:
                w=todo.pop();comp.append(w);i,j=self.windows[w]['i'],self.windows[w]['j']
                for ii,jj in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                    u=self.coord_index.get((ii,jj))
                    if u in remaining:remaining.remove(u);todo.append(u)
            out.append(tuple(sorted(comp)))
        return out
    def support(self,nodes,ws):
        key=(nodes,ws)
        if key in self.support_cache:return self.support_cache[key]
        cells={(self.windows[w]['i']+di,self.windows[w]['j']+dj) for w in ws for di,dj in [(0,0),(1,0),(0,1),(1,1)]}
        ids=tuple(sorted(self.atom_lookup[(p,i,j)] for p in nodes for i,j in cells if (p,i,j) in self.atom_lookup))
        assert ids
        vals=self.atom_vals[list(ids)].sum(0)
        ans=(int(vals[0]),int(vals[1]),int(vals[2]),ids)
        self.support_cache[key]=ans;return ans
    def loci(self,groups):
        self.coord_index={(w['i'],w['j']):i for i,w in enumerate(self.windows)}
        result=[]
        for key,(num,ws) in groups.items():
            ns=tuple(x for x in key[:3] if x>=0)
            for cc in self.components(ws):
                ar,xm,ym,atoms=self.support(ns,cc)
                result.append((*key,num,cc,ar,xm,ym,atoms))
        return result
    def reference_loci(self,arrays):
        """Independent full-scope sparse component labelling, not fixed-locus reuse."""
        aa=[a for a in arrays if len(a)]
        if not aa:return []
        rows,lab,first,counts=_window_locus_components(np.concatenate(aa),self.windows)
        order=np.argsort(lab,kind='stable');offset=np.r_[0,np.cumsum(counts)]
        out=[]
        for l,start in enumerate(first):
            row=rows[start];key=tuple(map(int,row[:5]));num=int(row[5]);ws=tuple(sorted(map(int,rows[order[offset[l]:offset[l+1]],6])))
            ar,xm,ym,atoms=self.support(tuple(x for x in key[:3] if x>=0),ws)
            out.append((*key,num,ws,ar,xm,ym,atoms))
        return out
    def summarize(self,loci,aps):
        ds=self.ds;nf,ng=ds.nf,ds.ng
        n=len(loci);li=[];fi=[];gg=[];unknown=Counter();type_counts=Counter(r[5] for r in loci)
        for i,r in enumerate(loci):
            ns=r[:3];v=r[3];code=r[4];ee=[code%3,(code//3)%3,(code//9)%3]
            dy=ns[2]<0;nedges=sum(e>0 for e in ee);block=v*3+(0 if dy else 2 if nedges==3 else 1)
            degree=[(ee[0]>0)+(ee[1]>0),(ee[0]>0)+(ee[2]>0),(ee[1]>0)+(ee[2]>0)]
            for j,p in enumerate(ns):
                if p<0 or (not dy and nedges==2 and degree[j]!=2):continue
                others=sorted(int(self.states[q]) for k,q in enumerate(ns) if q>=0 and k!=j)
                key=(block,int(self.states[p]),*others);idx=ds.lut.get(key,-1);group=ds.rootmap.get((block,int(self.states[p])))
                if group is None:raise RuntimeError('Undefined original denominator root: '+str(key))
                li.append(i);fi.append(idx);gg.append(group)
                if idx<0:unknown[key]+=1
        li=np.array(li,int);fi=np.array(fi,int);gg=np.array(gg,int);known=fi>=0
        areas=np.array([r[7]*.25 for r in loci]);xy=np.array([[r[8]/(4*r[7]),r[9]/(4*r[7])] for r in loci])
        ar=np.bincount(fi[known],weights=areas[li[known]],minlength=nf)
        den=np.bincount(gg,weights=areas[li],minlength=ng)
        local=[]
        for origin in [0,500]:
            _,bi=np.unique(np.floor((xy-origin)/1000).astype(int),axis=0,return_inverse=True);nb=int(bi.max())+1
            root_ct=coo_matrix((np.ones(len(li)),(bi[li],gg)),shape=(nb,ng)).toarray()
            root_ar=coo_matrix((areas[li],(bi[li],gg)),shape=(nb,ng)).toarray()
            ca=coo_matrix((areas[li[known]],(bi[li[known]],fi[known])),shape=(nb,nf)).tocsr()
            valid=root_ct>=5;vd=np.where(valid,root_ar,0).sum(0);ad=root_ar.sum(0)
            c=ca.tocoo();g=ds.cg[c.col];keep=valid[c.row,g];col=c.col[keep];val=c.data[keep];dd=root_ar[c.row[keep],g[keep]]
            covered=np.bincount(col,weights=dd,minlength=nf);mass=np.bincount(col,weights=val,minlength=nf);second=np.bincount(col,weights=val*val/dd,minlength=nf)
            local.append((div(covered,vd[ds.cg]),div(second,mass),div(vd,ad),(root_ct.sum(0)==0).astype(float)))
        coverage,conc,valid,empty=[np.mean([v[i] for v in local],axis=0) for i in range(4)]
        apcounts=np.zeros(16,np.int64);opp=np.zeros(3,np.int64);allap=Counter()
        for keys,masks in aps.values():
            kk,nn=np.unique(keys,return_counts=True)
            allap.update({int(k):int(n) for k,n in zip(kk,nn)})
            for k,j in ds.keypos.items():apcounts[j]+=int((keys==k).sum())
            for j,k in enumerate([4,5,6]):opp[j]+=int((keys>>np.uint64(60)==k).sum())
        return dict(area=ar,den=den,coverage=coverage,concentration=conc,valid=valid,empty=empty,AP_counts=apcounts,opportunities=opp,type_counts=dict(type_counts),AP_all_counts=dict(allap),unknown_coarse=dict(unknown),n_loci=n)
    def baseline(self):
        start=time.monotonic();self.base_obs={};self.base_ap={}
        for w in range(self.nw):
            self.base_obs[w]=self.enumerate23(w,self.matrices[w]);self.base_ap[w]=self.ap(w,self.matrices[w])
            if w%2000==0:say('ZERO_ENUM',patient=self.patient,windows=w,total=self.nw)
        self.base_groups=self.groups(self.base_obs.values());self.base_loci=self.loci(self.base_groups)
        self.base_features=self.summarize(self.base_loci,self.base_ap)
        # Verify every reconstructed original locus against persisted actual groups,
        # memberships and exact support, independent of historical integer IDs.
        historic=[]
        for p in sorted((self.here/'compact/loci').glob('*.parquet')):
            historic.extend(frame(p,columns=['a','b','c','view','relation_code','type_numeric','window_ordinals','locus_id']).to_dict('records'))
        canon=lambda rr:tuple(sorted(tuple(r[:6])+(tuple(r[6]),int(r[7]),int(r[8]),int(r[9])) for r in rr))
        footprints={name:np.load(track(self.here/'support'/(name+'.npy')),mmap_mode='r') for name in ['footprint_area_px','x_moment2','y_moment2']}
        old=[]
        for r in historic:
            i=int(r['locus_id']);old.append((r['a'],r['b'],r['c'],r['view'],r['relation_code'],r['type_numeric'],tuple(map(int,r['window_ordinals'])),*[int(footprints[k][i]) for k in ['footprint_area_px','x_moment2','y_moment2']]))
        assert canon(self.base_loci)==tuple(sorted(old)),(self.patient,'locus/support replay')
        expected=self.ds.original_features(self.pi);errors={}
        for k,v in expected.items():
            err=float(abs(self.base_features[k]-v).max(initial=0));errors[k]=err
            assert np.allclose(self.base_features[k],v,rtol=1e-12,atol=1e-10),(self.patient,k,err)
        assert np.array_equal(self.base_features['AP_counts'][:9],self.ds.m['fixed_instances'][self.pi])
        assert np.array_equal(self.base_features['opportunities'],self.ds.m['opportunities'][self.pi])
        # Exact AP identity includes all original keys and masks in the original
        # node ordering. Count replay for all 4–6 node canonical types is complete.
        inst=load(Path(CFG['sources']['AP_instances'])/self.patient/'instances.pkl')
        orig=Counter(map(int,inst['key']));assert orig==Counter(self.base_features['AP_all_counts'])
        dump(self.cache/'graph.pkl',self)
        save(self.patient+'_zero_loci.parquet',pd.DataFrame([dict(a=r[0],b=r[1],c=r[2],view=r[3],relation_code=r[4],type_numeric=r[5],windows=list(r[6]),footprint_area_px=r[7],x_moment2=r[8],y_moment2=r[9],atoms=list(r[10])) for r in self.base_loci]))
        say('ZERO_MEASUREMENT_PASS',patient=self.patient,loci=len(self.base_loci),AP_instances=sum(orig.values()),errors=errors,seconds=time.monotonic()-start)
        return dict(patient_id=self.patient,loci=len(self.base_loci),AP_instances=sum(orig.values()),windows=self.nw,integer_counts_exact=True,locus_memberships_exact=True,support_exact=True,errors=errors,seconds=time.monotonic()-start)
    def __getstate__(self):
        d=dict(self.__dict__);d['kernel']=None;d['ds']=None;return d
    def overrides(self,edges,before,after,restore=False,sham=False):
        edits={};rows=[]
        for a,b in sorted(edges):
            assert (a,b) in self.profiles
            for w,old in sorted(self.profiles[(a,b)].items()):
                new=old if restore or sham else after if old==before else old
                edits[(w,a,b)]=new
                rows.append(dict(patient_id=self.patient,slide=self.record.wsi_id,a=a,b=b,window_ordinal=w,window_id=self.windows[w]['window_id'],before=old,after=new,applied=old!=new,source='exact_original_relation_manifest' if restore else 'same_relation_sham' if sham else 'relation_override'))
        return edits,rows
    def changed_graph(self,w,overrides):
        rr=self.matrix(w,overrides);g=json.loads(self.windows[w]['graph_json']);g['relation_source']='relation_override'
        newedges=[];decisions=[]
        ps=self.nodes[w]
        for i,j in itertools.combinations(range(len(ps)),2):
            a,b=int(ps[i]),int(ps[j]);code=int(rr[i,j]);decisions.append(dict(a=a,b=b,relation=['none','C','P'][code],source='relation_override' if (w,a,b) in overrides and code!=self.profiles[(a,b)][w] else 'original'))
            if code:
                e=dict(self.edge_witness[(w,a,b)]);e['relation']='0CP'[code]
                if (w,a,b) in overrides and code!=self.profiles[(a,b)][w]:e['relation_override']=True;e['geometry_witness_source']='original_unmodified'
                newedges.append(e)
        g['edges']=newedges;g['pair_decisions']=decisions
        assert {(e['a'],e['b']):e['relation'] for e in g['edges']}=={(d['a'],d['b']):d['relation'] for d in decisions if d['relation']!='none'}
        return rr,g
    def measure(self,overrides,mode='incremental'):
        touched=sorted({w for w,a,b in overrides});obs=dict(self.base_obs);aps=dict(self.base_ap)
        for w in touched:
            rr,g=self.changed_graph(w,overrides);obs[w]=self.enumerate23(w,rr);aps[w]=self.ap(w,rr)
        if mode=='reference':loci=self.reference_loci(obs.values())
        else:
            old=self.groups([self.base_obs[w] for w in touched]);new=self.groups([obs[w] for w in touched]);affected=set(old)|set(new)
            groups={};ts=set(touched)
            for k in affected:
                orig=self.base_groups.get(k);after=new.get(k);ws=set(orig[1] if orig else ())-ts
                if after:ws.update(after[1])
                if ws:groups[k]=((after or orig)[0],tuple(sorted(ws)))
            loci=[r for r in self.base_loci if r[:5] not in affected]+self.loci(groups)
        feat=self.summarize(loci,aps)
        return feat,loci,obs,aps
    def restore(self,edited,manifest):
        """Apply exact original entries to an actually edited matrix then remeasure."""
        restored=dict(edited)
        for r in manifest:restored[(r['window_ordinal'],r['a'],r['b'])]=r['before']
        for key,val in restored.items():assert val==self.profiles[key[1:]][key[0]]
        return self.measure(restored)

def compare_features(a,b):
    errors={}
    for k in a:
        if k in ['type_counts','AP_all_counts','unknown_coarse']:
            assert a[k]==b[k],k
        elif isinstance(a[k],np.ndarray):
            if np.issubdtype(a[k].dtype,np.integer):assert np.array_equal(a[k],b[k]),k
            else:assert np.allclose(a[k],b[k],rtol=1e-12,atol=1e-10),(k,float(abs(a[k]-b[k]).max(initial=0)))
            errors[k]=float(abs(a[k]-b[k]).max(initial=0))
        else:assert a[k]==b[k],k
    return errors

def load_graph(ds,r):
    g=load(RUN/'cache'/r.patient_id/'graph.pkl');g.ds=ds;g.kernel=APKernal();return g
