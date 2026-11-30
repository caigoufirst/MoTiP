"""Training-only representation dictionaries and variable column schemas."""
from runtime import *
from modules import np,correlation,fit_modules,module_features,spatial_null,ward
from roles import learn_roles,assign_roles,nearest
from sklearn.metrics import silhouette_score

class Store:
    def __init__(self,patients):
        self.patients=list(patients);self.raw=[]
        manifest=read(ROOT/'features/raw_measurement_manifest.json')
        assert manifest['status']=='complete' and manifest['patients']==self.patients
        for p in patients:self.raw.append(undump(ROOT/'features/patients'/p/'raw.pkl'))
        assert [r['patient'] for r in self.raw]==self.patients
        self.static={}
        for block in ['CTRL','H','G','G_C','G_P']:
            example=self.raw[0]['blocks'][block]
            assert all(r['blocks'][block]['keys']==example['keys'] for r in self.raw)
            self.static[block]=dict(values=np.array([r['blocks'][block]['values'] for r in self.raw]),keys=example['keys'],indicator=example['indicator'])
        self.mem0corr=np.array([correlation(r['composition'],r['W_edges']) for r in self.raw])
        self.mem0frac=np.array([np.average(r['composition'],weights=r['window_area_um2'],axis=0) for r in self.raw])
        self.version=sha(ROOT/'features/raw_measurement_manifest.json')+':'+':'.join(sha(ROOT/'source'/p) for p in ['modules.py','roles.py','representations.py','null_kernel.cpp','null_kernel.so'])
        self.cache={}

    def scope(self,tr):return scope_key(tr,None,self.version)

    def get(self,tr,block):
        if block in self.static:return self.static[block]
        scope=self.scope(tr)
        if block=='HET' or block=='ECOTYPE':
            self.module(tr,'ROLE_MT');data=self.cache[scope,'ROLE_MT']
            if block=='HET':return data['HET']
            return self.ecotype(tr,data,scope)
        if block.startswith('MEM0_NULL'):
            # e.g. MEM0_NULL01_R/D/SPACE
            prefix,kind=block.rsplit('_',1)
        elif block.startswith('ROLE_'):
            prefix,kind=block.rsplit('_',1)
        else:prefix,kind=block.rsplit('_',1)
        self.module(tr,prefix)
        return self.cache[scope,prefix]['blocks'][kind]

    def module(self,tr,mode):
        tr=np.asarray(tr,int);scope=self.scope(tr);key=scope,mode
        if key in self.cache:return
        out=ROOT/'representations'/scope/mode;path=out/'features.pkl'
        if path.exists():
            value=undump(path);assert np.array_equal(value['training_rows'],tr) and value['version']==self.version
            self.cache[key]=value;return
        started=time.monotonic();p_all=[];edges=[];nullstats=[];role_dictionary=None;role_labels=[]
        if mode.startswith('ROLE_'):
            branch=mode.removeprefix('ROLE_')
            rolepath=out/'roles.pkl'
            if rolepath.exists():role_dictionary=undump(rolepath);assert np.array_equal(role_dictionary['training_rows'],tr)
            else:
                role_dictionary=learn_roles(self.raw,tr,branch,scope);dump(rolepath,role_dictionary)
            for raw in self.raw:
                p,leafkeys,labels=assign_roles(raw,role_dictionary);p_all.append(p);role_labels.append(labels);edges.append(raw['W_edges'])
            corr=np.array([correlation(p,w) for p,w in zip(p_all,edges)])
            fraction=np.array([np.average(p,weights=r['window_area_um2'],axis=0) for p,r in zip(p_all,self.raw)])
        else:
            assert mode=='MEM0' or mode in ['MEM0_NULL01','MEM0_NULL02','MEM0_NULL03']
            leafkeys=[f'S{s:02d}' for s in range(20)];p_all=[r['composition'] for r in self.raw];fraction=self.mem0frac
            if mode=='MEM0':edges=[r['W_edges'] for r in self.raw];corr=self.mem0corr
            else:
                base_seed=20261017+int(mode[-2:]);nullpath=out/'null_graphs.pkl'
                if nullpath.exists():v=undump(nullpath);edges=v['edges'];nullstats=v['statistics']
                else:
                    for raw in self.raw:
                        w,stat=spatial_null(raw['W_edges'],len(raw['composition']),scope,raw['patient'],base_seed);edges.append(w);nullstats.append(stat)
                    dump(nullpath,dict(edges=edges,statistics=nullstats,seed=base_seed,scope=scope))
                corr=np.array([correlation(p,w) for p,w in zip(p_all,edges)])
        dictionary=fit_modules(corr,fraction,tr,leafkeys,scope+':'+mode)
        dump(out/'modules.pkl',dictionary)
        blocks={k:[] for k in ['R','D','SPACE']};measurements=[]
        for r,p,w in zip(self.raw,p_all,edges):
            bb,mm=module_features(r,p,w,dictionary)
            for k in blocks:blocks[k].append(bb[k])
            measurements.append(mm)
        final={}
        for k,values in blocks.items():
            assert all(v['keys']==values[0]['keys'] for v in values)
            final[k]=dict(values=np.array([v['values'] for v in values]),keys=values[0]['keys'],indicator=values[0]['indicator'])
        result=dict(training_rows=tr,scope=scope,mode=mode,version=self.version,blocks=final,measurements=measurements,
            dictionary_path=str(out/'modules.pkl'),role_dictionary_path=str(out/'roles.pkl') if role_dictionary else None)
        if mode=='ROLE_MT':
            values=[];names=[];ind=[]
            for raw,p in zip(self.raw,p_all):
                row=[];names=[];ind=[];offset=0
                for s,model in enumerate(role_dictionary['models']):
                    k=model['k'];area=np.sum(p[:,offset:offset+k]*raw['window_area_um2'][:,None],axis=0);offset+=k
                    obs=int(np.sum(raw['observation_state']==s));present=area.sum()>0
                    if present and obs>=2:
                        fractions=area/area.sum();positive=fractions>0;entropy=float(-np.sum(fractions[positive]*np.log(fractions[positive])))
                    else:entropy=np.nan
                    wp=raw['composition'][:,s];ww=raw['window_area_um2']
                    std=float(np.sqrt(np.average((wp-np.average(wp,weights=ww))**2,weights=ww))) if present and len(wp)>=2 else np.nan
                    trace=raw['state_UNI32_covariance_trace'][s] if present and obs>=2 else np.nan
                    row.extend([trace,entropy,std,float(present),float(obs<2)])
                    names.extend([f'S{s:02d}:{key}' for key in ['UNI32_cov_trace','role_area_entropy','window_fraction_area_std','present','fewer_than_two_observations']]);ind.extend([False,False,False,True,True])
                values.append(row)
            result['HET']=dict(values=np.array(values),keys=names,indicator=np.array(ind))
        dump(path,result);write(out/'dictionary.json',dict(scope=scope,mode=mode,training_rows=tr,modules=dictionary,
            role_counts=[m['k'] for m in role_dictionary['models']] if role_dictionary else None,
            role_status=[dict(state=m['state'],k=m['k'],status=m['status'],candidates=[{k:v for k,v in c.items() if k!='centers'} for c in m['candidates']]) for m in role_dictionary['models']] if role_dictionary else None,
            null_statistics=nullstats,seconds=time.monotonic()-started,
            patient_OTHER_area_um2=[m['OTHER_area_um2'] for m in measurements],
            patient_tie_area_um2=[m['tie_area_um2'] for m in measurements],developmental_shared_tissue_representation=True))
        self.cache[key]=result

    def ecotype(self,tr,data,scope):
        key=scope,'ECOTYPE'
        if key in self.cache:return self.cache[key]
        path=ROOT/'representations'/scope/'ECOTYPE.pkl'
        if path.exists():result=undump(path);self.cache[key]=result;return result
        x=np.sqrt(np.array([v['R'] for v in data['measurements']]));tr=np.asarray(tr,int);candidates=[]
        for k in range(2,min(6,len(tr)-1)+1):
            lab=ward(x[tr],k)
            if lab is None:continue
            centers=np.array([x[tr][lab==i].mean(0) for i in range(k)])
            assigned=nearest(x,centers);support=np.bincount(assigned[tr],minlength=k)
            if len(np.unique(assigned[tr]))<2:continue
            sil=float(silhouette_score(x[tr],assigned[tr]));good=bool(support.min()>=max(10,int(np.ceil(.05*len(tr)))) and sil>=.05)
            candidates.append(dict(k=k,centers=centers,support=support,silhouette=sil,qualified=good))
        good=[c for c in candidates if c['qualified']]
        if good:
            best=max(v['silhouette'] for v in good);ch=min([v for v in good if v['silhouette']>=best-.001],key=lambda v:v['k']);centers=ch['centers'];k=ch['k']
        else:centers=x[tr].mean(0)[None,:];k=1
        assigned=nearest(x,centers);value=np.eye(k)[assigned]
        result=dict(values=value,keys=[f'E{i:02d}' for i in range(k)],indicator=np.ones(k,bool),
            training_rows=tr,centers=centers,candidates=candidates,assignment=assigned,k=k,scope=scope)
        dump(path,result);self.cache[key]=result;return result

    def prune(self):
        # Disk dictionaries are the durable source; bounded per-worker working set.
        self.cache.clear()
