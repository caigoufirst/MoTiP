from common import *
from original_numeric import canonical_lookup
ASSET=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923/inputs')
REFINE=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_area_refinement_v1_20260923/inputs')
def tri_numeric(key):
    ss,ee=key.split('|');s=[int(v[1:]) for v in ss.split('.')];e=[{'0':0,'C':1,'P':2}[v] for v in ee]
    return 2300000+int(canonical_lookup()[s[0]*400+s[1]*20+s[2],e[0]+3*e[1]+9*e[2]])
class Repository:
    def __init__(self, tissue=False):
        self.training_cases=frame(OUT/'actual_cases.tsv')
        self.cases=self.training_cases
        self.models=frame(RUN/'protocol/MODELS.tsv')
        self.models['slot']=25
        self.models['background']=self.models.model_identity.str.split('/').str[0]
        self.models['representation']=self.models.model_identity.str.split('/').str[1]
        self.ops=pd.DataFrame()
        self.co=frame(CFG['sources']['cohort']).sort_values('row_index').reset_index(drop=True)
        self.scopes=read(CFG['sources']['scopes'])['outer']
        self.m=load(CFG['sources']['original_measurements'])
        self.fam=frame(CFG['sources']['family_dictionary'])
        self.nf=len(self.fam)
        self.manifest=read(ASSET/'asset_manifest.json')
        self.roots=[tuple(x) for x in self.manifest['root_groups']];self.ng=len(self.roots)
        self.cg=self.fam.root_group_index.to_numpy(int)
        self.groupmat=csr_matrix((np.ones(self.nf),(np.arange(self.nf),self.cg)),shape=(self.nf,self.ng))
        self.lut={}
        for r in self.fam.itertuples():self.lut[(r.block,r.root_S,*sorted(json.loads(r.other_S_json)))]=r.feature_index
        self.rootmap={}
        for i,(v,s,r) in enumerate(self.roots):self.rootmap[(['contact_only','proximity_only','typed_union'].index(v)*3+['dyad','open_path','triangle'].index(s),int(r))]=i
        c23=read(RUN/'protocol/C02_C03_CONFIG.json')
        self.keys16=np.r_[self.m['fixed_keys'],np.array(c23['representation']['new_exact_keys'],np.uint64)]
        self.keys16=self.keys16.astype(np.uint64);self.keypos={int(k):i for i,k in enumerate(self.keys16)}
        self.bundles={}
        for r in self.models.itertuples():
            b=load(r.path);assert sha(r.path)==r.sha256
            assert np.array_equal(b['training_rows'],self.scopes[r.slot]['train'])
            self.bundles[(r.slot,r.background,r.representation)]=b
        self.origarea=np.load(track(ASSET/'area_counts.npy'),mmap_mode='r')
        self.origlocal={k:np.load(track(p),mmap_mode='r') for k,p in dict(coverage=REFINE/'area_local_coverage.npy',concentration=REFINE/'area_local_concentration.npy',valid=REFINE/'area_local_valid_fraction.npy',empty=ASSET/'root_empty.npy').items()}
    def original_features(self,pi):
        return dict(area=np.array(self.origarea[pi]),den=np.asarray(self.origarea[pi]@self.groupmat).ravel(),**{k:np.array(v[pi]) for k,v in self.origlocal.items()})
    def raw_ap(self,feat,pi,b):
        n=feat['AP_counts'][:16 if b['representation']=='EXT16' else 9].astype(float)
        keys=self.keys16[:len(n)];orders=(keys>>np.uint64(60)).astype(int)-4
        raw=np.r_[np.log1p(n/self.m['areas'][pi]),np.sqrt(div(n,feat['opportunities'][orders]))]
        st=b['state']
        if 'groups' in st:
            raw=raw[:18].tolist()
            gs=st['groups'];amount=[];allocation=[]
            for g in gs:
                counts=np.array([feat['type_counts'].get(tri_numeric(k),0) for k in g['keys']],float)
                total=counts.sum();A=np.log1p(total/self.m['areas'][pi]);p=counts/total if total>0 else g['pi']
                amount.append(A)
                if len(g['x_cols']):allocation.extend(A*((p-g['pi'])@g['H']))
            raw=np.r_[raw,amount,allocation]
        return np.asarray(raw,float)
    def transform(self,raw,b):
        st=b['state'];x=(np.asarray(raw)[...,st['keep']]-st['mean'])/st['scale']
        if len(st.get('zero_design_positions',[])):x[...,st['zero_design_positions']]=0.
        return x
    def rawcoef(self,b,n):
        out=np.zeros(n);st=b['state'];out[st['keep']]=b['beta']/st['scale']
        for z in st.get('zero_design_positions',[]):out[st['keep'][z]]=0
        return out
