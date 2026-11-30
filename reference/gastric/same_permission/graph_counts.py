"""Six registered induced types only; all windows and new open groups included.

Production enumeration uses S19-centered wedges, followed by exact connected
window components. No original triangle list limits the enumeration.
"""
from core import *

class Graph:
    def __init__(self,patient):
        self.patient=patient;self.folder=RUN/'datasets/original_metadata'/patient
        self.parents=table(self.folder/'parents.parquet');self.pair=table(self.folder/'all_pair_decisions.parquet')
        self.pair=self.pair.sort_values(['window_ordinal','a','b']).reset_index(drop=True)
        self.states=dict(zip(self.parents.parent_id.astype(int),self.parents.state.astype(int)))
        self.window=table(self.folder/'windows.parquet') if (self.folder/'windows.parquet').exists() else None
        self.nodes=table(self.folder/'window_nodes.parquet') if (self.folder/'window_nodes.parquet').exists() else None
        self.arr=self.pair[['window_ordinal','a','b','relation_code']].to_numpy(np.int64,copy=True)
        assert not self.pair.duplicated(['window_ordinal','a','b']).any()
        self.profile=defaultdict(list);self.bywindow=defaultdict(dict)
        for index,(w,a,b,r) in enumerate(self.arr):
            self.profile[(int(a),int(b))].append(index);self.bywindow[int(w)][(int(a),int(b))]=int(r)
        self.base_hash=ah(self.arr);self.parent_hash=sha(self.folder/'parents.parquet')
        self.source=read(self.folder/'IDENTITY.json');self.area=float(self.source['total_area_mm2']);self.A=float(self.source['A'])
        if self.window is not None:
            self.coarse=set(self.window[self.window.is_coarse].window_ordinal.astype(int))
            self.xy={int(r.window_ordinal):(int(r.i),int(r.j)) for r in self.window.itertuples()}
            self.ordinal={v:k for k,v in self.xy.items()}
            self.window_nodes={int(w):list(map(int,d.parent_id)) for w,d in self.nodes.groupby('window_ordinal')}
    def p_edges(self):
        return {(int(a),int(b)) for w,a,b,r in self.arr if r==2 and self.states[int(a)]==self.states[int(b)]==2}
    def enumerate_window(self,w,relations=None):
        if w not in self.coarse:return {}
        rr=self.bywindow.get(w,{}) if relations is None else relations
        adjacency=defaultdict(dict)
        for (a,b),r in rr.items():
            if r:adjacency[a][b]=r;adjacency[b][a]=r
        groups={}
        for c in sorted(p for p in self.window_nodes.get(w,[]) if self.states[p]==19):
            ns=sorted(p for p in adjacency[c] if self.states[p]==2)
            for x,y in itertools.combinations(ns,2):
                ab=rr.get(tuple(sorted((x,y))),0)
                if ab not in [0,2]:continue
                legs=sorted([adjacency[c][x],adjacency[c][y]])
                suffix={(1,1):'CC',(1,2):'CP',(2,2):'PP'}[tuple(legs)]
                typ=({'CC':'PCC','CP':'PCP','PP':'PPP'}[suffix] if ab==2 else '0'+suffix)
                a,b,d=sorted((x,y,c));code=rr.get((a,b),0)+3*rr.get((a,d),0)+9*rr.get((b,d),0)
                groups[(a,b,d,code)]=typ
        return groups
    def observations(self):
        return {w:self.enumerate_window(w) for w in sorted(self.coarse)}
    def components(self,ws):
        pending=set(ws);ans=[]
        while pending:
            w=min(pending);pending.remove(w);todo=[w];part=[]
            while todo:
                u=todo.pop();part.append(u);i,j=self.xy[u]
                for xy in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                    v=self.ordinal.get(xy)
                    if v in pending:pending.remove(v);todo.append(v)
            ans.append(tuple(sorted(part)))
        return tuple(sorted(ans))
    def group(self,obs):
        groups=defaultdict(set);types={}
        for w,rr in obs.items():
            for key,typ in rr.items():groups[key].add(w);types[key]=typ
        return {key:(types[key],self.components(ws)) for key,ws in groups.items()}
    def counts(self,groups):
        n=Counter()
        for typ,cc in groups.values():n[typ]+=len(cc)
        return {k:int(n[k]) for k in TYPES}
    def factors(self,counts):
        p=len(self.p_edges());return dict(A=self.A,L=p/self.area,T=(counts['PCP']-counts['PCC'])/(1+sum(counts.values())),
            physical_S02_S02_P_pairs=p,total_area_mm2=self.area,**{'N_'+k:v for k,v in counts.items()})
    def update(self,obs,edge):
        changed={};a,b=edge
        for idx in self.profile[tuple(edge)]:
            w,aa,bb,r=map(int,self.arr[idx]);rr=dict(self.bywindow[w]);rr[(a,b)]=r
            changed[w]=self.enumerate_window(w,rr)
        updated=dict(obs);updated.update(changed)
        return updated,changed

