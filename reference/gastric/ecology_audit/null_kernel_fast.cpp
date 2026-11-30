#include <algorithm>
#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>

// Exact dynamic spanning forest. All random draws and graph acceptances must
// reproduce the registered BFS implementation, including rejected swaps.
class Forest {
    struct Node {int child[2]={0,0},parent=0;bool reverse=false;};
    std::vector<Node> nodes;
    std::vector<int> stack;
    bool root(int x) {int p=nodes[x].parent;return !p||(nodes[p].child[0]!=x&&nodes[p].child[1]!=x);}
    void reverse(int x) {if(x){std::swap(nodes[x].child[0],nodes[x].child[1]);nodes[x].reverse=!nodes[x].reverse;}}
    void push(int x) {if(nodes[x].reverse){reverse(nodes[x].child[0]);reverse(nodes[x].child[1]);nodes[x].reverse=false;}}
    void rotate(int x) {
        int y=nodes[x].parent,z=nodes[y].parent,side=nodes[y].child[1]==x,b=nodes[x].child[side^1];
        if(!root(y))nodes[z].child[nodes[z].child[1]==y]=x;
        nodes[x].parent=z;nodes[x].child[side^1]=y;nodes[y].parent=x;nodes[y].child[side]=b;
        if(b)nodes[b].parent=y;
    }
    void splay(int x) {
        stack.clear();int u=x;stack.push_back(u);
        while(!root(u)){u=nodes[u].parent;stack.push_back(u);}
        for(auto it=stack.rbegin();it!=stack.rend();++it)push(*it);
        while(!root(x)) {
            int y=nodes[x].parent,z=nodes[y].parent;
            if(!root(y))rotate((nodes[y].child[1]==x)==(nodes[z].child[1]==y)?y:x);
            rotate(x);
        }
    }
    void access(int x) {
        int last=0;
        for(int y=x;y;y=nodes[y].parent) {
            splay(y);nodes[y].child[1]=last;if(last)nodes[last].parent=y;last=y;
        }
        splay(x);
    }
    void make_root(int x) {access(x);reverse(x);}
    int find_root(int x) {access(x);push(x);while(nodes[x].child[0]){x=nodes[x].child[0];push(x);}splay(x);return x;}
public:
    explicit Forest(int n):nodes(n+1) {stack.reserve(n+1);}
    bool try_link(int a,int b) {a++;b++;make_root(a);if(find_root(b)==a)return false;nodes[a].parent=b;return true;}
    bool cut(int a,int b) {a++;b++;make_root(a);access(b);if(nodes[b].child[0]!=a||nodes[a].child[1])return false;nodes[b].child[0]=0;nodes[a].parent=0;return true;}
};

extern "C" int connected_swaps(int64_t *edges,int64_t m,int64_t n,uint64_t seed,int64_t *statistics) {
    std::mt19937_64 random(seed);
    std::vector<std::vector<int64_t>> adj(n);
    std::vector<bool> changed(m,false);
    Forest forest(static_cast<int>(n));std::unordered_set<uint64_t> tree;tree.reserve(2*n+1);
    auto key=[](int64_t a,int64_t b) {if(a>b)std::swap(a,b);return (uint64_t(a)<<32)|uint64_t(b);};
    int64_t vertices=0;
    for(int64_t e=0;e<m;e++) {
        auto a=edges[2*e],b=edges[2*e+1];if(a<0||b<0||a>=n||b>=n||a==b)return -1;
        adj[a].push_back(b);adj[b].push_back(a);
        if(forest.try_link(a,b))tree.insert(key(a,b));
    }
    for(auto &neighbors:adj)vertices+=!neighbors.empty();
    const int64_t target=vertices-1;
    if(static_cast<int64_t>(tree.size())!=target)return -2;
    auto has=[&](int64_t a,int64_t b){return std::find(adj[a].begin(),adj[a].end(),b)!=adj[a].end();};
    auto erase=[&](int64_t a,int64_t b){auto it=std::find(adj[a].begin(),adj[a].end(),b);if(it==adj[a].end())return false;*it=adj[a].back();adj[a].pop_back();return true;};
    auto remove=[&](int64_t a,int64_t b){return erase(a,b)&&erase(b,a);};
    auto add=[&](int64_t a,int64_t b){adj[a].push_back(b);adj[b].push_back(a);};
    auto cut_tree=[&](int64_t a,int64_t b){auto it=tree.find(key(a,b));if(it!=tree.end()){if(!forest.cut(a,b))return false;tree.erase(it);}return true;};
    auto link_tree=[&](int64_t a,int64_t b){if(forest.try_link(a,b))tree.insert(key(a,b));};
    int64_t success=0,attempts=0;
    if(m>=2) {
        std::uniform_int_distribution<int64_t> first(0,m-1),second(0,m-2),flip(0,1);
        while(success<10*m&&attempts<100*m) {
            attempts++;auto i=first(random),j=second(random);if(j>=i)j++;
            auto a=edges[2*i],b=edges[2*i+1],c=edges[2*j],d=edges[2*j+1];if(flip(random))std::swap(c,d);
            if(a==c||a==d||b==c||b==d||has(a,c)||has(b,d))continue;
            if(!cut_tree(a,b)||!cut_tree(c,d)||!remove(a,b)||!remove(c,d))return -3;
            add(a,c);add(b,d);edges[2*i]=std::min(a,c);edges[2*i+1]=std::max(a,c);edges[2*j]=std::min(b,d);edges[2*j+1]=std::max(b,d);
            link_tree(a,c);link_tree(b,d);
            if(static_cast<int64_t>(tree.size())<target&&m>target) {
                // Cheap exact replacement search around the changed endpoints.
                for(auto u:{a,b,c,d}) {
                    for(auto v:adj[u]) {if(static_cast<int64_t>(tree.size())==target)break;link_tree(u,v);}
                    if(static_cast<int64_t>(tree.size())==target)break;
                }
                // A maximal forest of the actual graph decides connectivity exactly.
                for(int64_t e=0;e<m&&static_cast<int64_t>(tree.size())<target;e++) {
                    auto u=edges[2*e],v=edges[2*e+1];if(!tree.count(key(u,v)))link_tree(u,v);
                }
            }
            if(static_cast<int64_t>(tree.size())<target) {
                if(!cut_tree(a,c)||!cut_tree(b,d)||!remove(a,c)||!remove(b,d))return -4;
                add(a,b);add(c,d);edges[2*i]=std::min(a,b);edges[2*i+1]=std::max(a,b);edges[2*j]=std::min(c,d);edges[2*j+1]=std::max(c,d);
                link_tree(a,b);link_tree(c,d);
                if(static_cast<int64_t>(tree.size())!=target)return -5;
                continue;
            }
            changed[i]=changed[j]=true;success++;
        }
    }
    statistics[0]=success;statistics[1]=attempts;statistics[2]=std::count(changed.begin(),changed.end(),true);return 0;
}
