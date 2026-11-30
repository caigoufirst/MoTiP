#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>
// Degree-preserving double-edge swaps with an exact connectivity test.
extern "C" int connected_swaps(int64_t *edges, int64_t m, int64_t n,
                                uint64_t seed, int64_t *statistics) {
    std::mt19937_64 random(seed);
    std::vector<std::vector<int64_t>> adj(n);
    std::vector<int64_t> seen(n,0),queue(n);
    std::vector<bool> changed(m,false);
    for(int64_t e=0;e<m;e++) {
        auto a=edges[2*e],b=edges[2*e+1];
        if(a<0||b<0||a>=n||b>=n||a==b) return -1;
        adj[a].push_back(b);adj[b].push_back(a);
    }
    auto has=[&](int64_t a,int64_t b) {return std::find(adj[a].begin(),adj[a].end(),b)!=adj[a].end();};
    auto erase=[&](int64_t a,int64_t b) {
        auto it=std::find(adj[a].begin(),adj[a].end(),b);
        if(it==adj[a].end()) return false;
        *it=adj[a].back();adj[a].pop_back();return true;
    };
    auto remove=[&](int64_t a,int64_t b) {return erase(a,b)&&erase(b,a);};
    auto add=[&](int64_t a,int64_t b) {adj[a].push_back(b);adj[b].push_back(a);};
    int64_t success=0,attempts=0;
    if(m>=2) {
        std::uniform_int_distribution<int64_t> first(0,m-1),second(0,m-2),flip(0,1);
        while(success<10*m&&attempts<100*m) {
            attempts++;
            auto i=first(random),j=second(random);if(j>=i) j++;
            auto a=edges[2*i],b=edges[2*i+1],c=edges[2*j],d=edges[2*j+1];
            if(flip(random)) std::swap(c,d);
            if(a==c||a==d||b==c||b==d||has(a,c)||has(b,d)) continue;
            if(!remove(a,b)||!remove(c,d)) return -2;
            add(a,c);add(b,d);
            // Any component separated by removing two edges contains a changed endpoint.
            int64_t head=0,tail=1;queue[0]=a;seen[a]=attempts;int needed=3;
            while(head<tail&&needed) {
                auto v=queue[head++];
                for(auto u:adj[v]) if(seen[u]!=attempts) {
                    seen[u]=attempts;queue[tail++]=u;
                    if(u==b||u==c||u==d) needed--;
                }
            }
            if(needed) {
                if(!remove(a,c)||!remove(b,d)) return -3;
                add(a,b);add(c,d);continue;
            }
            edges[2*i]=std::min(a,c);edges[2*i+1]=std::max(a,c);
            edges[2*j]=std::min(b,d);edges[2*j+1]=std::max(b,d);
            changed[i]=changed[j]=true;success++;
        }
    }
    statistics[0]=success;statistics[1]=attempts;
    statistics[2]=std::count(changed.begin(),changed.end(),true);
    return 0;
}
