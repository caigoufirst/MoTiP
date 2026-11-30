#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <limits>
using U=uint64_t;
struct Answer {U key; uint16_t area;};
struct Input {U key; uint16_t area; bool operator==(const Input&o)const{return key==o.key&&area==o.area;}};
struct Hash {size_t operator()(const Input&i)const{return i.key^(U(i.area)*0x9e3779b97f4a7c15ULL);}};
static std::unordered_map<Input,Answer,Hash> memo;
static std::unordered_map<U,uint16_t> decks;

static U pack(int n,const int*s,const uint8_t*r){
 U c=0,e=0;for(int i=0;i<n;i++)c=(c<<5)|s[i];
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)e=(e<<2)|r[i*n+j];
 return (U(n)<<60)|(c<<(n*(n-1)))|e;
}
static void search(int at,int n,const int*s,const uint8_t*r,const uint8_t*b,
 const int*sorted,int*order,unsigned used,U&best,uint16_t&best_area){
 if(at==n){
  U e=0;uint16_t a=0;
  for(int i=0;i<n;i++){a=a*3+b[order[i]];for(int j=i+1;j<n;j++)e=(e<<2)|r[order[i]*n+order[j]];}
  if(e<best||(e==best&&a<best_area)){best=e;best_area=a;}return;
 }
 for(int j=0;j<n;j++)if(!(used&(1u<<j))&&s[j]==sorted[at]){order[at]=j;search(at+1,n,s,r,b,sorted,order,used|(1u<<j),best,best_area);}
}
static Answer canon(int n,const int*s,const uint8_t*r,const uint8_t*b){
 U raw=pack(n,s,r);uint16_t ar=0;for(int i=0;i<n;i++)ar=ar*3+b[i];
 Input in{raw,ar};auto it=memo.find(in);if(it!=memo.end())return it->second;
 int sorted[6],order[6];std::copy(s,s+n,sorted);std::sort(sorted,sorted+n);
 U best=std::numeric_limits<U>::max(),c=0;uint16_t ba=65535;
 search(0,n,s,r,b,sorted,order,0,best,ba);
 for(int i=0;i<n;i++)c=(c<<5)|sorted[i];
 Answer ans{(U(n)<<60)|(c<<(n*(n-1)))|best,ba};
 if(memo.size()>1500000)memo.clear();memo.emplace(in,ans);return ans;
}
static int triple(int a,int b,int c,int x,int y,int z){
 int ss[3]={a,b,c},rr[9]={0,x,y,x,0,z,y,z,0},p[3]={0,1,2};int best=2147483647;
 do {int color=ss[p[0]]*400+ss[p[1]]*20+ss[p[2]];int edges=rr[p[0]*3+p[1]]*9+rr[p[0]*3+p[2]]*3+rr[p[1]*3+p[2]];best=std::min(best,color*27+edges);}while(std::next_permutation(p,p+3));
 return 2300000+best;
}
static uint16_t deck(int n,const int*s,const uint8_t*r,U key){
 auto it=decks.find(key);if(it!=decks.end())return it->second;
 int types[20],m=0;
 for(int a=0;a<n;a++)for(int b=a+1;b<n;b++)for(int c=b+1;c<n;c++){
  int x=r[a*n+b],y=r[a*n+c],z=r[b*n+c];
  if((x>0)+(y>0)+(z>0)>=2)types[m++]=triple(s[a],s[b],s[c],x,y,z);
 }
 std::sort(types,types+m);int distinct=std::unique(types,types+m)-types;uint16_t result=(m<<8)|distinct;
 if(decks.size()>1500000)decks.clear();decks[key]=result;return result;
}
extern "C" U canonical_graph(int n,const int*s,const uint8_t*r,const uint8_t*b,uint16_t*area){auto a=canon(n,s,r,b);*area=a.area;return a.key;}
extern "C" int numeric_triple(int a,int b,int c,int x,int y,int z){return triple(a,b,c,x,y,z);}
extern "C" int enumerate_graph(int n,const int*s,const uint8_t*r,const uint8_t*b,U*keys,U*masks,uint16_t*areas,uint16_t*metadata){
 int count=0;
 for(int k=4;k<=6;k++){
  if(n<k)continue;int ix[6]={0,1,2,3,4,5};
  while(true){
   int ss[6];uint8_t rr[36]={0},bb[6];U mask=0;unsigned seen=1;
   for(int i=0;i<k;i++){ss[i]=s[ix[i]];bb[i]=b[ix[i]];mask|=U(1)<<ix[i];for(int j=0;j<k;j++)rr[i*k+j]=r[ix[i]*n+ix[j]];}
   for(int pass=0;pass<k;pass++)for(int i=0;i<k;i++)if(seen&(1u<<i))for(int j=0;j<k;j++)if(rr[i*k+j])seen|=1u<<j;
   if(seen==((1u<<k)-1)){auto a=canon(k,ss,rr,bb);keys[count]=a.key;masks[count]=mask;areas[count]=a.area;metadata[count]=deck(k,ss,rr,a.key);count++;}
   int j=k-1;while(j>=0&&ix[j]==n-k+j)j--;if(j<0)break;ix[j]++;for(int l=j+1;l<k;l++)ix[l]=ix[l-1]+1;
  }
 }
 return count;
}
