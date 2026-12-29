// Deterministic local frontier on the original oriented faces.
// Reads little-endian uint32 V,T,3T indices, writes uint32 newRow->originalRow.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <tuple>
#include <vector>
using U = uint32_t;
int main(){
 static_assert(sizeof(U)==4);
 U V=0,T=0;
 std::cin.read(reinterpret_cast<char*>(&V),4);std::cin.read(reinterpret_cast<char*>(&T),4);
 if(!std::cin||!V||!T||T>10000000||V>10000000)return 2;
 std::vector<U> I(size_t(T)*3),deg(V),mark(T,std::numeric_limits<U>::max());
 std::cin.read(reinterpret_cast<char*>(I.data()),I.size()*4);if(!std::cin||std::cin.peek()!=EOF)return 3;
 std::vector<std::vector<U>> adj(V);std::vector<bool> used(T,false);
 for(U i=0;i<T;++i)for(U j=0;j<3;++j){
  U x=I[i*3+j];if(x>=V)return 4;
  bool rep=false;for(U k=0;k<j;++k)rep|=I[i*3+k]==x;
  if(!rep){adj[x].push_back(i);++deg[x];}
 }
 std::vector<U> cache;cache.reserve(17);std::vector<U> P;P.reserve(T);
 U cursor=0;
 for(U step=0;step<T;++step){
  U best=T;std::tuple<int,int64_t,int,int64_t> bestScore{-1,0,0,0};
  for(U v:cache)for(U f:adj[v]){
   if(used[f]||mark[f]==step)continue;
   mark[f]=step;int hits=0,recent=0;int64_t degree=0;
   for(U j=0;j<3;++j){
    U x=I[f*3+j];bool rep=false;for(U k=0;k<j;++k)rep|=I[f*3+k]==x;if(rep)continue;
    degree+=deg[x];auto it=std::find(cache.begin(),cache.end(),x);
    if(it!=cache.end()){++hits;recent+=int(16-(it-cache.begin()));}
   }
   auto score=std::tuple<int,int64_t,int,int64_t>{hits,-degree,recent,-int64_t(f)};
   if(best==T||score>bestScore){best=f;bestScore=score;}
  }
  if(best==T){while(cursor<T&&used[cursor])++cursor;if(cursor==T)return 5;best=cursor;}
  if(used[best])return 6;
  used[best]=true;P.push_back(best);
  for(U j=0;j<3;++j){
   U x=I[best*3+j];bool rep=false;for(U k=0;k<j;++k)rep|=I[best*3+k]==x;
   if(!rep){if(!deg[x])return 7;--deg[x];}
   auto it=std::find(cache.begin(),cache.end(),x);if(it!=cache.end())cache.erase(it);
   cache.insert(cache.begin(),x);if(cache.size()>16)cache.pop_back();
  }
 }
 if(P.size()!=T)return 8;
 std::cout.write(reinterpret_cast<const char*>(P.data()),P.size()*4);
 return std::cout?0:9;
}
