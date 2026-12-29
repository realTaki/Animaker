// Continuous sampled ray clearance against actual named opaque native garment triangles.
// Exact orthographic 2D projected barycentric hit at each body triangle station (not discretized pixels).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using V=std::array<double,3>;
template<class T>std::vector<T>load(const std::string&f,size_t n){std::vector<T>a(n);std::ifstream z(f,std::ios::binary);z.read((char*)a.data(),n*sizeof(T));if(!z||z.peek()!=EOF)throw std::runtime_error(f);return a;}
template<class T>void save(const std::string&f,const std::vector<T>&a){std::ofstream z(f,std::ios::binary);z.write((char*)a.data(),a.size()*sizeof(T));if(!z)throw std::runtime_error(f);}
V sub(V a,V b){return{a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct T{V p,e,f;double det,lx,hx,ly,hy;};
T tri(V a,V b,V c){T t; t.p=a;t.e=sub(b,a);t.f=sub(c,a);t.det=t.e[0]*t.f[1]-t.e[1]*t.f[0];t.lx=std::min({a[0],b[0],c[0]});t.hx=std::max({a[0],b[0],c[0]});t.ly=std::min({a[1],b[1],c[1]});t.hy=std::max({a[1],b[1],c[1]});return t;}
bool intersect(T const&t,V p,double& z){if(std::abs(t.det)<1e-14||p[0]<t.lx-1e-10||p[0]>t.hx+1e-10||p[1]<t.ly-1e-10||p[1]>t.hy+1e-10)return false;double x=p[0]-t.p[0],y=p[1]-t.p[1],a=(x*t.f[1]-y*t.f[0])/t.det,b=(t.e[0]*y-t.e[1]*x)/t.det;if(a< -1e-9||b< -1e-9||a+b>1+1e-9)return false;z=t.p[2]+a*t.e[2]+b*t.f[2];return true;}
int main(int ac,char**av){if(ac!=2)return 1;std::string x=av[1];std::ifstream cf(x+"/config.txt");size_t M,N,C,S;int G;double margin;cf>>M>>N>>C>>S>>G>>margin;if(!cf||!M||!N||!C||!S||G<2||margin<=0)throw std::runtime_error("config");
 std::vector<V> axes(C*3),stations(S);for(V&v:axes)for(double&a:v)cf>>a;for(V&v:stations)for(double&a:v)cf>>a;if(!cf)throw std::runtime_error("axes");
 auto body=load<V>(x+"/bodytri.bin",M*3),gar=load<V>(x+"/gartri.bin",N*3);
 auto protect=load<uint8_t>(x+"/protected.bin",M);std::vector<double> minv(M,INFINITY);std::vector<uint16_t> passed(M,0);std::vector<uint32_t> per(C,0);std::vector<int32_t>witness(M*3,-1);
 uint64_t nrays=0,ntests=0;
 for(size_t ci=0;ci<C;ci++){auto A=&axes[ci*3];auto project=[&](V p)->V{return{dot(p,A[0]),dot(p,A[1]),dot(p,A[2])};};
  std::vector<T> tris(N);double lx=INFINITY,ly=INFINITY,hx=-INFINITY,hy=-INFINITY;
  for(size_t j=0;j<N;j++){auto t=tri(project(gar[3*j]),project(gar[3*j+1]),project(gar[3*j+2]));tris[j]=t;lx=std::min(lx,t.lx);ly=std::min(ly,t.ly);hx=std::max(hx,t.hx);hy=std::max(hy,t.hy);}
  lx-=1e-9;ly-=1e-9;hx+=1e-9;hy+=1e-9;double sx=G/(hx-lx),sy=G/(hy-ly);auto bx=[&](double a){return std::clamp((int)floor((a-lx)*sx),0,G-1);};auto by=[&](double a){return std::clamp((int)floor((a-ly)*sy),0,G-1);};
  std::vector<std::vector<uint32_t>> bins(G*G);
  for(size_t j=0;j<N;j++){auto&t=tris[j];for(int y=by(t.ly);y<=by(t.hy);y++)for(int z=bx(t.lx);z<=bx(t.hx);z++)bins[y*G+z].push_back(j);}
  for(size_t i=0;i<M;i++){if(protect[i]||passed[i]!=ci)continue;auto a=project(body[3*i]),b=project(body[3*i+1]),c=project(body[3*i+2]);bool ok=true;
   for(size_t s=0;s<S;s++){const V&w=stations[s];V p{w[0]*a[0]+w[1]*b[0]+w[2]*c[0],w[0]*a[1]+w[1]*b[1]+w[2]*c[1],w[0]*a[2]+w[1]*b[2]+w[2]*c[2]};double best=-INFINITY;int k=-1;nrays++;
    if(p[0]>=lx&&p[0]<=hx&&p[1]>=ly&&p[1]<=hy){auto&bb=bins[by(p[1])*G+bx(p[0])];ntests+=bb.size();for(uint32_t j:bb){double z;if(intersect(tris[j],p,z)&&z>best){best=z;k=j;}}}
    double clearance=best-p[2];if(clearance<minv[i]){minv[i]=clearance;witness[i*3]=ci;witness[i*3+1]=s;witness[i*3+2]=k;}if(!(clearance>=margin)){ok=false;break;}
   }if(ok){passed[i]++;per[ci]++;}
  }
 }
 save(x+"/min-clearance.bin",minv);save(x+"/passed-direction-count.bin",passed);save(x+"/per-direction-survivors.bin",per);save(x+"/witness.bin",witness);
 std::cout<<"actual continuous body sample rays "<<nrays<<", exact projected garment candidate tests "<<ntests<<"\n";
}
