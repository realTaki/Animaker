// Actual native geometry, orthographic visible receiver and one fixed directional-light
// hard depth map. Exact physical reference separately intersects actual source triangles at
// each receiver ray's continuous light-plane position. No data-driven bias fitting.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using V=std::array<double,3>;
using U=uint32_t;
template <class T> std::vector<T> load(const std::string& f,size_t n){std::vector<T>x(n);std::ifstream s(f,std::ios::binary);s.read((char*)x.data(),n*sizeof(T));if(!s||s.peek()!=EOF)throw std::runtime_error(f);return x;}
template <class T> void save(const std::string& f,const std::vector<T>& x){std::ofstream s(f,std::ios::binary);s.write((const char*)x.data(),x.size()*sizeof(T));if(!s)throw std::runtime_error(f);}
V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
V norm(V a){double z=sqrt(dot(a,a));if(z<1e-30)return {0,0,0};return {a[0]/z,a[1]/z,a[2]/z};}
struct Cam {V t,r,u,d;double span;int size; V proj(V p)const{p=sub(p,t);return {(dot(p,r)/span+.5)*size,(.5-dot(p,u)/span)*size,dot(p,d)};} };
struct Tri {V a,b,c;double det,lx,hx,ly,hy;};
Tri project(const V* p,const Cam& c){Tri t;t.a=c.proj(p[0]);t.b=c.proj(p[1]);t.c=c.proj(p[2]);V u=sub(t.b,t.a), v=sub(t.c,t.a);t.det=u[0]*v[1]-u[1]*v[0];t.lx=std::min({t.a[0],t.b[0],t.c[0]});t.hx=std::max({t.a[0],t.b[0],t.c[0]});t.ly=std::min({t.a[1],t.b[1],t.c[1]});t.hy=std::max({t.a[1],t.b[1],t.c[1]});return t;}
bool intersect(const Tri& t,double x,double y,double& z){
 if(std::abs(t.det)<1e-13||x<t.lx-1e-9||x>t.hx+1e-9||y<t.ly-1e-9||y>t.hy+1e-9)return false;
 const V u=sub(t.b,t.a),v=sub(t.c,t.a);double dx=x-t.a[0],dy=y-t.a[1];
 double b=(dx*v[1]-dy*v[0])/t.det,c=(u[0]*dy-u[1]*dx)/t.det;
 if(b<-1e-10||c<-1e-10||1-b-c<-1e-10)return false;
 z=t.a[2]+b*u[2]+c*v[2];return true;
}
struct Raster {std::vector<double> z;std::vector<int> face;std::vector<U> id;};
Raster raster(const std::vector<Tri>& tr,const std::vector<U>& own,const std::vector<uint8_t>& two,int S,bool caster){
 Raster r{std::vector<double>(S*S,-INFINITY),std::vector<int>(S*S,-1),std::vector<U>(S*S,0)};
 for(size_t i=0;i<tr.size();i++){
  const auto&t=tr[i];if(std::abs(t.det)<1e-13||(!caster&&!two[i]&&t.det>=0))continue;
  int x0=std::max(0,(int)ceil(t.lx-.5)),x1=std::min(S-1,(int)floor(t.hx-.5)),y0=std::max(0,(int)ceil(t.ly-.5)),y1=std::min(S-1,(int)floor(t.hy-.5));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double z;if(intersect(t,x+.5,y+.5,z)&&z>r.z[y*S+x]){r.z[y*S+x]=z;r.face[y*S+x]=i;r.id[y*S+x]=own[i];}
  }
 }return r;
}
int main(int argc,char** argv){
 if(argc!=2)return 1;std::string p=argv[1];std::ifstream cf(p+"/config.txt");U N,skin;Cam eye,light;
 cf>>N>>skin>>eye.size>>light.size>>eye.span>>light.span;
 for(V* v:{&eye.t,&eye.r,&eye.u,&eye.d,&light.t,&light.r,&light.u,&light.d})for(double& x:*v)cf>>x;
 if(!cf||!N||!skin||eye.size<2||light.size<2)throw std::runtime_error("config");
 auto P=load<V>(p+"/tri.bin",N*3);auto own=load<U>(p+"/owner.bin",N);auto two=load<uint8_t>(p+"/twosided.bin",N);
 std::vector<Tri> et(N),lt(N);std::vector<V> normals(N);
 for(U i=0;i<N;i++){et[i]=project(&P[i*3],eye);lt[i]=project(&P[i*3],light);normals[i]=norm(cross(sub(P[i*3+1],P[i*3]),sub(P[i*3+2],P[i*3])));}
 auto e=raster(et,own,two,eye.size,false),l=raster(lt,own,two,light.size,true);
 save(p+"/eye-depth.bin",e.z);save(p+"/eye-owner.bin",e.id);save(p+"/eye-faces.bin",e.face);save(p+"/light-depth.bin",l.z);save(p+"/light-owner.bin",l.id);
 // 2D broad-phase acceleration only. Direct reference depth evaluated continuously,
 // independently of raster light-map texels; true same source triangles, no sampling grid approximation.
 constexpr int B=96;double scale=(double)B/light.size;
 std::vector<std::vector<U>> bins(B*B);
 for(U i=0;i<N;i++){const auto&t=lt[i];if(t.hx<0||t.hy<0||t.lx>=light.size||t.ly>=light.size)continue;
  int xl=std::clamp((int)floor(t.lx*scale),0,B-1),xh=std::clamp((int)floor(t.hx*scale),0,B-1),yl=std::clamp((int)floor(t.ly*scale),0,B-1),yh=std::clamp((int)floor(t.hy*scale),0,B-1);
  for(int y=yl;y<=yh;y++)for(int x=xl;x<=xh;x++)bins[y*B+x].push_back(i);}
 // Per actual visible skin pixel:
 // {cameraX,Y, camera-depthToward, faceID, lightX,Y,z, light-normal x,y,z,
 // source ray highest other-facet z, actual owner, faceID, exact source candidate count,
 // sampled texel depth z and owner (same map for A/B)}.
 std::vector<double> out;out.reserve(eye.size*eye.size*16/4);
 size_t rays=0,tests=0,invalid=0;
 for(int y=0;y<eye.size;y++)for(int x=0;x<eye.size;x++){
  int k=y*eye.size+x,fi=e.face[k];if(e.id[k]!=skin||fi<0)continue;
  V v=eye.t;double vx=(x+.5-eye.size*.5)*eye.span/eye.size,vy=(eye.size*.5-y-.5)*eye.span/eye.size;
  for(int j=0;j<3;j++)v[j]+=vx*eye.r[j]+vy*eye.u[j]+e.z[k]*eye.d[j];
  V lp=light.proj(v),n=normals[fi];if(dot(n,eye.d)<0)for(double& c:n)c=-c;
  V nl={dot(n,light.r),dot(n,light.u),dot(n,light.d)};
  if(lp[0]<0||lp[1]<0||lp[0]>=light.size||lp[1]>=light.size){invalid++;continue;}
  int bx=std::clamp((int)floor(lp[0]*scale),0,B-1),by=std::clamp((int)floor(lp[1]*scale),0,B-1);
  const auto& candidates=bins[by*B+bx];double top=-INFINITY;int jj=-1;
  for(U id:candidates){if((int)id==fi)continue;double z;if(intersect(lt[id],lp[0],lp[1],z)&&z>top){top=z;jj=id;}}
  int sx=floor(lp[0]),sy=floor(lp[1]),lk=sy*light.size+sx;
  double row[]={double(x),double(y),e.z[k],double(fi),lp[0],lp[1],lp[2],nl[0],nl[1],nl[2],top,jj<0?0.:double(own[jj]),double(jj),double(candidates.size()),l.z[lk],double(l.id[lk])};
  out.insert(out.end(),row,row+16);rays++;tests+=candidates.size();
 }
 save(p+"/rays.bin",out);std::cout<<"triangles "<<N<<" visible skin rays "<<rays<<" invalid map "<<invalid<<" continuous candidate tests "<<tests<<"\n";
}
