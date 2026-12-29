// Matched orthographic native triangle raster and continuous visibility.
// Inputs projected xy in pixel coordinates, z increasing toward camera.
// Normal is in camera coordinates (x right, y up, z near).
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <limits>
using std::min;using std::max;
static double len3(double x,double y,double z){return std::sqrt(x*x+y*y+z*z);}
static double cross2(double x,double y,double u,double v){return x*v-y*u;}
static uint8_t sh(double q,double ambient,double direct,double albedo){
 double v=albedo*(ambient+direct*max(0.,q));v=min(1.,max(0.,v));
 return uint8_t(std::lround(255*(v<=.0031308?12.92*v:1.055*std::pow(v,1./2.4)-.055)));
}
extern "C" void raster(int S,const double*P,const double*N,const double*FN,const int32_t*F,int nt,const int32_t*owner,const double*L,double ambient,double direct,double albedo,double wireWidth,double*depth,int32_t*ids,int32_t*face,uint8_t*smooth,uint8_t*flat,uint8_t*wire){
 for(int k=0;k<nt;k++){
  auto i=F[3*k],j=F[3*k+1],h=F[3*k+2];auto a=P+3*i,b=P+3*j,c=P+3*h;
  double ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],den=cross2(ux,uy,vx,vy);
  if(std::abs(den)<1e-14)continue;
  int x0=max(0,int(std::ceil(min({a[0],b[0],c[0]})-.5))),x1=min(S-1,int(std::floor(max({a[0],b[0],c[0]})-.5)));
  int y0=max(0,int(std::ceil(min({a[1],b[1],c[1]})-.5))),y1=min(S-1,int(std::floor(max({a[1],b[1],c[1]})-.5)));
  double nz=FN[3*k+2],sg=nz<0?-1.:1.;double nd=sg*(FN[3*k]*L[0]+FN[3*k+1]*L[1]+nz*L[2]);uint8_t col=sh(nd,ambient,direct,albedo);
  double area=std::abs(den),dA=area/std::hypot(b[0]-c[0],b[1]-c[1]),dB=area/std::hypot(vx,vy),dC=area/std::hypot(ux,uy);
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double px=x+.5-a[0],py=y+.5-a[1],wb=cross2(px,py,vx,vy)/den,wc=cross2(ux,uy,px,py)/den,wa=1-wb-wc;
   if(min({wa,wb,wc})< -1e-10)continue;double z=wa*a[2]+wb*b[2]+wc*c[2];int p=y*S+x;if(z<=depth[p])continue;
   depth[p]=z;ids[p]=owner[k];face[p]=k;flat[p]=col;
   double nx=wa*N[3*i]+wb*N[3*j]+wc*N[3*h],ny=wa*N[3*i+1]+wb*N[3*j+1]+wc*N[3*h+1],nnz=wa*N[3*i+2]+wb*N[3*j+2]+wc*N[3*h+2],l=len3(nx,ny,nnz);
   double v=l>1e-12?sg*(nx*L[0]+ny*L[1]+nnz*L[2])/l:nd;
   smooth[p]=sh(v,ambient,direct,albedo);wire[p]=min({wa*dA,wb*dB,wc*dC})<=wireWidth?35:col;
  }
 }
}
extern "C" void visibility(int S,const double*P,const int32_t*F,int nt,const double*Q,int nq,double tol,uint8_t*visible){
 const int n=32;std::vector<std::vector<int>> bins(n*n);
 auto b=[&](double x){return max(0,min(n-1,int(std::floor(x*n/S))));};
 for(int k=0;k<nt;k++){
  auto a=P+3*F[3*k],c=P+3*F[3*k+1],d=P+3*F[3*k+2];
  int x0=b(min({a[0],c[0],d[0]})),x1=b(max({a[0],c[0],d[0]})),y0=b(min({a[1],c[1],d[1]})),y1=b(max({a[1],c[1],d[1]}));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)bins[y*n+x].push_back(k);
 }
 for(int s=0;s<nq;s++){auto q=Q+3*s;double z=-std::numeric_limits<double>::infinity();
  if(q[0]<0||q[1]<0||q[0]>=S||q[1]>=S)continue;
  for(int k:bins[b(q[1])*n+b(q[0])]){
   auto a=P+3*F[3*k],c=P+3*F[3*k+1],d=P+3*F[3*k+2];
   double ux=c[0]-a[0],uy=c[1]-a[1],vx=d[0]-a[0],vy=d[1]-a[1],den=cross2(ux,uy,vx,vy);
   if(std::abs(den)<1e-14)continue;
   double x=q[0]-a[0],y=q[1]-a[1],wb=cross2(x,y,vx,vy)/den,wc=cross2(ux,uy,x,y)/den,wa=1-wb-wc;
   if(min({wa,wb,wc})>=-1e-9)z=max(z,wa*a[2]+wb*c[2]+wc*d[2]);
  }
  // At an exact silhouette edge projected degenerate triangles may not
  // contribute. Only an actual front surface witness qualifies.
  visible[s]=std::isfinite(z)&&q[2]>=z-tol;
 }
}
