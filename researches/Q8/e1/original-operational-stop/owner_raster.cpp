// Narrow first-hit-only evaluation of the existing orthographic source triangle
// raster convention (pixel centers, nearest +z, lower original index on equal
// depth). No new source geometry, material shading or hidden-depth rule.
// Derived independently from base/qa/render_views.py and prior-native-raster.cpp.
// Actual source parity with canonical raster will be checked before candidate.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
using std::min; using std::max;
extern "C" void owner_raster(int S,const double*P,const int32_t*F,int nt,const int32_t*group,double*depth,int32_t*hit,int32_t*ids){
 for(int k=0;k<nt;k++){
  const double* a=P+3*F[3*k]; const double* b=P+3*F[3*k+1]; const double* c=P+3*F[3*k+2];
  const double area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  if(std::abs(area)<=1e-12)continue; // canonical area condition
  int x0=max(0,int(std::ceil(min({a[0],b[0],c[0]})-.5))), x1=min(S-1,int(std::floor(max({a[0],b[0],c[0]})-.5)));
  int y0=max(0,int(std::ceil(min({a[1],b[1],c[1]})-.5))), y1=min(S-1,int(std::floor(max({a[1],b[1],c[1]})-.5)));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double px=x+.5,py=y+.5;
   double u=((c[0]-b[0])*(py-b[1])-(c[1]-b[1])*(px-b[0]))/area;
   double v=((a[0]-c[0])*(py-c[1])-(a[1]-c[1])*(px-c[0]))/area;
   double w=1-u-v;
   if(min({u,v,w})< -1e-9)continue;
   double z=u*a[2]+v*b[2]+w*c[2]; int j=y*S+x;
   if(z>depth[j]){depth[j]=z;hit[j]=k;ids[j]=group[k];}
  }
 }
}
