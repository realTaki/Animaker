// Exact original Q8/e1 owner_raster.cpp pixel sample, barycentrics, depth,
// primitive ordering and double-sided convention. Only add explicit original
// per-view triangle IDs, an existing depth buffer, and lexicographic tie.
// Finite projections required by caller; no approximation or shader.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
using std::min; using std::max;
extern "C" void indexed_owner_raster(int S,const double*P,const int32_t*F,
 int nt,const int32_t*group,const int32_t*original_ids,double*depth,
 int32_t*hit,int32_t*ids,uint64_t*stats){
 for(int n=0;n<nt;n++){
  const int k=original_ids[n];
  const double* a=P+3*F[3*k]; const double* b=P+3*F[3*k+1]; const double* c=P+3*F[3*k+2];
  const double area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  if(std::abs(area)<=1e-12)continue;
  int x0=max(0,int(std::ceil(min({a[0],b[0],c[0]})-.5))), x1=min(S-1,int(std::floor(max({a[0],b[0],c[0]})-.5)));
  int y0=max(0,int(std::ceil(min({a[1],b[1],c[1]})-.5))), y1=min(S-1,int(std::floor(max({a[1],b[1],c[1]})-.5)));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double px=x+.5,py=y+.5;
   double u=((c[0]-b[0])*(py-b[1])-(c[1]-b[1])*(px-b[0]))/area;
   double v=((a[0]-c[0])*(py-c[1])-(a[1]-c[1])*(px-c[0]))/area;
   double w=1-u-v;
   if(min({u,v,w})< -1e-9)continue;
   double z=u*a[2]+v*b[2]+w*c[2]; int j=y*S+x;
   // Old full loop visited lower indices first. With the two partitions,
   // explicitly select that same first winner, including signed-zero depth bits.
   const bool tie=hit[j]>=0&&z==depth[j];
   const bool earlier=tie&&k<hit[j];
   if(tie)++stats[0];
   if(earlier)++stats[1];
   if(z>depth[j]||earlier){depth[j]=z;hit[j]=k;ids[j]=group[k];}
  }
 }
}
