// Original minimal geometric orthographic raster; view-facing triangles only.
// Projected xy pixels, z in mm, geometric face normals in camera axes.
#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void raster(int T,int S,const double* pts,const int32_t* inds,const double* normals,double* depth,int32_t* id,double* out){
  for(int k=0;k<T;++k){
    const int32_t* f=inds+3*k;
    const double *a=pts+3*f[0],*b=pts+3*f[1],*c=pts+3*f[2];
    const double ex=b[0]-a[0], ey=b[1]-a[1], fx=c[0]-a[0],fy=c[1]-a[1];
    const double D=ex*fy-ey*fx;
    if(D>=-1.e-12)continue;
    int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]})));
    int x1=std::min(S-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
    int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]})));
    int y1=std::min(S-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
      const double dx=x+0.5-a[0],dy=y+0.5-a[1];
      const double v=(dx*fy-dy*fx)/D,w=(ex*dy-ey*dx)/D,u=1-v-w;
      if(u<-1.e-9 || v<-1.e-9 || w<-1.e-9)continue;
      const double z=u*a[2]+v*b[2]+w*c[2]; const int ix=y*S+x;
      if(z<=depth[ix])continue;
      depth[ix]=z;id[ix]=k;
      for(int n=0;n<3;++n)out[3*ix+n]=normals[3*k+n];
    }
  }
}
// Independent display-only smooth normal and visible wire readback. Geometry/mask metric uses raster() above.
extern "C" void visual(int T,int S,const double* pts,const int32_t* inds,const double* vn,double* depth,int32_t* id,double* out,uint8_t* wire){
 for(int k=0;k<T;++k){
  const int32_t* f=inds+3*k;const double *a=pts+3*f[0],*b=pts+3*f[1],*c=pts+3*f[2];
  const double ex=b[0]-a[0],ey=b[1]-a[1],fx=c[0]-a[0],fy=c[1]-a[1],D=ex*fy-ey*fx;
  if(D>=-1.e-12)continue;
  const double alt0=std::abs(D)/std::max(1.e-12,std::hypot(c[0]-b[0],c[1]-b[1])),alt1=std::abs(D)/std::max(1.e-12,std::hypot(fx,fy)),alt2=std::abs(D)/std::max(1.e-12,std::hypot(ex,ey));
  int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]}))),x1=std::min(S-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
  int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]}))),y1=std::min(S-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
  for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
   const double dx=x+.5-a[0],dy=y+.5-a[1],v=(dx*fy-dy*fx)/D,w=(ex*dy-ey*dx)/D,u=1-v-w;
   if(u<-1.e-9||v<-1.e-9||w<-1.e-9)continue;
   double z=u*a[2]+v*b[2]+w*c[2];int ix=y*S+x;if(z<=depth[ix])continue;
   depth[ix]=z;id[ix]=k;wire[ix]=(std::min({u*alt0,v*alt1,w*alt2})<.65);
   for(int q=0;q<3;++q)out[3*ix+q]=u*vn[3*f[0]+q]+v*vn[3*f[1]+q]+w*vn[3*f[2]+q];
  }
 }
}
