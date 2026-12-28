#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void render(int N,int S,const float* xyz,const float* col,const float* norm,const float* uv,const int32_t* tag,const int32_t* tid,const int32_t* unlit,const float* tex,const int32_t* texspec,float* depth,uint8_t* rgb,int32_t* id){
 const auto srgb=[](float x){x=std::max(0.f,std::min(1.f,x));return x<=.0031308f?12.92f*x:1.055f*std::pow(x,1.f/2.4f)-.055f;};
 for(int k=0;k<N;k++){
  const float *p=xyz+9*k,*C=col+9*k,*G=norm+9*k,*U=uv+6*k;
  const float x0=p[0],y0=p[1],x1=p[3],y1=p[4],x2=p[6],y2=p[7];const float D=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);if(std::abs(D)<1e-8f)continue;
  const int a=std::max(0,(int)std::floor(std::min({x0,x1,x2}))),b=std::min(S-1,(int)std::ceil(std::max({x0,x1,x2}))),c=std::max(0,(int)std::floor(std::min({y0,y1,y2}))),d=std::min(S-1,(int)std::ceil(std::max({y0,y1,y2})));
  if(a>b||c>d)continue;
  for(int y=c;y<=d;y++)for(int x=a;x<=b;x++){
   float u=((y1-y2)*(x+.5f-x2)+(x2-x1)*(y+.5f-y2))/D,v=((y2-y0)*(x+.5f-x2)+(x0-x2)*(y+.5f-y2))/D,w=1-u-v;
   if(u<-1e-6f||v<-1e-6f||w<-1e-6f)continue;
   float z=u*p[2]+v*p[5]+w*p[8];const int q=y*S+x;if(z<=depth[q])continue;
   depth[q]=z;id[q]=tag[k];
   float color[3];for(int j=0;j<3;j++)color[j]=u*C[j]+v*C[3+j]+w*C[6+j];
   if(tid[k]>=0){
    const int32_t *T=texspec+3*tid[k];int W=T[1],H=T[2],off=T[0];
    float tx=u*U[0]+v*U[2]+w*U[4],ty=u*U[1]+v*U[3]+w*U[5];
    tx=std::min(1.f,std::max(0.f,tx));ty=std::min(1.f,std::max(0.f,ty));
    float fx=tx*(W-1),fy=ty*(H-1);int ix=(int)fx,iy=(int)fy,ix2=std::min(W-1,ix+1),iy2=std::min(H-1,iy+1);float ax=fx-ix,ay=fy-iy;
    for(int j=0;j<3;j++){float a=tex[off+3*(iy*W+ix)+j]*(1-ax)+tex[off+3*(iy*W+ix2)+j]*ax,b=tex[off+3*(iy2*W+ix)+j]*(1-ax)+tex[off+3*(iy2*W+ix2)+j]*ax;color[j]*=a*(1-ay)+b*ay;}
   }
   float light=1;
   if(!unlit[k]){float nx=u*G[0]+v*G[3]+w*G[6],ny=u*G[1]+v*G[4]+w*G[7],nz=u*G[2]+v*G[5]+w*G[8];float n=std::sqrt(nx*nx+ny*ny+nz*nz);light=.80f+.20f*std::max(0.f,(-.25f*nx+.35f*ny+.9027735f*nz)/std::max(n,1e-12f));}
   for(int j=0;j<3;j++)rgb[3*q+j]=uint8_t(std::lround(255*srgb(color[j]*light)));
  }
 }
}
