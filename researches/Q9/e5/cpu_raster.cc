// Original deterministic indexed-triangle diagnostic raster, orthographic z-buffer.
// Opaque diffuse/vertex/texture colors, fixed light; not a PBR implementation.
#include <cmath>
#include <algorithm>
#include <cstdint>
static float srgb(float x){x=std::min(1.f,std::max(0.f,x));return x<=.0031308f?12.92f*x:1.055f*std::pow(x,1.f/2.4f)-.055f;}
static float lin(float x){return x<=.04045f?x/12.92f:std::pow((x+.055f)/1.055f,2.4f);}
static double wrap(double u,int mode){if(mode==33071)return std::min(.99999999,std::max(0.,u)); if(mode==33648){u=std::fmod(u,2.);if(u<0)u+=2.;return std::min(.99999999,u<=1?u:2-u);}return u-std::floor(u);}
extern "C" void draw(int H,int W,const double*P,const double*N,const double*C,const double*uv,const int32_t*I,int nf,const uint8_t*tex,int tw,int th,int ws,int wt,const double*factor,int two,int unlit,int clay,const double*light,double*depth,uint8_t*rgb){
 for(int k=0;k<nf;k++){
  int i=I[3*k],j=I[3*k+1],l=I[3*k+2];auto p=P+3*i;auto q=P+3*j;auto r=P+3*l;
  double den=(q[0]-p[0])*(r[1]-p[1])-(r[0]-p[0])*(q[1]-p[1]);
  if(std::abs(den)<1e-12||(!two&&den>=0))continue;
  int x0=std::max(0,int(std::ceil(std::min({p[0],q[0],r[0]})-.5))),x1=std::min(W-1,int(std::floor(std::max({p[0],q[0],r[0]})-.5)));
  int y0=std::max(0,int(std::ceil(std::min({p[1],q[1],r[1]})-.5))),y1=std::min(H-1,int(std::floor(std::max({p[1],q[1],r[1]})-.5)));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double dx=x+.5-p[0],dy=y+.5-p[1],b=(dx*(r[1]-p[1])-dy*(r[0]-p[0]))/den,c=((q[0]-p[0])*dy-(q[1]-p[1])*dx)/den,a=1-b-c;
   if(a < -1e-10||b < -1e-10||c < -1e-10)continue;
   double z=a*p[2]+b*q[2]+c*r[2];int pix=y*W+x;if(z<=depth[pix])continue;
   depth[pix]=z;double n[3];for(int m=0;m<3;m++)n[m]=a*N[3*i+m]+b*N[3*j+m]+c*N[3*l+m];
   double len=std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);double nd= len>1e-12?(n[0]*light[0]+n[1]*light[1]+n[2]*light[2])/len:0.;
   if(two&&den>0)nd=-nd;
   float shade=(unlit&&!clay)?1.f:float(.43+.57*std::max(0.,nd));
   int at=0;if(tw&&th){double u=wrap(a*uv[2*i]+b*uv[2*j]+c*uv[2*l],ws),v=wrap(a*uv[2*i+1]+b*uv[2*j+1]+c*uv[2*l+1],wt);at=3*(std::min(th-1,int(v*th))*tw+std::min(tw-1,int(u*tw)));}
   for(int m=0;m<3;m++){
    float v=clay?.46f:float(factor[m]*(a*C[3*i+m]+b*C[3*j+m]+c*C[3*l+m]));
    if(!clay&&tw&&th)v*=lin(tex[at+m]/255.f);rgb[3*pix+m]=uint8_t(std::round(255*srgb(v*shade)));
   }
  }
 }
}
