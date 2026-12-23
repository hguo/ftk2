#include <ftk2/numeric/unstructured_gpu_extrusion.hpp>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <ftk2/core/sos.hpp>
#include <ftk2/core/zero_crossing.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <set>
#include <vector>
namespace ftk2{namespace detail{
// New kernel: one thread per extruded M-simplex from prebuilt list
template<typename T,int M> __global__ void extruded_discovery_list_kernel(const Simplex* list, uint64_t n, const T* fd, int nf, double sq, double th, ExtrusionCudaResult r, uint64_t n_spatial_verts){
  uint64_t tid=(uint64_t)blockIdx.x*(uint64_t)blockDim.x+(uint64_t)threadIdx.x;
  if(tid>=n) return;
  Simplex s = list[tid];
  uint64_t idx[4]={0}; for(int vi=0;vi<=M;++vi) idx[vi]=s.vertices[vi];
  bool inside=false; double lam[4]={0}; bool ok=false;
  if(M==1){ double v1[2][1]={{0}}; for(int vi=0;vi<2;++vi) v1[vi][0]=(nf==1)?(double)fd[idx[vi]]-th:(double)fd[(size_t)0*(size_t)(n_spatial_verts*( (n>0)? (fd?1:1):1))+(size_t)idx[vi]]; int s0=sos::sign(v1[0][0],idx[0],sq),s1=sos::sign(v1[1][0],idx[1],sq); inside=(s0!=s1); if(inside) ok=ZeroCrossingSolver<1,double>::solve(v1,lam);}
  else if(M==2){ double v2[3][2]={{0}}; for(int vi=0;vi<3;++vi) for(int c=0;c<2;++c) v2[vi][c]=(double)fd[idx[vi]]; inside=sos::origin_inside<2,double>::check(v2,idx,sq); if(inside) ok=ZeroCrossingSolver<2,double>::solve(v2,lam);}
  else if(M==3){ double v3[4][3]={{0}}; for(int vi=0;vi<4;++vi) for(int c=0;c<3;++c) v3[vi][c]=(double)fd[idx[vi]]; inside=sos::origin_inside<3,double>::check(v3,idx,sq); if(inside) ok=ZeroCrossingSolver<3,double>::solve(v3,lam);}
  if(!inside) return;
  if(!ok) for(int i=0;i<=M;++i) lam[i]=1.0/(M+1);
  int out=atomicAdd(r.node_count,1); if(out>=r.max_nodes) return;
  FeatureElement el; el.simplex=s; el.geometry_type=FeatureGeometryType::Point; for(int i=0;i<=M;++i) el.barycentric_coords[0][i]=(float)lam[i]; el.type=0; el.scalar=0.0f; for(int i=0;i<16;++i) el.attributes[i]=0.0f; r.nodes[out]=el;
}
template __global__ void extruded_discovery_list_kernel<double,1>(const Simplex*,uint64_t,const double*,int,double,double,ExtrusionCudaResult,uint64_t);
template __global__ void extruded_discovery_list_kernel<double,2>(const Simplex*,uint64_t,const double*,int,double,double,ExtrusionCudaResult,uint64_t);
template __global__ void extruded_discovery_list_kernel<double,3>(const Simplex*,uint64_t,const double*,int,double,double,ExtrusionCudaResult,uint64_t);
// Keep old kernels for manifold
template<typename T,int M> __global__ void extruded_discovery_kernel_impl(UnstructuredExtrusionDeviceData d,const T* fd,int nf,double sq,double th,ExtrusionCudaResult r){uint64_t tid=(uint64_t)blockIdx.x*(uint64_t)blockDim.x+(uint64_t)threadIdx.x;uint64_t nsm=(M>=0&&M<=d.cell_dim)?d.n_simplices[M]:0,nsm1=(M>0&&(M-1)<=d.cell_dim)?d.n_simplices[M-1]:0;uint64_t tot=total_extruded_m_simplices(nsm,nsm1,d.n_layers,M);if(tid>=tot)return;Simplex s;uint64_t sl=nsm*(d.n_layers+1);if(tid<sl){uint64_t si=tid%nsm,t=tid/nsm;s=lift_spatial_simplex(d.simplices[M][si],t,d.n_spatial_verts);}else{uint64_t rem=tid-sl,si=rem%nsm1,tmp=rem/nsm1,t=tmp/(uint64_t)M;int j=(int)(tmp%(uint64_t)M);s=build_prism_simplex(d.simplices[M-1][si],M,j,t,d.n_spatial_verts);}uint64_t idx[4]={0};for(int vi=0;vi<=M;++vi) idx[vi]=s.vertices[vi];bool inside=false;double lam[4]={0};bool ok=false;if(M==1){double v1[2][1]={{0}};for(int vi=0;vi<2;++vi) v1[vi][0]=(nf==1)?(double)fd[idx[vi]]-th:(double)fd[(size_t)0*(size_t)(d.n_spatial_verts*(d.n_layers+1))+(size_t)idx[vi]];int s0=sos::sign(v1[0][0],idx[0],sq),s1=sos::sign(v1[1][0],idx[1],sq);inside=(s0!=s1);if(inside) ok=ZeroCrossingSolver<1,double>::solve(v1,lam);}else if(M==2){double v2[3][2]={{0}};for(int vi=0;vi<3;++vi) for(int c=0;c<2;++c) v2[vi][c]=(nf==1)?(double)fd[idx[vi]]-(c==0?th:0.0):(double)fd[(size_t)c*(size_t)(d.n_spatial_verts*(d.n_layers+1))+(size_t)idx[vi]];inside=sos::origin_inside<2,double>::check(v2,idx,sq);if(inside) ok=ZeroCrossingSolver<2,double>::solve(v2,lam);}else if(M==3){double v3[4][3]={{0}};for(int vi=0;vi<4;++vi) for(int c=0;c<3;++c) v3[vi][c]=(nf==1)?(double)fd[idx[vi]]-(c==0?th:0.0):(double)fd[(size_t)c*(size_t)(d.n_spatial_verts*(d.n_layers+1))+(size_t)idx[vi]];inside=sos::origin_inside<3,double>::check(v3,idx,sq);if(inside) ok=ZeroCrossingSolver<3,double>::solve(v3,lam);}if(!inside)return;if(!ok)for(int i=0;i<=M;++i)lam[i]=1.0/(M+1);int out=atomicAdd(r.node_count,1);if(out>=r.max_nodes)return;FeatureElement el;el.simplex=s;el.geometry_type=FeatureGeometryType::Point;for(int i=0;i<=M;++i)el.barycentric_coords[0][i]=(float)lam[i];el.type=0;el.scalar=0.0f;for(int i=0;i<16;++i)el.attributes[i]=0.0f;r.nodes[out]=el;}
template __global__ void extruded_discovery_kernel_impl<double,1>(UnstructuredExtrusionDeviceData,const double*,int,double,double,ExtrusionCudaResult);
template __global__ void extruded_discovery_kernel_impl<double,2>(UnstructuredExtrusionDeviceData,const double*,int,double,double,ExtrusionCudaResult);
template __global__ void extruded_discovery_kernel_impl<double,3>(UnstructuredExtrusionDeviceData,const double*,int,double,double,ExtrusionCudaResult);
template<int M> __global__ void extruded_manifold_kernel_impl(UnstructuredExtrusionDeviceData d,const FeatureElement* dn,int nd,ExtrusionCudaResult r){uint64_t tid=(uint64_t)blockIdx.x*(uint64_t)blockDim.x+(uint64_t)threadIdx.x;int dsp=d.cell_dim,dtot=dsp+1,npr=dsp+1;uint64_t nsc=d.n_simplices[dsp],tot=nsc*d.n_layers*(uint64_t)npr;if(tid>=tot)return;uint64_t ci=tid%nsc,tmp=tid/nsc,t=tmp/(uint64_t)npr;int j=(int)(tmp%(uint64_t)npr);Simplex bc=d.simplices[dsp][ci];Simplex cell;cell.dimension=dtot;for(int l=0;l<=j;++l)cell.vertices[l]=extruded_vertex_id(bc.vertices[l],t,d.n_spatial_verts);for(int l=j;l<=dsp;++l)cell.vertices[l+1]=extruded_vertex_id(bc.vertices[l],t+1,d.n_spatial_verts);cell.sort_vertices();Simplex mf[32];int nm=0,n=dtot+1,rr=M+1,p[5]={0,1,2,3,4};for(int i=0;i<rr;++i)p[i]=i;while(p[0]<=n-rr){Simplex f;f.dimension=M;for(int i=0;i<rr;++i)f.vertices[i]=cell.vertices[p[i]];f.sort_vertices();bool ac=false;for(int di=0;di<nd;++di)if(dn[di].simplex==f){ac=true;break;}if(ac&&nm<32)mf[nm++]=f;int i=rr-1;while(i>=0&&p[i]==n-rr+i)i--;if(i<0)break;p[i]++;for(int j2=i+1;j2<rr;++j2)p[j2]=p[i]+j2-i;}if(nm<2)return;int k=dtot-M;for(int i=1;i<nm;++i){int out=atomicAdd(r.patch_count,1);if(out>=r.max_patches)return;r.patch_dims[out]=(k<=3?k:3);r.patches[(size_t)out*4+0]=mf[0].vertices[0];r.patches[(size_t)out*4+1]=mf[i].vertices[0];r.patches[(size_t)out*4+2]=0;r.patches[(size_t)out*4+3]=0;if(k>=2&&nm>=3&&i+1<nm)r.patches[(size_t)out*4+2]=mf[i+1].vertices[0];}}
template __global__ void extruded_manifold_kernel_impl<1>(UnstructuredExtrusionDeviceData,const FeatureElement*,int,ExtrusionCudaResult);
template __global__ void extruded_manifold_kernel_impl<2>(UnstructuredExtrusionDeviceData,const FeatureElement*,int,ExtrusionCudaResult);
template __global__ void extruded_manifold_kernel_impl<3>(UnstructuredExtrusionDeviceData,const FeatureElement*,int,ExtrusionCudaResult);
void extruded_gpu_discovery_double(const UnstructuredSimplicialMesh& bm,uint64_t nl,const ftk::ndarray<double>& f,int cd,double sq,double th,std::vector<FeatureElement>& on,std::vector<std::vector<uint64_t>>& op,std::vector<int>& od){
  on.clear();op.clear();od.clear();if(!f.nelem())return;
  int sdim=bm.get_spatial_dimension(),cdim=bm.get_total_dimension();
  uint64_t nsv=bm.get_num_vertices();
  // Build extruded mesh to enumerate M-simplices correctly (including diagonals)
  auto base_ptr = std::make_shared<UnstructuredSimplicialMesh>(bm);
  auto ext = std::make_shared<ExtrudedSimplicialMesh>(base_ptr, nl);
  int dtot = cdim+1;
  std::set<Simplex> uniq;
  // If nl==0, extruded is just base, use base iteration
  if(nl==0){
    base_ptr->iterate_simplices(cd, [&](const Simplex& s){ uniq.insert(s); });
  } else {
    ext->iterate_simplices(dtot, [&](const Simplex& cell){
      int n = cell.dimension+1;
      int r = cd+1;
      if(r>n) return;
      int p[5]={0,1,2,3,4};
      for(int i=0;i<r;++i) p[i]=i;
      while(p[0]<=n-r){
        Simplex face; face.dimension=cd;
        for(int i=0;i<r;++i) face.vertices[i]=cell.vertices[p[i]];
        face.sort_vertices();
        uniq.insert(face);
        int i=r-1; while(i>=0 && p[i]==n-r+i) i--;
        if(i<0) break;
        p[i]++; for(int j=i+1;j<r;++j) p[j]=p[i]+j-i;
      }
    });
    // Also need to ensure spatial simplices at top/bottom that are not faces of any cell are included.
    // For nl>0, all spatial M-simplices are faces of some cell, so covered. But add explicitly for safety
    // (e.g., when cdim==cd, spatial M may not be face of dtot cell if cd==cdim)
    ext->iterate_simplices(cd, [&](const Simplex& s){ uniq.insert(s); });
  }
  std::vector<Simplex> h_list(uniq.begin(), uniq.end());
  uint64_t totm = h_list.size();
  // Prepare device data for field
  Simplex* d_list=nullptr;
  if(totm) { cudaMalloc((void**)&d_list, totm*sizeof(Simplex)); cudaMemcpy(d_list, h_list.data(), totm*sizeof(Simplex), cudaMemcpyHostToDevice); }
  double *df=nullptr; cudaMalloc((void**)&df, f.nelem()*sizeof(double)); std::vector<double> hf(f.nelem()); for(uint64_t i=0;i<f.nelem();++i) hf[i]=f[i]; cudaMemcpy(df, hf.data(), hf.size()*sizeof(double), cudaMemcpyHostToDevice);
  // For manifold, still need base simplices
  std::vector<Simplex> hs[4]; uint64_t ns[4]={0,0,0,0};
  for(int k=0;k<=cdim&&k<4;++k){ std::vector<Simplex> tp; tp.reserve(1024); bm.iterate_simplices(k,[&](const Simplex& s){tp.push_back(s);}); hs[k]=std::move(tp); ns[k]=hs[k].size(); }
  Simplex* ds[4]={nullptr,nullptr,nullptr,nullptr};
  for(int k=0;k<=cdim&&k<4;++k) if(ns[k]){ cudaMalloc((void**)&ds[k], ns[k]*sizeof(Simplex)); cudaMemcpy(ds[k], hs[k].data(), ns[k]*sizeof(Simplex), cudaMemcpyHostToDevice); }
  double *dc=nullptr; std::vector<double> hc((size_t)nsv*3,0.0); for(uint64_t v=0;v<nsv;++v){ auto c=bm.get_vertex_coordinates(v); for(int d=0;d<sdim&&d<3;++d) hc[(size_t)v*3+d]=c[d]; } cudaMalloc((void**)&dc, hc.size()*sizeof(double)); cudaMemcpy(dc, hc.data(), hc.size()*sizeof(double), cudaMemcpyHostToDevice);
  UnstructuredExtrusionDeviceData dd; for(int k=0;k<4;++k){dd.simplices[k]=ds[k]; dd.n_simplices[k]=ns[k];} dd.coords=dc; dd.n_spatial_verts=nsv; dd.spatial_dim=sdim; dd.cell_dim=cdim; dd.n_layers=nl; dd.codimension=cd; dd.sos_q=sq; dd.threshold=th;
  uint64_t nsc=ns[cdim], totc=nsc*nl*(uint64_t)(cdim+1);
  int mxn=(int)std::min<uint64_t>(totm+1024,4000000), mxp=(int)std::min<uint64_t>(totc*2+1024,4000000); if(mxn<1024) mxn=1024; if(mxp<1024) mxp=1024;
  ExtrusionCudaResult dr; dr.max_nodes=mxn; dr.max_patches=mxp;
  FeatureElement *dn=nullptr; int *dnc=nullptr; uint64_t *dp=nullptr; int *dpc=nullptr,*dpd=nullptr;
  cudaMalloc((void**)&dn,(size_t)mxn*sizeof(FeatureElement)); cudaMalloc((void**)&dnc,sizeof(int)); cudaMalloc((void**)&dp,(size_t)mxp*4*sizeof(uint64_t)); cudaMalloc((void**)&dpc,sizeof(int)); cudaMalloc((void**)&dpd,(size_t)mxp*sizeof(int)); cudaMemset(dnc,0,sizeof(int)); cudaMemset(dpc,0,sizeof(int));
  dr.nodes=dn; dr.node_count=dnc; dr.patches=dp; dr.patch_count=dpc; dr.patch_dims=dpd;
  // Launch discovery list kernel
  if(totm){ uint64_t g=(totm+255)/256; if(!g) g=1; if(cd==1) extruded_discovery_list_kernel<double,1><<<g,256>>>(d_list, totm, df, 1, sq, th, dr, nsv); else if(cd==2) extruded_discovery_list_kernel<double,2><<<g,256>>>(d_list, totm, df, 1, sq, th, dr, nsv); else if(cd==3) extruded_discovery_list_kernel<double,3><<<g,256>>>(d_list, totm, df, 1, sq, th, dr, nsv); cudaDeviceSynchronize(); auto e=cudaGetLastError(); if(e!=cudaSuccess) std::cerr<<"[extruded_gpu] discovery failed: "<<cudaGetErrorString(e)<<std::endl; }
  int hn=0; cudaMemcpy(&hn,dnc,sizeof(int),cudaMemcpyDeviceToHost); if(hn>mxn) hn=mxn; on.resize(hn); if(hn) cudaMemcpy(on.data(), dn, (size_t)hn*sizeof(FeatureElement), cudaMemcpyDeviceToHost);
  if(hn&&totc){ uint64_t mg=(totc+255)/256; if(cd==1) extruded_manifold_kernel_impl<1><<<mg,256>>>(dd,dn,hn,dr); else if(cd==2) extruded_manifold_kernel_impl<2><<<mg,256>>>(dd,dn,hn,dr); else if(cd==3) extruded_manifold_kernel_impl<3><<<mg,256>>>(dd,dn,hn,dr); cudaDeviceSynchronize(); auto e=cudaGetLastError(); if(e!=cudaSuccess) std::cerr<<"[extruded_gpu] manifold failed: "<<cudaGetErrorString(e)<<std::endl; int hp=0; cudaMemcpy(&hp,dpc,sizeof(int),cudaMemcpyDeviceToHost); if(hp>mxp) hp=mxp; if(hp){ std::vector<uint64_t> hpa((size_t)hp*4); std::vector<int> hpd(hp); cudaMemcpy(hpa.data(), dp, (size_t)hp*4*sizeof(uint64_t), cudaMemcpyDeviceToHost); cudaMemcpy(hpd.data(), dpd, (size_t)hp*sizeof(int), cudaMemcpyDeviceToHost); op.reserve(hp); od.reserve(hp); for(int i=0;i<hp;++i){ int dim=hpd[i]; std::vector<uint64_t> pa; for(int k=0;k<=dim&&k<4;++k) if(hpa[(size_t)i*4+k]||k<2) pa.push_back(hpa[(size_t)i*4+k]); if(pa.size()>=2){ op.push_back(std::move(pa)); od.push_back(dim);} } } }
  if(d_list) cudaFree(d_list);
  for(int k=0;k<4;++k) if(ds[k]) cudaFree(ds[k]);
  cudaFree(dc); cudaFree(df); cudaFree(dn); cudaFree(dnc); cudaFree(dp); cudaFree(dpc); cudaFree(dpd);
}
}}
#endif
