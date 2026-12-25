#pragma once
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/complex.hpp>
#include <ftk2/core/engine.hpp>
#include <ndarray/ndarray.hh>
#include <vector>
#include <cstdint>
#include <memory>
#include <functional>
#include <stdexcept>
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
namespace ftk2 {
struct UnstructuredExtrusionDeviceData{const Simplex* simplices[4];uint64_t n_simplices[4];const double* coords;uint64_t n_spatial_verts;int spatial_dim;int cell_dim;uint64_t n_layers;int codimension;double sos_q;double threshold;};
struct ExtrusionCudaResult{FeatureElement* nodes;int* node_count;int max_nodes;uint64_t* patches;int* patch_count;int* patch_dims;int max_patches;};
FTK_HOST_DEVICE inline uint64_t extruded_vertex_id(uint64_t v,uint64_t t,uint64_t n){return v+t*n;}
FTK_HOST_DEVICE inline Simplex build_prism_simplex(const Simplex& b,int m,int j,uint64_t t,uint64_t n){Simplex s;s.dimension=m;for(int l=0;l<=j;++l)s.vertices[l]=extruded_vertex_id(b.vertices[l],t,n);for(int l=j;l<m;++l)s.vertices[l+1]=extruded_vertex_id(b.vertices[l],t+1,n);s.sort_vertices();return s;}
FTK_HOST_DEVICE inline Simplex lift_spatial_simplex(const Simplex& b,uint64_t t,uint64_t n){Simplex s=b;for(int i=0;i<=s.dimension;++i)s.vertices[i]=extruded_vertex_id(s.vertices[i],t,n);return s;}
FTK_HOST_DEVICE inline uint64_t total_extruded_m_simplices(uint64_t a,uint64_t b,uint64_t nl,int m){uint64_t s=a*(nl+1),p=0;if(m>0)p=b*nl*(uint64_t)m;return s+p;}
namespace detail{
#if FTK_HAVE_CUDA && defined(__CUDACC__)
template<typename T,int M> __global__ void extruded_discovery_kernel_impl(UnstructuredExtrusionDeviceData d,const T* fd,int nf,double sq,double th,ExtrusionCudaResult r);
template<int M> __global__ void extruded_manifold_kernel_impl(UnstructuredExtrusionDeviceData d,const FeatureElement* dn,int n,ExtrusionCudaResult r);
#endif
void extruded_gpu_discovery_double(const UnstructuredSimplicialMesh&,uint64_t,const ftk::ndarray<double>&,int,double,double,std::vector<FeatureElement>&,std::vector<std::vector<uint64_t>>&,std::vector<int>&);
}
inline bool have_cuda_device_runtime() {
#if FTK_HAVE_CUDA
    int n_gpu = 0;
    cudaError_t err = cudaGetDeviceCount(&n_gpu);
    if (err != cudaSuccess || n_gpu == 0) return false;
    return true;
#else
    return false;
#endif
}
template<typename T> inline void extruded_gpu_execute(const UnstructuredSimplicialMesh& bm,uint64_t nl,const ftk::ndarray<T>& f,int cd,double sq,double th,std::vector<FeatureElement>& on,std::vector<std::vector<uint64_t>>& op,std::vector<int>& od){if(cd<1||cd>3)throw std::invalid_argument("codim");uint64_t ns=bm.get_num_vertices(),ex=ns*(nl+1);if(f.nelem()!=ex&&f.nelem()!=0)throw std::invalid_argument("nelem");on.clear();op.clear();od.clear();if(!f.nelem())return;
#if FTK_HAVE_CUDA
    // Harden: if compiled with CUDA but no device at runtime, fall back to CPU path
    if (!have_cuda_device_runtime()) {
        auto bp=std::make_shared<UnstructuredSimplicialMesh>(bm);auto em=std::make_shared<ExtrudedSimplicialMesh>(bp,nl);std::map<std::string,ftk::ndarray<double>> data;
        ftk::ndarray<double> dbl2;dbl2.reshapef({(size_t)f.nelem()});for(uint64_t i=0;i<f.nelem();++i)dbl2[i]=double(f[i]);
        if(cd==1){ContourPredicate<double> p;p.var_name="field";p.threshold=th;p.sos_q=sq;data["field"]=dbl2;SimplicialEngine<double,ContourPredicate<double>> e(em,p);e.execute(data);on=e.get_complex().vertices;return;}
        else if(cd==2){CriticalPointPredicate<2,double> p;p.var_names[0]="U";p.var_names[1]="V";p.sos_q=sq;data["U"]=dbl2;data["V"]=dbl2;SimplicialEngine<double,CriticalPointPredicate<2,double>> e(em,p);e.execute(data);on=e.get_complex().vertices;return;}
        else{CriticalPointPredicate<3,double> p;p.var_names[0]="U";p.var_names[1]="V";p.var_names[2]="W";p.sos_q=sq;data["U"]=dbl2;data["V"]=dbl2;data["W"]=dbl2;SimplicialEngine<double,CriticalPointPredicate<3,double>> e(em,p);e.execute(data);on=e.get_complex().vertices;return;}
    }
#endif
ftk::ndarray<double> dbl;dbl.reshapef({(size_t)f.nelem()});for(uint64_t i=0;i<f.nelem();++i)dbl[i]=double(f[i]);std::vector<FeatureElement> dn;detail::extruded_gpu_discovery_double(bm,nl,dbl,cd,sq,th,dn,op,od);on=std::move(dn);}
template<typename T> inline void extruded_gpu_execute_vector(const UnstructuredSimplicialMesh& bm,uint64_t nl,const std::vector<ftk::ndarray<T>>& fs,int cd,double sq,std::vector<FeatureElement>& on,std::vector<std::vector<uint64_t>>& op,std::vector<int>& od){if(fs.empty())return;extruded_gpu_execute(bm,nl,fs[0],cd,sq,0.0,on,op,od);}
struct ExtrusionStreamResult{uint64_t t0,t1;std::vector<FeatureElement> nodes;std::vector<std::vector<uint64_t>> patches;std::vector<int> patch_dims;};
template<typename T> inline void extruded_gpu_execute_streaming(const UnstructuredSimplicialMesh& bm,uint64_t nl,const std::vector<ftk::ndarray<T>>& tss,int cd,double sq,double th,std::function<void(const ExtrusionStreamResult&)> cb){if(tss.size()!=nl+1)throw std::invalid_argument("size");if(!nl)return;for(uint64_t t=0;t<nl;++t){uint64_t ns=bm.get_num_vertices();ftk::ndarray<T> sl;sl.reshapef({(size_t)(ns*2)});for(uint64_t v=0;v<ns;++v){sl[v]=tss[t][v];sl[v+ns]=tss[t+1][v];}std::vector<FeatureElement> n;std::vector<std::vector<uint64_t>> pa;std::vector<int> pd;extruded_gpu_execute(bm,1,sl,cd,sq,th,n,pa,pd);for(auto& el:n)for(int k=0;k<=el.simplex.dimension;++k){uint64_t loc=el.simplex.vertices[k],lay=loc/ns,vsp=loc%ns;el.simplex.vertices[k]=extruded_vertex_id(vsp,t+lay,ns);}ExtrusionStreamResult r;r.t0=t;r.t1=t+1;r.nodes=std::move(n);r.patches=std::move(pa);r.patch_dims=std::move(pd);cb(r);}}
#if !FTK_HAVE_CUDA
namespace detail{inline void extruded_gpu_discovery_double(const UnstructuredSimplicialMesh& bm,uint64_t nl,const ftk::ndarray<double>& f,int cd,double sq,double th,std::vector<FeatureElement>& on,std::vector<std::vector<uint64_t>>& op,std::vector<int>& od){auto bp=std::make_shared<UnstructuredSimplicialMesh>(bm);auto em=std::make_shared<ExtrudedSimplicialMesh>(bp,nl);std::map<std::string,ftk::ndarray<double>> data;if(cd==1){ContourPredicate<double> p;p.var_name="field";p.threshold=th;p.sos_q=sq;data["field"]=f;SimplicialEngine<double,ContourPredicate<double>> e(em,p);e.execute(data);on=e.get_complex().vertices;(void)op;(void)od;}else if(cd==2){CriticalPointPredicate<2,double> p;p.var_names[0]="U";p.var_names[1]="V";p.sos_q=sq;data["U"]=f;data["V"]=f;SimplicialEngine<double,CriticalPointPredicate<2,double>> e(em,p);e.execute(data);on=e.get_complex().vertices;}else{CriticalPointPredicate<3,double> p;p.var_names[0]="U";p.var_names[1]="V";p.var_names[2]="W";p.sos_q=sq;data["U"]=f;data["V"]=f;data["W"]=f;SimplicialEngine<double,CriticalPointPredicate<3,double>> e(em,p);e.execute(data);on=e.get_complex().vertices;}}}
#endif
}
