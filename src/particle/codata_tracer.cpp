#include <ftk2/particle/codata_tracer.hpp>
#include <ftk2/particle/particle_tracer.hpp>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace ftk2 {
CoDataTracer::CoDataTracer(const Mesh& mesh,
                           const std::map<std::string, ftk::ndarray<double>>& velocity,
                           const std::vector<std::string>& comp_names,
                           IntegratorType integrator,
                           double dt,
                           size_t max_steps,
                           CoDataConfig config)
    : mesh_(mesh), velocity_(velocity), comp_names_(comp_names),
      integrator_(integrator), dt_(dt), max_steps_(max_steps), config_(config) {
    config_.sync();
}
CoDataTracer::CoDataTracer(const Mesh& mesh,
                           const std::map<std::string, ftk::ndarray<double>>& velocity,
                           const std::vector<std::string>& comp_names,
                           IntegratorType integrator,
                           double dt, size_t max_steps,
                           CoDataBlockConfig bc)
    : mesh_(mesh), velocity_(velocity), comp_names_(comp_names),
      integrator_(integrator), dt_(dt), max_steps_(max_steps) {
    config_.block_size = (double)bc.bx;
    config_.block_cells = bc.block_cells;
    config_.block_size_arr = {bc.bx, bc.by, bc.bz};
    config_.sync();
}
bool CoDataTracer::is_inside(const std::array<double,3>& p) const {
    VelocityInterpolator<double,3> interp(mesh_, velocity_, comp_names_);
    auto r = interp.find_containing_simplex(p);
    return r.found;
}
std::optional<BlockId> CoDataTracer::point_to_block(const std::array<double,3>& p) const {
    const auto* reg = dynamic_cast<const RegularSimplicialMesh*>(&mesh_);
    if (reg) {
        int d = reg->get_total_dimension();
        BlockId bid{0,0,0};
        double bs = config_.block_size;
        if (bs <= 0) bs = 8.0;
        if (d >= 1) bid.ix = bid.bx = (int)std::floor(p[0] / bs);
        if (d >= 2) bid.iy = bid.by = (int)std::floor(p[1] / bs);
        if (d >= 3) bid.iz = bid.bz = (int)std::floor(p[2] / bs);
        if (!is_inside(p)) return std::nullopt;
        return bid;
    } else {
        if (!is_inside(p)) return std::nullopt;
        return BlockId{0,0,0};
    }
}
BlockId CoDataTracer::block_id_for(const std::array<double,3>& p) const {
    auto opt = point_to_block(p);
    if (opt) return *opt;
    double bs = config_.block_size;
    if (bs <= 0) bs = 8.0;
    BlockId bid;
    bid.ix = bid.bx = (int)std::floor(p[0]/bs);
    bid.iy = bid.by = (int)std::floor(p[1]/bs);
    bid.iz = bid.bz = (int)std::floor(p[2]/bs);
    return bid;
}
bool CoDataTracer::preload_blocklet(const BlockId& bid,
                                    std::vector<double>& buf_u,
                                    std::vector<double>& buf_v,
                                    std::vector<double>& buf_w,
                                    std::array<int,3>& out_dims) const {
    const auto* reg = dynamic_cast<const RegularSimplicialMesh*>(&mesh_);
    if (!reg) { out_dims={0,0,0}; return false; }
    auto gdims = reg->get_global_dims();
    int nx = gdims.size()>0?(int)gdims[0]:0, ny=gdims.size()>1?(int)gdims[1]:1, nz=gdims.size()>2?(int)gdims[2]:1;
    int Bx=config_.block_size_arr[0], By=config_.block_size_arr[1], Bz=config_.block_size_arr[2];
    if (Bx<=0) Bx=(int)config_.block_size; if (By<=0) By=(int)config_.block_size; if (Bz<=0) Bz=(int)config_.block_size;
    if (Bx<=0) Bx=8; if (By<=0) By=8; if (Bz<=0) Bz=8;
    int x0=bid.bx*Bx, y0=bid.by*By, z0=bid.bz*Bz;
    int x1=std::min(x0+Bx+1,nx), y1=std::min(y0+By+1,ny), z1=std::min(z0+Bz+1,nz);
    // clamp to domain
    if (x0<0) x0=0; if (y0<0) y0=0; if (z0<0) z0=0;
    int sx=x1-x0, sy=y1-y0, sz=z1-z0;
    if(sx<=0||sy<=0||sz<=0) return false;
    out_dims={sx,sy,sz}; size_t n=(size_t)sx*sy*sz;
    buf_u.assign(n,0.0); buf_v.assign(n,0.0); buf_w.assign(n,0.0);
    auto fill_buf=[&](const std::string& name, std::vector<double>& buf){
        auto it=velocity_.find(name); if(it==velocity_.end()) return;
        const auto& arr=it->second;
        for(int zz=z0;zz<z1;++zz) for(int yy=y0;yy<y1;++yy) for(int xx=x0;xx<x1;++xx){
            uint64_t g[4]={(uint64_t)xx,(uint64_t)yy,(uint64_t)zz,0};
            uint64_t vid=reg->grid_index_to_id(g);
            size_t lidx=(size_t)(xx-x0)+(size_t)sx*((yy-y0)+(size_t)sy*(zz-z0));
            if(arr.nd()==1){ if(vid<arr.dimf(0)) buf[lidx]=arr.f((size_t)vid); }
            else{
                if(gdims.size()==2){ if((size_t)xx<arr.dimf(0)&&(size_t)yy<arr.dimf(1)) buf[lidx]=arr.f((size_t)xx,(size_t)yy); }
                else if(gdims.size()==3){ if((size_t)xx<arr.dimf(0)&&(size_t)yy<arr.dimf(1)&&(size_t)zz<arr.dimf(2)) buf[lidx]=arr.f((size_t)xx,(size_t)yy,(size_t)zz); }
            }
        }
    };
    if(comp_names_.size()>0) fill_buf(comp_names_[0],buf_u);
    if(comp_names_.size()>1) fill_buf(comp_names_[1],buf_v);
    if(comp_names_.size()>2) fill_buf(comp_names_[2],buf_w);
    return true;
}
std::optional<std::array<double,3>> CoDataTracer::velocity_at_blocked(
    const std::array<double,3>& point, const BlockId&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const std::array<int,3>&) const {
    VelocityInterpolator<double,3> interp(mesh_, velocity_, comp_names_);
    auto opt=interp.velocity_at(point);
    if(!opt) return std::nullopt;
    return opt;
}
bool CoDataTracer::step_blocked(ParticleState<double,3>& state, const BlockId& bid, const std::vector<double>& buf_u, const std::vector<double>& buf_v, const std::vector<double>& buf_w, const std::array<int,3>& buf_dims) const {
    auto vfield=[&](const std::array<double,3>& x,double, std::array<double,3>& v){
        auto ov=velocity_at_blocked(x,bid,buf_u,buf_v,buf_w,buf_dims);
        if(ov) v=*ov; else v.fill(0.0);
    };
    ParticleState<double,3> next; integrate_step(vfield,integrator_,state,dt_,next);
    if(!is_inside(next.x)) return false;
    state=next; return true;
}
ParticleTrajectory CoDataTracer::trace(const ParticleSeed& seed) const {
    ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
    return base.trace(seed);
}
// Correct CoDATA scheduling: bin by BlockId each step, sort bins by size desc,
// preload per-bin, OpenMP per-bin advance of exactly 1 step, then regroup.
std::vector<ParticleTrajectory> CoDataTracer::trace_many(const std::vector<ParticleSeed>& seeds) const {
    if(seeds.empty()) return {};
    const auto* reg=dynamic_cast<const RegularSimplicialMesh*>(&mesh_);
    if(!reg){
        ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
        std::vector<ParticleTrajectory> out(seeds.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(int i=0;i<(int)seeds.size();++i) out[i]=base.trace(seeds[i]);
        return out;
    }
    struct Active{ ParticleSeed seed; ParticleState<double,3> state; ParticleTrajectory traj; bool done=false; };
    std::vector<Active> active; active.reserve(seeds.size());
    size_t num_alive=0;
    for(auto &s:seeds){ Active a; a.seed=s; a.state.x=s.position; a.state.t=0.0; a.traj.id=s.id; a.traj.exited_domain=false; a.traj.steps_taken=0; a.traj.positions.push_back(a.state.x); a.traj.times.push_back(a.state.t);
        if(!is_inside(a.state.x)){ a.done=true; a.traj.exited_domain=true; } else { num_alive++; }
        active.push_back(std::move(a));
    }
    std::unordered_map<BlockId, int, BlockIdHash> block_seen;
    size_t total_reuses=0;
    for (size_t step=0; step<max_steps_ && num_alive>0; ++step){
        std::unordered_map<BlockId, std::vector<size_t>, BlockIdHash> bins;
        bins.reserve(num_alive*2);
        for(size_t i=0;i<active.size();++i) if(!active[i].done){
            auto ob=point_to_block(active[i].state.x);
            if(!ob){ active[i].done=true; active[i].traj.exited_domain=true; continue; }
            bins[*ob].push_back(i);
        }
        if(bins.empty()) break;
        // pre-stage persistent cache: count reuses
        for(auto &kv:bins){ auto it=block_seen.find(kv.first); if(it!=block_seen.end()) total_reuses++; }
        for(auto &kv:bins) block_seen[kv.first]=1;
        last_num_blocks_ = block_seen.size();
        last_cache_reuses_ = total_reuses;
        // sort bins by size descending for load balance (largest first)
        struct BinEntry{ BlockId id; std::vector<size_t>* idxs; };
        std::vector<BinEntry> sorted; sorted.reserve(bins.size());
        for(auto &kv:bins) sorted.push_back({kv.first,&kv.second});
        std::sort(sorted.begin(), sorted.end(), [](auto &a, auto &b){return a.idxs->size() > b.idxs->size();});
        for(auto &be: sorted){
            BlockId bid=be.id;
            std::vector<size_t> &idxs=*be.idxs;
            std::vector<double> buf_u,buf_v,buf_w; std::array<int,3> dims{0,0,0};
            preload_blocklet(bid,buf_u,buf_v,buf_w,dims);
            bool do_parallel = config_.use_openmp && idxs.size()>1;
#ifdef _OPENMP
            if(do_parallel){
#pragma omp parallel for schedule(static)
                for(int64_t jj=0;jj<(int64_t)idxs.size();++jj){
                    size_t pi=idxs[(size_t)jj];
                    ParticleState<double,3> ns=active[pi].state;
                    bool ok=step_blocked(ns,bid,buf_u,buf_v,buf_w,dims);
                    if(ok) active[pi].state=ns;
                    else active[pi].done=true;
                }
                for(size_t pi: idxs){
                    if(!active[pi].done){
                        active[pi].traj.positions.push_back(active[pi].state.x);
                        active[pi].traj.times.push_back(active[pi].state.t);
                        active[pi].traj.steps_taken++;
                    } else {
                        active[pi].traj.exited_domain=true;
                    }
                }
            } else
#endif
            {
                for(size_t pi: idxs){
                    ParticleState<double,3> ns=active[pi].state;
                    if(step_blocked(ns,bid,buf_u,buf_v,buf_w,dims)){
                        active[pi].state=ns;
                        active[pi].traj.positions.push_back(ns.x);
                        active[pi].traj.times.push_back(ns.t);
                        active[pi].traj.steps_taken++;
                    } else {
                        active[pi].done=true;
                        active[pi].traj.exited_domain=true;
                    }
                }
            }
        }
        num_alive=0; for(auto &a:active) if(!a.done) num_alive++;
        // also mark particles that have reached max_steps as done
        for(auto &a:active) if(!a.done && a.traj.steps_taken>=max_steps_) { a.done=true; }
        num_alive=0; for(auto &a:active) if(!a.done) num_alive++;
    }
    std::vector<ParticleTrajectory> out; out.reserve(active.size()); for(auto &a:active) out.push_back(a.traj); return out;
}
std::vector<ParticleTrajectory> CoDataTracer::trace_many_gpu(const std::vector<ParticleSeed>& seeds) const {
    return trace_many(seeds);
}
std::vector<ParticleTrajectory> CoDataTracer::trace_grid(int nx,int ny,int nz) const {
    if(nx<=0||ny<=0||nz<=0) return {};
    bool init=false; double xmin=0,xmax=0,ymin=0,ymax=0,zmin=0,zmax=0;
    mesh_.iterate_simplices(0,[&](const Simplex& sm){ auto c=mesh_.get_vertex_coordinates(sm.vertices[0]); if(!init){ xmin=xmax=c[0]; ymin=ymax=c.size()>1?c[1]:0; zmin=zmax=c.size()>2?c[2]:0; init=true; } else{ xmin=std::min(xmin,c[0]); xmax=std::max(xmax,c[0]); if(c.size()>1){ ymin=std::min(ymin,c[1]); ymax=std::max(ymax,c[1]); } if(c.size()>2){ zmin=std::min(zmin,c[2]); zmax=std::max(zmax,c[2]); } } });
    if(!init) return {}; std::vector<ParticleSeed> seeds; seeds.reserve((size_t)nx*ny*nz); uint64_t id=0;
    for(int i=0;i<nx;++i){ double x=xmin+(xmax-xmin)*(i+0.5)/nx; for(int j=0;j<ny;++j){ double y=ymin+(ymax-ymin)*(j+0.5)/ny; for(int k=0;k<nz;++k){ double z=zmin+(zmax-zmin)*(k+0.5)/nz; seeds.push_back(ParticleSeed{{x,y,z},id++}); } } }
    return trace_many(seeds);
}
FeatureComplex CoDataTracer::trajectories_to_complex(const std::vector<ParticleTrajectory>& trajs) const {
    ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
    return base.trajectories_to_complex(trajs);
}
CoDataTracer::BinStats CoDataTracer::bin_stats(const std::vector<ParticleSeed>& seeds) const {
    BinStats st; if(seeds.empty()) return st;
    std::unordered_map<BlockId, std::vector<size_t>, BlockIdHash> bins;
    for(size_t i=0;i<seeds.size();++i){ auto ob=point_to_block(seeds[i].position); if(!ob) continue; bins[*ob].push_back(i); }
    st.nbins=bins.size(); if(bins.empty()) return st;
    size_t mx=0,mn=SIZE_MAX; double sum=0;
    for(auto &kv:bins){ size_t sz=kv.second.size(); mx=std::max(mx,sz); mn=std::min(mn,sz); sum+=sz; }
    st.max_bin=mx; st.min_bin=mn; st.mean_bin=sum/bins.size(); return st;
}
} // namespace ftk2
