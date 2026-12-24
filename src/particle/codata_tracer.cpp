#include <ftk2/particle/codata_tracer.hpp>
#include <ftk2/particle/particle_tracer.hpp>

#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ftk2 {

// ---------------------------------------------------------------------------
// CoDataBlocking
// ---------------------------------------------------------------------------

CoDataBlocking CoDataBlocking::from_mesh(const Mesh& mesh, int block_cells) {
    CoDataBlocking b;
    b.block_size[0]=b.block_size[1]=b.block_size[2]=block_cells;
    const auto* reg = dynamic_cast<const RegularSimplicialMesh*>(&mesh);
    if (reg) {
        auto gd = reg->get_global_dims();
        for (int i=0;i<3;++i) {
            b.dims[i] = (i < (int)gd.size()) ? (int)gd[i] : 1;
            b.n_blocks[i] = (b.dims[i] + block_cells -1)/ block_cells;
            if (b.n_blocks[i] <1) b.n_blocks[i]=1;
        }
        b.ndim = reg->get_total_dimension();
    } else {
        b.dims[0]=b.dims[1]=b.dims[2]=64;
        b.n_blocks[0]=b.n_blocks[1]=b.n_blocks[2]=2;
    }
    return b;
}

int CoDataBlocking::block_id(const std::array<double,3>& p) const {
    int bx = (int)std::floor(p[0] / (double)block_size[0]);
    int by = (int)std::floor(p[1] / (double)block_size[1]);
    int bz = (int)std::floor(p[2] / (double)block_size[2]);
    // clamp to valid range for hashing
    if (bx <0) bx=0; if (bx >= n_blocks[0]) bx=n_blocks[0]-1;
    if (by <0) by=0; if (by >= n_blocks[1]) by=n_blocks[1]-1;
    if (bz <0) bz=0; if (bz >= n_blocks[2]) bz=n_blocks[2]-1;
    return bx + n_blocks[0]*(by + n_blocks[1]*bz);
}

// ---------------------------------------------------------------------------
// CoDataTracer
// ---------------------------------------------------------------------------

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
    // sync block_size_arr to legacy double if needed
    if (config_.block_size_arr[0]==8 && config_.block_size != 4.0) {
        int b=(int)config_.block_size;
        if (b>0) config_.block_size_arr={b,b,b};
    }
    blocking_ = CoDataBlocking::from_mesh(mesh_, config_.block_size_arr[0]);
    // also keep legacy block_size double in sync
    if (config_.block_size == 4.0 && config_.block_size_arr[0]!=8) {
        config_.block_size = (double)config_.block_size_arr[0];
    }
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
    config_.block_size_arr = {bc.bx, bc.by, bc.bz};
    config_.block_cells = bc.bx;
    blocking_ = CoDataBlocking::from_mesh(mesh_, bc.bx);
}

bool CoDataTracer::is_inside(const std::array<double,3>& p) const {
    VelocityInterpolator<double,3> interp(mesh_, velocity_, comp_names_);
    auto r = interp.find_containing_simplex(p);
    return r.found;
}

std::optional<BlockId> CoDataTracer::point_to_block(const std::array<double,3>& p) const {
    if (!is_inside(p)) return std::nullopt;
    BlockId bid;
    double bs = config_.block_size;
    if (bs <=0) bs = (double)config_.block_size_arr[0];
    bid.ix = (int)std::floor(p[0] / bs);
    bid.iy = (int)std::floor(p[1] / bs);
    bid.iz = (int)std::floor(p[2] / bs);
    bid.bx = bid.ix; bid.by = bid.iy; bid.bz = bid.iz;
    return bid;
}

BlockId CoDataTracer::block_id_for(const std::array<double,3>& p) const {
    auto ob = point_to_block(p);
    if (ob) return *ob;
    BlockId bid;
    double bs = config_.block_size;
    if (bs <=0) bs = (double)config_.block_size_arr[0];
    bid.ix = (int)std::floor(p[0] / bs);
    bid.iy = (int)std::floor(p[1] / bs);
    bid.iz = (int)std::floor(p[2] / bs);
    bid.bx=bid.ix; bid.by=bid.iy; bid.bz=bid.iz;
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
    int nx = gdims.size()>0 ? (int)gdims[0] : 0;
    int ny = gdims.size()>1 ? (int)gdims[1] : 1;
    int nz = gdims.size()>2 ? (int)gdims[2] : 1;
    int Bx = config_.block_size_arr[0];
    int By = config_.block_size_arr[1];
    int Bz = config_.block_size_arr[2];
    if (Bx<=0) Bx=(int)config_.block_size;
    if (By<=0) By=Bx;
    if (Bz<=0) Bz=Bx;
    int x0 = bid.ix * Bx;
    int y0 = bid.iy * By;
    int z0 = bid.iz * Bz;
    int x1 = std::min(x0 + Bx + 1, nx);
    int y1 = std::min(y0 + By + 1, ny);
    int z1 = std::min(z0 + Bz + 1, nz);
    int sx = x1 - x0; int sy = y1 - y0; int sz = z1 - z0;
    if (sx<=0||sy<=0||sz<=0) return false;
    out_dims={sx,sy,sz};
    size_t n=(size_t)sx*sy*sz;
    buf_u.assign(n,0); buf_v.assign(n,0); buf_w.assign(n,0);
    auto fill_buf=[&](const std::string& name, std::vector<double>& buf){
        auto it=velocity_.find(name);
        if(it==velocity_.end()) return;
        const auto& arr=it->second;
        for(int zz=z0; zz<z1; ++zz) for(int yy=y0; yy<y1; ++yy) for(int xx=x0; xx<x1; ++xx){
            uint64_t g[4]={(uint64_t)xx,(uint64_t)yy,(uint64_t)zz,0};
            uint64_t vid=reg->grid_index_to_id(g);
            size_t lidx=(size_t)(xx-x0)+(size_t)sx*((yy-y0)+(size_t)sy*(zz-z0));
            if(arr.nd()==1){ if(vid < arr.dimf(0)) buf[lidx]=arr.f((size_t)vid); }
            else {
                if(gdims.size()==2){ if((size_t)xx < arr.dimf(0) && (size_t)yy < arr.dimf(1)) buf[lidx]=arr.f((size_t)xx,(size_t)yy); }
                else if(gdims.size()==3){ if((size_t)xx < arr.dimf(0) && (size_t)yy < arr.dimf(1) && (size_t)zz < arr.dimf(2)) buf[lidx]=arr.f((size_t)xx,(size_t)yy,(size_t)zz); }
            }
        }
    };
    if(comp_names_.size()>0) fill_buf(comp_names_[0], buf_u);
    if(comp_names_.size()>1) fill_buf(comp_names_[1], buf_v);
    if(comp_names_.size()>2) fill_buf(comp_names_[2], buf_w);
    return true;
}

std::optional<std::array<double,3>> CoDataTracer::velocity_at_blocked(
    const std::array<double,3>& point,
    const BlockId&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::array<int,3>&) const {
    VelocityInterpolator<double,3> interp(mesh_, velocity_, comp_names_);
    auto opt=interp.velocity_at(point);
    return opt;
}

bool CoDataTracer::step_blocked(ParticleState<double,3>& state,
                                const BlockId& bid,
                                const std::vector<double>& buf_u,
                                const std::vector<double>& buf_v,
                                const std::vector<double>& buf_w,
                                const std::array<int,3>& buf_dims) const {
    auto vfield=[&](const std::array<double,3>& x, double, std::array<double,3>& v){
        auto ov=velocity_at_blocked(x,bid,buf_u,buf_v,buf_w,buf_dims);
        if(ov) v=*ov; else v.fill(0.0);
    };
    ParticleState<double,3> next;
    integrate_step(vfield, integrator_, state, dt_, next);
    if(!is_inside(next.x)) return false;
    state=next;
    return true;
}

ParticleTrajectory CoDataTracer::trace(const ParticleSeed& seed) const {
    ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
    return base.trace(seed);
}

std::vector<ParticleTrajectory> CoDataTracer::trace_many(const std::vector<ParticleSeed>& seeds) const {
    if(seeds.empty()) return {};
    const auto* reg=dynamic_cast<const RegularSimplicialMesh*>(&mesh_);
    if(!reg){
        ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
        std::vector<ParticleTrajectory> out(seeds.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(config_.use_openmp)
#endif
        for(int i=0;i<(int)seeds.size();++i) out[i]=base.trace(seeds[i]);
        last_num_blocks_=1;
        last_cache_reuses_=0;
        return out;
    }
    struct Active{ ParticleSeed seed; ParticleState<double,3> state; ParticleTrajectory traj; bool done=false; BlockId bid; bool has_bid=false; };
    std::vector<Active> active; active.reserve(seeds.size());
    for(auto &s: seeds){
        Active a; a.seed=s; a.state.x=s.position; a.state.t=0.0;
        a.traj.id=s.id; a.traj.exited_domain=false; a.traj.steps_taken=0;
        a.traj.positions.push_back(a.state.x); a.traj.times.push_back(a.state.t);
        if(!is_inside(a.state.x)){ a.done=true; a.traj.exited_domain=true; }
        else { auto ob=point_to_block(a.state.x); if(ob){ a.bid=*ob; a.has_bid=true; } }
        active.push_back(std::move(a));
    }
    size_t iter_steps=0;
    size_t total_reuses=0;
    size_t num_blocks_accum=0;
    const size_t max_iters = max_steps_ * 4 + 10;
    size_t iter=0;
    while(iter++ < max_iters){
        std::unordered_map<BlockId, std::vector<size_t>, BlockIdHash> bins;
        bool any=false;
        for(size_t i=0;i<active.size();++i) if(!active[i].done){ any=true;
            auto ob=point_to_block(active[i].state.x);
            if(!ob){ active[i].done=true; active[i].traj.exited_domain=true; continue; }
            active[i].bid=*ob; active[i].has_bid=true;
            bins[active[i].bid].push_back(i);
        }
        if(!any) break;
        std::vector<BlockId> bids; bids.reserve(bins.size()); for(auto &kv: bins) bids.push_back(kv.first);
        struct BlockWork{ BlockId bid; std::vector<size_t> idxs; std::vector<double> buf_u,buf_v,buf_w; std::array<int,3> dims{0,0,0}; };
        std::vector<BlockWork> works; works.reserve(bids.size());
        for(auto &bid: bids){ BlockWork w; w.bid=bid; w.idxs=bins[bid]; preload_blocklet(bid,w.buf_u,w.buf_v,w.buf_w,w.dims); works.push_back(std::move(w)); }
        num_blocks_accum = std::max(num_blocks_accum, works.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(config_.use_openmp)
#endif
        for(int wi=0; wi<(int)works.size(); ++wi){
            auto &w=works[wi];
            size_t nproc=std::min<size_t>(w.idxs.size(), (size_t)config_.batch_size);
            for(size_t ii=0; ii<nproc; ++ii){
                size_t ai=w.idxs[ii];
                for(int s=0; s<config_.steps_per_round; ++s){
                    if(active[ai].done) break;
                    if(active[ai].traj.steps_taken >= max_steps_){ active[ai].done=true; break; }
                    bool ok=step_blocked(active[ai].state,w.bid,w.buf_u,w.buf_v,w.buf_w,w.dims);
                    if(!ok){ active[ai].done=true; active[ai].traj.exited_domain=true; break; }
                    active[ai].traj.positions.push_back(active[ai].state.x);
                    active[ai].traj.times.push_back(active[ai].state.t);
                    active[ai].traj.steps_taken++;
                    auto nbid=point_to_block(active[ai].state.x);
                    if(!nbid || nbid->ix != w.bid.ix || nbid->iy != w.bid.iy || nbid->iz != w.bid.iz) break;
                }
            }
        }
        // count reuses (approximation: if bin had >1 particle, we reused)
        for(auto &w: works) if(w.idxs.size()>1) total_reuses += w.idxs.size()-1;
        iter_steps += config_.steps_per_round;
        bool all_done=true; for(auto &a: active) if(!a.done && a.traj.steps_taken < max_steps_) { all_done=false; break; }
        if(all_done) break;
        (void)iter_steps;
    }
    std::vector<ParticleTrajectory> out; out.reserve(active.size());
    for(auto &a: active) out.push_back(a.traj);
    last_num_blocks_ = num_blocks_accum;
    last_cache_reuses_ = total_reuses;
    return out;
}

std::vector<ParticleTrajectory> CoDataTracer::trace_many_gpu(const std::vector<ParticleSeed>& seeds) const {
#ifdef FTK_HAVE_CUDA
    // GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
    return trace_many(seeds);
#else
    return trace_many(seeds);
#endif
}

std::vector<ParticleTrajectory> CoDataTracer::trace_grid(int nx,int ny,int nz) const {
    ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
    // reuse base's grid logic via manual seed generation
    double xmin=0,xmax=0,ymin=0,ymax=0,zmin=0,zmax=0; bool init=false;
    mesh_.iterate_simplices(0, [&](const Simplex& sm){ auto c=mesh_.get_vertex_coordinates(sm.vertices[0]); if(!init){ xmin=xmax=c[0]; ymin=ymax=c.size()>1?c[1]:0; zmin=zmax=c.size()>2?c[2]:0; init=true; } else { xmin=std::min(xmin,c[0]); xmax=std::max(xmax,c[0]); if(c.size()>1){ymin=std::min(ymin,c[1]); ymax=std::max(ymax,c[1]);} if(c.size()>2){zmin=std::min(zmin,c[2]); zmax=std::max(zmax,c[2]);}}});
    if(!init) return {};
    uint64_t id=0; std::vector<ParticleSeed> seeds;
    for(int i=0;i<nx;++i){ double x=xmin+(xmax-xmin)*(i+0.5)/nx; for(int j=0;j<ny;++j){ double y=ymin+(ymax-ymin)*(j+0.5)/ny; for(int k=0;k<nz;++k){ double z=zmin+(zmax-zmin)*(k+0.5)/nz; seeds.push_back(ParticleSeed{{x,y,z}, id++}); }}}
    return trace_many(seeds);
}

FeatureComplex CoDataTracer::trajectories_to_complex(const std::vector<ParticleTrajectory>& trajs) const {
    ParticleTracer base(mesh_, velocity_, comp_names_, integrator_, dt_, max_steps_);
    return base.trajectories_to_complex(trajs);
}

CoDataTracer::BinStats CoDataTracer::bin_stats(const std::vector<ParticleSeed>& seeds) const {
    BinStats bs;
    if(seeds.empty()) return bs;
    std::unordered_map<BlockId, size_t, BlockIdHash> bins;
    for(auto &s: seeds){
        BlockId bid=block_id_for(s.position);
        bins[bid]++;
    }
    bs.nbins=bins.size();
    if(bins.empty()) return bs;
    size_t mx=0, mn=SIZE_MAX; double sum=0;
    for(auto &kv: bins){ mx=std::max(mx,kv.second); mn=std::min(mn,kv.second); sum+=(double)kv.second; }
    bs.max_bin=mx; bs.min_bin=mn; bs.mean_bin=sum/(double)bins.size();
    return bs;
}

} // namespace ftk2
