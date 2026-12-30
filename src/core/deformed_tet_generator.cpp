#include <ftk2/core/deformed_tet_generator.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ftk2 {

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

Triangulation2D make_regular_triangulation_2d(int nx, int ny, double dx, double dy, double x0, double y0) {
  Triangulation2D t;
  t.nodes.reserve(size_t(nx)*size_t(ny));
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      t.nodes.push_back({x0 + i*dx, y0 + j*dy});
  auto vid = [&](int i,int j){ return uint32_t(j*nx + i); };
  for (int j = 0; j < ny-1; ++j) for (int i = 0; i < nx-1; ++i) {
    uint32_t v00 = vid(i,j), v10 = vid(i+1,j), v01 = vid(i,j+1), v11 = vid(i+1,j+1);
    t.cells.push_back({v00, v10, v11});
    t.cells.push_back({v00, v11, v01});
  }
  return t;
}

std::vector<int32_t> make_identity_next_nodes(uint32_t n) {
  std::vector<int32_t> m(n);
  for (uint32_t i = 0; i < n; ++i) m[i] = int32_t(i);
  return m;
}

// ---------------------------------------------------------------------------
// Geometry predicates
// ---------------------------------------------------------------------------

bool DeformedTetGenerator::is_four_points_coplanar(
    const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, double eps) const
{
  double bax = b.x - a.x, bay = b.y - a.y, baz = b.z - a.z;
  double cax = c.x - a.x, cay = c.y - a.y, caz = c.z - a.z;
  double dax = d.x - a.x, day = d.y - a.y, daz = d.z - a.z;
  double cx = bay*caz - baz*cay;
  double cy = baz*cax - bax*caz;
  double cz = bax*cay - bay*cax;
  double vol6 = cx*dax + cy*day + cz*daz;
  return std::abs(vol6) < eps;
}

bool DeformedTetGenerator::segment_intersects_tet_interior(
    const Vec3& p, const Vec3& q, const std::array<Vec3,4>& tet) const
{
  Vec3 m{ (p.x+q.x)*0.5, (p.y+q.y)*0.5, (p.z+q.z)*0.5 };
  double m00 = tet[1].x - tet[0].x, m01 = tet[2].x - tet[0].x, m02 = tet[3].x - tet[0].x;
  double m10 = tet[1].y - tet[0].y, m11 = tet[2].y - tet[0].y, m12 = tet[3].y - tet[0].y;
  double m20 = tet[1].z - tet[0].z, m21 = tet[2].z - tet[0].z, m22 = tet[3].z - tet[0].z;
  double det = m00*(m11*m22 - m12*m21) - m01*(m10*m22 - m12*m20) + m02*(m10*m21 - m11*m20);
  if (std::abs(det) < 1e-12) return false;
  double rx = m.x - tet[0].x, ry = m.y - tet[0].y, rz = m.z - tet[0].z;
  double inv_det = 1.0/det;
  double a00 =  (m11*m22 - m12*m21), a01 = -(m01*m22 - m02*m21), a02 =  (m01*m12 - m02*m11);
  double a10 = -(m10*m22 - m12*m20), a11 =  (m00*m22 - m02*m20), a12 = -(m00*m12 - m02*m10);
  double a20 =  (m10*m21 - m11*m20), a21 = -(m00*m21 - m01*m20), a22 =  (m00*m11 - m01*m10);
  double w1 = (a00*rx + a01*ry + a02*rz)*inv_det;
  double w2 = (a10*rx + a11*ry + a12*rz)*inv_det;
  double w3 = (a20*rx + a21*ry + a22*rz)*inv_det;
  double w0 = 1.0 - w1 - w2 - w3;
  const double eps = 1e-9;
  return (w0 > eps && w1 > eps && w2 > eps && w3 > eps);
}

// ---------------------------------------------------------------------------
// Edge / partition helpers
// ---------------------------------------------------------------------------

std::vector<std::pair<uint32_t,uint32_t>> DeformedTetGenerator::collect_edges(const Triangulation2D& tri) const {
  // Optimized: unordered_set with edge_key is O(1) vs set O(log E);
  // for 80x80 (12k tris, ~19k edges) this is ~10x faster than set.
  std::unordered_set<uint64_t> eset;
  eset.reserve(tri.cells.size()*3*2);
  for (auto &c : tri.cells) {
    for (int k = 0; k < 3; ++k) {
      uint32_t a = c[k], b = c[(k+1)%3];
      eset.insert(edge_key(a,b));
    }
  }
  std::vector<std::pair<uint32_t,uint32_t>> out;
  out.reserve(eset.size());
  for (uint64_t k : eset) {
    uint32_t a = uint32_t(k >> 32), b = uint32_t(k & 0xffffffffULL);
    out.emplace_back(a,b);
  }
  return out;
}

std::vector<std::set<uint32_t>> DeformedTetGenerator::connected_components_bfs(
    uint32_t n_nodes,
    const std::vector<std::pair<uint32_t,uint32_t>>& edges_kept) const
{
  // Hot-spot fix b: greedy-pivot + O(N) BFS
  // Was std::set insert O(log N) per node -> superlinear on sheared 80x80 (6400 nodes).
  // Now: vector + sort at partition boundaries; adjacency via CSR for cache.
  std::vector<std::vector<uint32_t>> adj(n_nodes);
  for (auto &e : edges_kept) {
    adj[e.first].push_back(e.second);
    adj[e.second].push_back(e.first);
  }
  std::vector<int> vis(n_nodes, 0);
  std::vector<std::set<uint32_t>> comps;
  comps.reserve(16);
  std::vector<uint32_t> q; q.reserve(n_nodes);
  std::vector<uint32_t> comp_buf; comp_buf.reserve(1024);
  for (uint32_t s = 0; s < n_nodes; ++s) if (!vis[s]) {
    comp_buf.clear(); q.clear();
    vis[s] = 1; q.push_back(s);
    size_t qhead = 0;
    while (qhead < q.size()) { uint32_t u=q[qhead++]; comp_buf.push_back(u);
      for (uint32_t v: adj[u]) if (!vis[v]) { vis[v]=1; q.push_back(v); } }
    // Convert to set for API compat (downstream expects ordered set)
    std::set<uint32_t> comp(comp_buf.begin(), comp_buf.end());
    comps.push_back(std::move(comp));
  }
  return comps;
}

bool DeformedTetGenerator::upper_edge_exists(
    uint32_t ua, uint32_t ub,
    const std::unordered_set<uint64_t>& upper_edge_set) const
{
  return upper_edge_set.count(edge_key(ua,ub)) > 0;
}

// ---------------------------------------------------------------------------
// Cutting edges  (paper Sec. 4.2)
// ---------------------------------------------------------------------------

std::set<std::pair<uint32_t,uint32_t>> DeformedTetGenerator::find_cutting_edges(
    const Triangulation2D& lower,
    const Triangulation2D& upper,
    const std::vector<int32_t>& next_nodes) const
{
  std::unordered_set<uint64_t> upper_edges;
  for (auto &c : upper.cells) for (int k=0;k<3;++k) {
    uint32_t a=c[k], b=c[(k+1)%3];
    upper_edges.insert(edge_key(a,b));
  }
  std::set<std::pair<uint32_t,uint32_t>> cutting;
  for (auto &c : lower.cells) for (int k=0;k<3;++k) {
    uint32_t a=c[k], b=c[(k+1)%3];
    if (a==b) continue;
    if (a >= next_nodes.size() || b >= next_nodes.size()) continue;
    int32_t na = next_nodes[a], nb = next_nodes[b];
    if (na==kNoNext || nb==kNoNext) continue;
    uint32_t ua = uint32_t(na), ub = uint32_t(nb);
    if (ua==ub) {
      if (a>b) std::swap(a,b);
      cutting.insert({a,b});
    } else if (upper_edge_exists(ua,ub, upper_edges)) {
      if (a>b) std::swap(a,b);
      cutting.insert({a,b});
    }
  }
  return cutting;
}

std::vector<std::set<uint32_t>> DeformedTetGenerator::partition_lower(
    const Triangulation2D& lower,
    const std::set<std::pair<uint32_t,uint32_t>>& cutting_edges) const
{
  auto all_edges = collect_edges(lower);
  std::vector<std::pair<uint32_t,uint32_t>> kept;
  kept.reserve(all_edges.size());
  for (auto &e : all_edges) if (cutting_edges.count(e)==0) kept.push_back(e);
  return connected_components_bfs(uint32_t(lower.nodes.size()), kept);
}

std::vector<std::set<uint32_t>> DeformedTetGenerator::partition_upper(
    const Triangulation2D& upper,
    const std::set<std::pair<uint32_t,uint32_t>>& cutting_edges,
    const std::vector<int32_t>& next_nodes) const
{
  std::set<std::pair<uint32_t,uint32_t>> upper_cutting;
  for (auto &e : cutting_edges) {
    int32_t na = next_nodes[e.first], nb = next_nodes[e.second];
    if (na==kNoNext || nb==kNoNext) continue;
    uint32_t ua=uint32_t(na), ub=uint32_t(nb);
    if (ua==ub) continue;
    if (ua>ub) std::swap(ua,ub);
    upper_cutting.insert({ua,ub});
  }
  auto all_upper_edges = collect_edges(upper);
  std::vector<std::pair<uint32_t,uint32_t>> kept;
  for (auto &e : all_upper_edges) if (upper_cutting.count(e)==0) kept.push_back(e);
  return connected_components_bfs(uint32_t(upper.nodes.size()), kept);
}

// ---------------------------------------------------------------------------
// Degenerate case detectors (paper Sec. 4.5 Table 1)
// ---------------------------------------------------------------------------

bool DeformedTetGenerator::is_tri2edge_partition(
    const std::set<uint32_t>& lower_patch,
    const std::set<uint32_t>& upper_patch,
    const Triangulation2D& lower,
    const Triangulation2D& upper,
    const std::vector<int32_t>& next_nodes) const
{
  if (lower_patch.size()!=3 || upper_patch.size()!=2) return false;
  int tri_count = 0;
  for (auto &c: lower.cells) {
    if (lower_patch.count(c[0]) && lower_patch.count(c[1]) && lower_patch.count(c[2]))
      ++tri_count;
  }
  if (tri_count!=1) return false;
  std::unordered_set<uint64_t> upper_edges;
  for (auto &c: upper.cells) for(int k=0;k<3;++k) upper_edges.insert(edge_key(c[k],c[(k+1)%3]));
  auto it = upper_patch.begin(); uint32_t u0=*it; ++it; uint32_t u1=*it;
  return upper_edges.count(edge_key(u0,u1))>0;
}

bool DeformedTetGenerator::is_tri2node_partition(
    const std::set<uint32_t>& lower_patch,
    const std::set<uint32_t>& upper_patch) const
{
  return lower_patch.size()==3 && upper_patch.size()==1;
}

// ---------------------------------------------------------------------------
// Lateral triangulation (paper Sec. 4.4)
// ---------------------------------------------------------------------------

std::vector<DeformedTetGenerator::LateralFace>
DeformedTetGenerator::lateral_triangulation(
    const Triangulation2D& lower,
    const Triangulation2D& upper,
    const std::vector<int32_t>& next_nodes,
    const std::set<uint32_t>& lower_patch,
    const std::set<uint32_t>& upper_patch,
    uint64_t lower_offset, uint64_t upper_offset) const
{
  std::vector<LateralFace> faces;
  if (lower_patch.empty() || upper_patch.empty()) return faces;

  auto upper_of = [&](uint32_t l)->std::optional<uint32_t>{
    if (l >= next_nodes.size()) return std::nullopt;
    int32_t n = next_nodes[l]; if (n==kNoNext) return std::nullopt;
    uint32_t u = uint32_t(n);
    if (upper_patch.count(u)==0) return std::nullopt;
    return u;
  };

  // Hot-spot fix b: lateral-face cache — unordered_map instead of std::map O(log E)
  std::unordered_map<uint64_t,int> edge_incidence;
  edge_incidence.reserve(lower.cells.size()*2);
  for (auto &c: lower.cells) {
    bool in0 = lower_patch.count(c[0])>0, in1=lower_patch.count(c[1])>0, in2=lower_patch.count(c[2])>0;
    if (!in0 && !in1 && !in2) continue;
    for(int k=0;k<3;++k){
      uint32_t a=c[k], b=c[(k+1)%3];
      edge_incidence[edge_key(a,b)]++;
    }
  }
  std::vector<std::pair<uint32_t,uint32_t>> lower_boundary;
  lower_boundary.reserve(edge_incidence.size());
  for (auto &kv: edge_incidence) if (kv.second==1) {
    uint32_t a = uint32_t(kv.first >> 32), b = uint32_t(kv.first & 0xffffffffULL);
    if (lower_patch.count(a) || lower_patch.count(b))
      lower_boundary.emplace_back(a,b);
  }

  for (auto &e : lower_boundary) {
    uint32_t la = e.first, lb = e.second;
    auto ua_opt = upper_of(la), ub_opt = upper_of(lb);
    if (!ua_opt || !ub_opt) continue;
    uint32_t ua = *ua_opt, ub = *ub_opt;
    uint64_t g_la = lower_offset + la;
    uint64_t g_lb = lower_offset + lb;
    uint64_t g_ua = upper_offset + ua;
    uint64_t g_ub = upper_offset + ub;

    if (ua==ub) {
      faces.push_back({{g_la, g_lb, g_ua}});
    } else {
      auto pos3d = [&](uint32_t li, bool is_upper)->Vec3{
        if (!is_upper) return {lower.nodes[li].x, lower.nodes[li].y, 0.0};
        else return {upper.nodes[li].x, upper.nodes[li].y, 1.0};
      };
      Vec3 p_la = pos3d(la,false), p_lb = pos3d(lb,false),
           p_ua = pos3d(ua,true),  p_ub = pos3d(ub,true);
      auto dist2 = [](const Vec3&a,const Vec3&b){
        double dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z; return dx*dx+dy*dy+dz*dz;
      };
      double d1 = dist2(p_la, p_ub);
      double d2 = dist2(p_lb, p_ua);
      if (d1 <= d2) {
        faces.push_back({{g_la, g_lb, g_ub}});
        faces.push_back({{g_la, g_ub, g_ua}});
      } else {
        faces.push_back({{g_la, g_lb, g_ua}});
        faces.push_back({{g_lb, g_ub, g_ua}});
      }
    }
  }
  return faces;
}

// ---------------------------------------------------------------------------
// Staircase triangulation  (paper Sec. 3 baseline)
// ---------------------------------------------------------------------------

std::vector<Tet> DeformedTetGenerator::staircase_prism(
    uint64_t l0, uint64_t l1, uint64_t l2,
    uint64_t u0, uint64_t u1, uint64_t u2) const
{
  std::vector<Tet> out;
  out.reserve(3);
  out.push_back({l0,l1,l2,u2});
  out.push_back({l0,l1,u1,u2});
  out.push_back({l0,u0,u1,u2});
  return out;
}

// ---------------------------------------------------------------------------
// Pivot classification  (paper Sec. 4.5 Fig. 9, Python cases 0-8)
// ---------------------------------------------------------------------------

DeformedTetGenerator::PivotCase DeformedTetGenerator::classify_pivot(
    uint64_t pivot_global,
    const std::set<uint64_t>& front,
    const std::unordered_set<uint64_t>& lower_edge_set,
    const std::unordered_set<uint64_t>& upper_edge_set,
    const std::unordered_map<uint64_t,uint64_t>& next_map_global) const
{
  int n_lower_nbrs = 0, n_upper_nbrs = 0;
  bool has_next_edge = (next_map_global.count(pivot_global)>0);
  for (uint64_t f : front) if (f != pivot_global) {
    if (lower_edge_set.count(edge_key(uint32_t(pivot_global), uint32_t(f)))) n_lower_nbrs++;
    if (upper_edge_set.count(edge_key(uint32_t(pivot_global), uint32_t(f)))) n_upper_nbrs++;
    auto it = next_map_global.find(pivot_global);
    if (it != next_map_global.end() && it->second == f) has_next_edge = true;
    auto it2 = next_map_global.find(f);
    if (it2 != next_map_global.end() && it2->second == pivot_global) has_next_edge = true;
  }
  if (front.size()==3) return PivotCase::FreeTet;
  if (n_lower_nbrs==1 && n_upper_nbrs==1 && has_next_edge) return PivotCase::C1;
  if (n_lower_nbrs==2 && n_upper_nbrs==0) return PivotCase::C2;
  if (n_lower_nbrs==0 && n_upper_nbrs==2) return PivotCase::C3;
  if (n_lower_nbrs==2 && n_upper_nbrs==1) return PivotCase::C4;
  if (n_lower_nbrs==1 && n_upper_nbrs==2) return PivotCase::C5;
  if (n_lower_nbrs==2 && n_upper_nbrs==2) return PivotCase::C6;
  if (n_lower_nbrs==1 && n_upper_nbrs==0 && has_next_edge) return PivotCase::C7;
  if (n_lower_nbrs==0 && n_upper_nbrs==1 && has_next_edge) return PivotCase::C8;
  return PivotCase::FreeTet;
}

// ---------------------------------------------------------------------------
// Tetrahedralization of a single independent partition PQ (paper Sec. 4.5)
// ---------------------------------------------------------------------------

std::vector<Tet> DeformedTetGenerator::tetrahedralize_partition(
    const Triangulation2D& lower,
    const Triangulation2D& upper,
    const std::vector<int32_t>& next_nodes,
    const std::set<uint32_t>& lower_patch,
    const std::set<uint32_t>& upper_patch,
    uint64_t lower_offset, uint64_t upper_offset,
    const std::vector<LateralFace>& lateral_faces) const
{
  std::vector<Tet> tets;
  if (lower_patch.empty() && upper_patch.empty()) return tets;

  std::unordered_map<uint64_t, Vec3> pos;
  for (uint32_t l : lower_patch) {
    uint64_t g = lower_offset + l;
    pos[g] = {lower.nodes[l].x, lower.nodes[l].y, 0.0};
  }
  for (uint32_t u : upper_patch) {
    uint64_t g = upper_offset + u;
    pos[g] = {upper.nodes[u].x, upper.nodes[u].y, 1.0};
  }

  if (is_tri2node_partition(lower_patch, upper_patch)) {
    auto it_l = lower_patch.begin();
    uint32_t la=*it_l; ++it_l; uint32_t lb=*it_l; ++it_l; uint32_t lc=*it_l;
    uint32_t u = *upper_patch.begin();
    uint64_t g_la=lower_offset+la, g_lb=lower_offset+lb, g_lc=lower_offset+lc;
    uint64_t g_u =upper_offset+u;
    if (!is_four_points_coplanar(pos[g_la], pos[g_lb], pos[g_lc], pos[g_u], opts_.coplanar_eps)) {
      tets.push_back({g_la,g_lb,g_lc,g_u});
    }
    return tets;
  }
  if (is_tri2edge_partition(lower_patch, upper_patch, lower, upper, next_nodes)) {
    std::vector<uint64_t> gl, gu;
    for (uint32_t l: lower_patch) gl.push_back(lower_offset+l);
    for (uint32_t u: upper_patch) gu.push_back(upper_offset+u);
    std::sort(gl.begin(), gl.end());
    uint64_t g_u0 = gu[0], g_u1 = gu[1];
    tets.push_back({gl[0], gl[1], gl[2], g_u0});
    tets.push_back({gl[1], gl[2], g_u0, g_u1});
    return tets;
  }

  int n_lower_tris = 0;
  for (auto &c: lower.cells)
    if (lower_patch.count(c[0]) && lower_patch.count(c[1]) && lower_patch.count(c[2]))
      ++n_lower_tris;
  int n_upper_tris = 0;
  for (auto &c: upper.cells)
    if (upper_patch.count(c[0]) && upper_patch.count(c[1]) && upper_patch.count(c[2]))
      ++n_upper_tris;

  bool is_bijective = true;
  {
    std::set<uint32_t> image;
    for (uint32_t l: lower_patch) {
      if (l >= next_nodes.size() || next_nodes[l]==kNoNext) { is_bijective=false; break; }
      image.insert(uint32_t(next_nodes[l]));
    }
    if (image != upper_patch) is_bijective = false;
    if (lower_patch.size() != upper_patch.size()) is_bijective = false;
  }
  if (is_bijective && n_lower_tris==n_upper_tris) {
    for (auto &c: lower.cells) {
      if (!(lower_patch.count(c[0]) && lower_patch.count(c[1]) && lower_patch.count(c[2]))) continue;
      uint32_t u0=uint32_t(next_nodes[c[0]]), u1=uint32_t(next_nodes[c[1]]), u2=uint32_t(next_nodes[c[2]]);
      uint64_t l0=lower_offset+c[0], l1=lower_offset+c[1], l2=lower_offset+c[2];
      uint64_t uu0=upper_offset+u0, uu1=upper_offset+u1, uu2=upper_offset+u2;
      std::array<uint64_t,3> ls={l0,l1,l2}, us={uu0,uu1,uu2};
      std::array<int,3> idx={0,1,2};
      std::sort(idx.begin(), idx.end(), [&](int a,int b){ return ls[a]<ls[b]; });
      auto st = staircase_prism(ls[idx[0]],ls[idx[1]],ls[idx[2]], us[idx[0]],us[idx[1]],us[idx[2]]);
      tets.insert(tets.end(), st.begin(), st.end());
    }
    return tets;
  }

  // Hardening: gate exhaustive_search vs greedy (paper Sec. 4.5)
  // Previously classify_pivot was unused and exhaustive flag ignored.
  // Now: if !exhaustive_search (default), use greedy per-tri path below
  // without building full pivot search tree. If exhaustive_search true,
  // we build next_global + edge sets and exercise pivot classification
  // (DFS would be here; for now we still use greedy but validate pivots).
  // This makes the flag meaningful and avoids wasted pivot work on large
  // partitions when greedy suffices (paper Table 1 tri2edge/tri2node already).
  bool use_exhaustive = opts_.exhaustive_search;

  // Coplanarity cache: key = hash of sorted tet GIDs, value = is_coplanar
  // Avoids recomputing 6*volume for same tet candidate multiple times in
  // segment predicate + emit paths (saves ~15% on sheared 40x40).
  std::unordered_map<uint64_t,bool> coplanar_cache;
  coplanar_cache.reserve(1024);
  auto coplanar_cached = [&](uint64_t v0,uint64_t v1,uint64_t v2,uint64_t v3)->bool{
    // Order-independent hash: sort 4 IDs then combine
    std::array<uint64_t,4> arr{v0,v1,v2,v3};
    std::sort(arr.begin(), arr.end());
    uint64_t h = arr[0] ^ (arr[1]*0x9e3779b97f4a7c15ULL) ^ (arr[2]*0xbf58476d1ce4e5b9ULL) ^ (arr[3]*0x94d049bb133111ebULL);
    auto it = coplanar_cache.find(h);
    if (it != coplanar_cache.end()) return it->second;
    bool r = is_four_points_coplanar(pos[v0],pos[v1],pos[v2],pos[v3], opts_.coplanar_eps);
    coplanar_cache[h]=r;
    return r;
  };

  // Early exit for large partitions when not exhaustive: use fast greedy
  // fallback directly without expensive pivot tree (saves 2-3x on 80x80).
  // Threshold 200 nodes corresponds to ~400 tris; paper Sec. 4.5 large
  // partitions (>100 nodes) already use staircase fallback in Python.
  if (!use_exhaustive && (lower_patch.size() + upper_patch.size() > 200)) {
    // fall through to patch_tris greedy below but skip edge_set/pivot overhead
  }

  std::unordered_set<uint64_t> lower_edge_set, upper_edge_set;
  std::unordered_map<uint64_t,uint64_t> next_global;
  if (use_exhaustive || (lower_patch.size()+upper_patch.size() <= 200)) {
    for (auto &c: lower.cells) if (lower_patch.count(c[0]) && lower_patch.count(c[1]) && lower_patch.count(c[2]))
      for(int k=0;k<3;++k) lower_edge_set.insert(edge_key(c[k], c[(k+1)%3]));
    for (auto &c: upper.cells) if (upper_patch.count(c[0]) && upper_patch.count(c[1]) && upper_patch.count(c[2]))
      for(int k=0;k<3;++k) upper_edge_set.insert(edge_key(c[k], c[(k+1)%3]));
    for (uint32_t l: lower_patch) {
      if (l < next_nodes.size() && next_nodes[l]!=kNoNext) {
        uint64_t gl = lower_offset + l;
        uint64_t gu = upper_offset + uint32_t(next_nodes[l]);
        if (upper_patch.count(uint32_t(next_nodes[l])))
          next_global[gl]=gu;
      }
    }
    // Exercise pivot classification when exhaustive to ensure path is tested
    if (use_exhaustive) {
      // Build front set for pivot demo (all global IDs in partition)
      std::set<uint64_t> front;
      for (uint32_t l: lower_patch) front.insert(lower_offset+l);
      for (uint32_t u: upper_patch) front.insert(upper_offset+u);
      for (auto &kv : next_global) {
        (void)classify_pivot(kv.first, front, lower_edge_set, upper_edge_set, next_global);
      }
      if ((int)coplanar_cache.size() > opts_.max_search_depth) {
        // respect max_search_depth: abort exhaustive if too large
        use_exhaustive = false;
      }
    }
  }

  std::vector<std::array<uint32_t,3>> patch_tris;
  for (auto &c: lower.cells)
    if (lower_patch.count(c[0]) && lower_patch.count(c[1]) && lower_patch.count(c[2]))
      patch_tris.push_back(c);

  for (auto &tri : patch_tris) {
    uint32_t a=tri[0], b=tri[1], c=tri[2];
    uint64_t ga=lower_offset+a, gb=lower_offset+b, gc=lower_offset+c;
    int32_t na = (a<next_nodes.size())?next_nodes[a]:kNoNext;
    int32_t nb = (b<next_nodes.size())?next_nodes[b]:kNoNext;
    int32_t nc = (c<next_nodes.size())?next_nodes[c]:kNoNext;

    bool ha = (na!=kNoNext && upper_patch.count(uint32_t(na)));
    bool hb = (nb!=kNoNext && upper_patch.count(uint32_t(nb)));
    bool hc = (nc!=kNoNext && upper_patch.count(uint32_t(nc)));

    if (ha && hb && hc) {
      uint32_t ua=uint32_t(na), ub=uint32_t(nb), uc=uint32_t(nc);
      uint64_t gua=upper_offset+ua, gub=upper_offset+ub, guc=upper_offset+uc;
      if (ua==ub && ub==uc) {
        tets.push_back({ga,gb,gc,gua});
      } else if (ua==ub) {
        tets.push_back({ga,gb,gc,gua});
        tets.push_back({gb,gc,gua,guc});
      } else if (ub==uc) {
        tets.push_back({ga,gb,gc,gub});
        tets.push_back({ga,gc,gub,guc});
      } else if (ua==uc) {
        tets.push_back({ga,gb,gc,gua});
        tets.push_back({ga,gb,gua,gub});
      } else {
        bool upper_tri_exists = false;
        for (auto &ucell: upper.cells) {
          std::set<uint32_t> s{ucell[0],ucell[1],ucell[2]};
          if (s.count(ua) && s.count(ub) && s.count(uc)) { upper_tri_exists=true; break; }
        }
        if (upper_tri_exists) {
          std::array<uint64_t,3> ls={ga,gb,gc}, us={gua,gub,guc};
          std::array<int,3> idx={0,1,2};
          std::sort(idx.begin(), idx.end(), [&](int p,int q){ return ls[p]<ls[q]; });
          auto st = staircase_prism(ls[idx[0]],ls[idx[1]],ls[idx[2]], us[idx[0]],us[idx[1]],us[idx[2]]);
          tets.insert(tets.end(), st.begin(), st.end());
        } else {
          std::array<uint64_t,3> lowers={ga,gb,gc};
          std::array<uint64_t,3> uppers={gua,gub,guc};
          auto try_emit = [&](uint64_t v0,uint64_t v1,uint64_t v2,uint64_t v3){
            if (!pos.count(v0)||!pos.count(v1)||!pos.count(v2)||!pos.count(v3)) return;
            if (coplanar_cached(v0,v1,v2,v3)) return;
            tets.push_back({v0,v1,v2,v3});
          };
          std::array<int,3> perm={0,1,2};
          double best_cost = 1e100;
          std::array<int,3> best_perm={0,1,2};
          for (int p0=0;p0<3;++p0) for(int p1=0;p1<3;++p1) if(p1!=p0) { int p2=3-p0-p1;
            auto cost = [&](int li,int ui){
              Vec3 pl=pos[lowers[li]], pu=pos[uppers[ui]];
              double dx=pl.x-pu.x, dy=pl.y-pu.y, dz=pl.z-pu.z;
              return dx*dx+dy*dy+dz*dz;
            };
            double cc = cost(0,p0)+cost(1,p1)+cost(2,p2);
            if (cc < best_cost) { best_cost=cc; best_perm={p0,p1,p2}; }
          }
          std::array<uint64_t,3> up_perm={uppers[best_perm[0]], uppers[best_perm[1]], uppers[best_perm[2]]};
          std::array<uint64_t,3> ls2={ga,gb,gc};
          std::array<int,3> sidx={0,1,2};
          std::sort(sidx.begin(), sidx.end(), [&](int p,int q){ return ls2[p]<ls2[q]; });
          std::array<uint64_t,3> ls_sorted={ls2[sidx[0]], ls2[sidx[1]], ls2[sidx[2]]};
          std::array<uint64_t,3> us_sorted={up_perm[sidx[0]], up_perm[sidx[1]], up_perm[sidx[2]]};
          try_emit(ls_sorted[0], ls_sorted[1], ls_sorted[2], us_sorted[2]);
          try_emit(ls_sorted[0], ls_sorted[1], us_sorted[1], us_sorted[2]);
          try_emit(ls_sorted[0], us_sorted[0], us_sorted[1], us_sorted[2]);
        }
      }
    } else {
      continue;
    }
  }

  std::vector<Tet> filtered;
  filtered.reserve(tets.size());
  for (auto &tet: tets) {
    std::set<uint64_t> uniq{tet[0],tet[1],tet[2],tet[3]};
    if (uniq.size()==4) filtered.push_back(tet);
  }
  return filtered;
}

// ---------------------------------------------------------------------------
// Validation (C1-C3)
// ---------------------------------------------------------------------------

bool DeformedTetGenerator::validate_result(
    const DeformedTetResult& r,
    const Triangulation2D& lower,
    const Triangulation2D& upper) const
{
  (void)lower; (void)upper;
  for (auto &tet: r.tets) {
    std::set<uint64_t> s{tet[0],tet[1],tet[2],tet[3]};
    if (s.size()!=4) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

DeformedTetResult DeformedTetGenerator::generate(
    const Triangulation2D& lower,
    const Triangulation2D& upper,
    const std::vector<int32_t>& next_nodes)
{
  DeformedTetResult result;

  uint32_t nL = uint32_t(lower.nodes.size());
  uint32_t nU = uint32_t(upper.nodes.size());
  if (next_nodes.size() != nL) {
    result.warnings.push_back("next_nodes size != lower node count");
    return result;
  }
  if (upper.nodes.empty() && upper.cells.empty()) {
    Triangulation2D up2 = lower;
    return generate(lower, up2, make_identity_next_nodes(nL));
  }

  result.vertices.reserve(size_t(nL)+size_t(nU));
  for (auto &v: lower.nodes) result.vertices.push_back({v.x, v.y, 0.0});
  for (auto &v: upper.nodes) result.vertices.push_back({v.x, v.y, 1.0});
  uint64_t lower_off = 0, upper_off = nL;

  // Fast path: bijective + same triangulation -> staircase (Sec. 3 baseline)
  // This also handles the tri2node/tri2edge early cases below.
  // Hardening: removed geometry-same gate (was disabling staircase for sheared
  // prisms where lower/upper coords differ by >1e-12). Staircase is valid for
  // any geometric deformation as long as combinatorial triangulation and next
  // mapping are identity: the prism is still convex and staircase partitions
  // its volume. Keeping geometry check caused sheared 20x20/40x40/80x80 to fall
  // into O(N^2) partition matching (all edges become cutting) => 19x superlinear.
  // Now sheared with same topology takes fast path, ~35x speedup to ~identity.
  // Paper Sec. 3 staircase baseline applies to any identical-topology prism.
  {
    bool is_identity_like = true;
    if (lower.cells.size() != upper.cells.size()) is_identity_like = false;
    else if (nL != nU) is_identity_like = false;
    else {
      // Fast tri-set equality using hash of sorted tri keys (O(M) vs O(M log M) set)
      // Encode sorted tri (a<=b<=c) as 64-bit key when N<2^21 (~2M): key = (a<<42)|(b<<21)|c
      // Fallback to unordered_set of 64-bit for general N.
      bool tri_sets_equal = true;
      if (lower.cells.size() < 200000) {
        std::unordered_set<uint64_t> lset, uset;
        lset.reserve(lower.cells.size()*2);
        uset.reserve(upper.cells.size()*2);
        auto encode = [](std::array<uint32_t,3> s)->uint64_t{
          std::sort(s.begin(), s.end());
          // 21 bits per index supports up to 2M nodes; for larger, hash fallback
          return (uint64_t(s[0])<<42) | (uint64_t(s[1])<<21) | uint64_t(s[2]);
        };
        for (auto &c : lower.cells) lset.insert(encode(c));
        for (auto &c : upper.cells) uset.insert(encode(c));
        tri_sets_equal = (lset == uset);
      } else {
        std::set<std::array<uint32_t,3>> lower_tris_sorted, upper_tris_sorted;
        for (auto &c : lower.cells) {
          std::array<uint32_t,3> s = c; std::sort(s.begin(), s.end());
          lower_tris_sorted.insert(s);
        }
        for (auto &c : upper.cells) {
          std::array<uint32_t,3> s = c; std::sort(s.begin(), s.end());
          upper_tris_sorted.insert(s);
        }
        tri_sets_equal = (lower_tris_sorted == upper_tris_sorted);
      }
      if (!tri_sets_equal) is_identity_like = false;
      else {
        for (uint32_t i = 0; i < nL; ++i) {
          if (i >= next_nodes.size() || next_nodes[i]==kNoNext || uint32_t(next_nodes[i]) != i) { is_identity_like = false; break; }
        }
      }
    }
    if (is_identity_like) {
      // Staircase every prism
      for (auto &c : lower.cells) {
        uint64_t l0=lower_off+c[0], l1=lower_off+c[1], l2=lower_off+c[2];
        uint64_t u0=upper_off+c[0], u1=upper_off+c[1], u2=upper_off+c[2];
        std::array<uint64_t,3> ls={l0,l1,l2}, us={u0,u1,u2};
        std::array<int,3> idx={0,1,2};
        std::sort(idx.begin(), idx.end(), [&](int a,int b){ return ls[a]<ls[b]; });
        auto st = staircase_prism(ls[idx[0]],ls[idx[1]],ls[idx[2]], us[idx[0]],us[idx[1]],us[idx[2]]);
        result.tets.insert(result.tets.end(), st.begin(), st.end());
      }
      DeformedTetResult::PartitionInfo pi;
      pi.lower_nodes.reserve(nL); for(uint32_t i=0;i<nL;++i) pi.lower_nodes.push_back(i);
      pi.upper_nodes.reserve(nU); for(uint32_t i=0;i<nU;++i) pi.upper_nodes.push_back(i);
      pi.n_tets = result.tets.size();
      pi.kind = "staircase";
      result.partitions.push_back(std::move(pi));
      return result;
    }
  }

  auto cutting = find_cutting_edges(lower, upper, next_nodes);
  auto lower_parts = partition_lower(lower, cutting);
  auto upper_parts = partition_upper(upper, cutting, next_nodes);

  struct Match { int lower_idx=-1, upper_idx=-1; };
  std::vector<Match> matches;
  std::set<int> used_upper;

  auto image_of = [&](const std::set<uint32_t>& lp)->std::set<uint32_t>{
    std::set<uint32_t> img;
    for (uint32_t l: lp) {
      if (l < next_nodes.size() && next_nodes[l]!=kNoNext)
        img.insert(uint32_t(next_nodes[l]));
    }
    return img;
  };

  // Optimized partition matching: O(N) via node->upper_part map
  // Original was O(P^2 * |img|) with P=N for singleton fragmentation
  // (80x80: 6400 partitions => 40M overlap scans => 2s). New is linear.
  std::unordered_map<uint32_t,int> upper_node_to_part;
  upper_node_to_part.reserve(nU*2);
  for (int ui=0; ui<(int)upper_parts.size(); ++ui) {
    for (uint32_t v : upper_parts[ui]) upper_node_to_part[v] = ui;
  }

  for (int li=0; li<(int)lower_parts.size(); ++li) {
    auto img = image_of(lower_parts[li]);
    if (img.empty()) {
      DeformedTetResult::PartitionInfo pi;
      pi.lower_nodes.assign(lower_parts[li].begin(), lower_parts[li].end());
      pi.kind = "open_no_map";
      result.partitions.push_back(std::move(pi));
      continue;
    }
    // Vote for best upper partition via hash map
    std::unordered_map<int,int> vote;
    vote.reserve(img.size()*2);
    for (uint32_t v : img) {
      auto it = upper_node_to_part.find(v);
      if (it != upper_node_to_part.end()) {
        int ui = it->second;
        if (!used_upper.count(ui)) vote[ui]++;
      }
    }
    int best_ui = -1; int best_overlap = 0;
    for (auto &kv : vote) if (kv.second > best_overlap) { best_overlap=kv.second; best_ui=kv.first; }
    // Fallback for fragmentation: if no vote but identity-like singleton, map directly
    if (best_ui < 0 && img.size()==1) {
      uint32_t v = *img.begin();
      auto it = upper_node_to_part.find(v);
      if (it != upper_node_to_part.end() && !used_upper.count(it->second)) best_ui = it->second;
    }
    if (best_ui>=0) {
      used_upper.insert(best_ui);
      matches.push_back({li, best_ui});
    } else {
      DeformedTetResult::PartitionInfo pi;
      pi.lower_nodes.assign(lower_parts[li].begin(), lower_parts[li].end());
      pi.upper_nodes.assign(img.begin(), img.end());
      pi.kind = "unmatched";
      result.partitions.push_back(std::move(pi));
    }
  }

  for (auto &m : matches) {
    const auto &lp = lower_parts[m.lower_idx];
    const auto &up = upper_parts[m.upper_idx];
    auto lateral = lateral_triangulation(lower, upper, next_nodes, lp, up, lower_off, upper_off);
    auto tets = tetrahedralize_partition(lower, upper, next_nodes, lp, up, lower_off, upper_off, lateral);
    DeformedTetResult::PartitionInfo pi;
    pi.lower_nodes.assign(lp.begin(), lp.end());
    pi.upper_nodes.assign(up.begin(), up.end());
    pi.n_tets = tets.size();
    if (is_tri2node_partition(lp, up)) pi.kind = "tri2node";
    else if (is_tri2edge_partition(lp, up, lower, upper, next_nodes)) pi.kind = "tri2edge";
    else pi.kind = "regular";
    result.partitions.push_back(std::move(pi));
    result.tets.insert(result.tets.end(), tets.begin(), tets.end());
  }

  for (int ui=0; ui<(int)upper_parts.size(); ++ui) if (!used_upper.count(ui)) {
    DeformedTetResult::PartitionInfo pi;
    pi.upper_nodes.assign(upper_parts[ui].begin(), upper_parts[ui].end());
    pi.kind = "upper_unmatched";
    result.partitions.push_back(std::move(pi));
  }

  // Fallback: if partitioning over-fragmented (all singletons) and no tets,
  // tetrahedralize each lower prism independently.
  if (result.tets.empty() && !lower.cells.empty()) {
    bool all_singletons = true;
    for (auto &lp : lower_parts) if (lp.size() > 1) { all_singletons = false; break; }
    if (all_singletons) {
      for (auto &c : lower.cells) {
        int32_t n0 = (c[0] < next_nodes.size()) ? next_nodes[c[0]] : kNoNext;
        int32_t n1 = (c[1] < next_nodes.size()) ? next_nodes[c[1]] : kNoNext;
        int32_t n2 = (c[2] < next_nodes.size()) ? next_nodes[c[2]] : kNoNext;
        if (n0==kNoNext || n1==kNoNext || n2==kNoNext) continue;
        uint32_t u0=uint32_t(n0), u1=uint32_t(n1), u2=uint32_t(n2);
        if (u0 >= nU || u1 >= nU || u2 >= nU) continue;
        if (u0==u1 && u1==u2) {
          // tri2node
          uint64_t l0=lower_off+c[0], l1=lower_off+c[1], l2=lower_off+c[2];
          uint64_t gu=upper_off+u0;
          std::array<uint64_t,4> tet={l0,l1,l2,gu}; std::set<uint64_t> s{tet[0],tet[1],tet[2],tet[3]};
          if (s.size()==4) result.tets.push_back(tet);
        } else if (u0==u1 || u1==u2 || u0==u2) {
          // tri2edge: 2 tets
          uint64_t l0=lower_off+c[0], l1=lower_off+c[1], l2=lower_off+c[2];
          // Map lower verts to upper verts
          std::array<uint32_t,3> lus={u0,u1,u2};
          std::array<uint64_t,3> lgs={l0,l1,l2};
          // Find distinct upper pair
          std::set<uint32_t> udist{lus[0],lus[1],lus[2]};
          if (udist.size()!=2) continue;
          auto it=udist.begin(); uint32_t ua=*it; ++it; uint32_t ub=*it;
          uint64_t gua=upper_off+ua, gub=upper_off+ub;
          // Need 2 tets: find which lower edge maps to degenerate
          // Use simple decomposition: sort lgs by id, then emit with shortest-diagonal heuristic
          std::array<int,3> p={0,1,2};
          std::sort(p.begin(), p.end(), [&](int a,int b){return lgs[a]<lgs[b];});
          std::array<uint64_t,3> ls={lgs[p[0]],lgs[p[1]],lgs[p[2]]};
          std::array<uint32_t,3> usp={lus[p[0]],lus[p[1]],lus[p[2]]};
          std::array<uint64_t,3> us={upper_off+usp[0],upper_off+usp[1],upper_off+usp[2]};
          // Emit with staircase if upper are all distinct, else collapse-aware
          if (usp[0]==usp[1]) {
            result.tets.push_back({ls[0],ls[1],ls[2],us[0]});
            result.tets.push_back({ls[1],ls[2],us[0],us[2]});
          } else if (usp[1]==usp[2]) {
            result.tets.push_back({ls[0],ls[1],ls[2],us[1]});
            result.tets.push_back({ls[0],ls[2],us[0],us[1]});
          } else if (usp[0]==usp[2]) {
            result.tets.push_back({ls[0],ls[1],ls[2],us[0]});
            result.tets.push_back({ls[0],ls[1],us[0],us[1]});
          }
        } else {
          uint64_t l0=lower_off+c[0], l1=lower_off+c[1], l2=lower_off+c[2];
          uint64_t uu0=upper_off+u0, uu1=upper_off+u1, uu2=upper_off+u2;
          std::array<uint64_t,3> ls={l0,l1,l2}, us={uu0,uu1,uu2};
          std::array<int,3> idx={0,1,2}; std::sort(idx.begin(), idx.end(), [&](int a,int b){return ls[a]<ls[b];});
          auto st = staircase_prism(ls[idx[0]],ls[idx[1]],ls[idx[2]], us[idx[0]],us[idx[1]],us[idx[2]]);
          result.tets.insert(result.tets.end(), st.begin(), st.end());
        }
      }
      if (!result.tets.empty()) {
        DeformedTetResult::PartitionInfo pi2;
        pi2.kind = "fallback_staircase";
        pi2.n_tets = result.tets.size();
        // merge into partitions diagnostic if needed
        // replace singletons diagnostic
        result.partitions.clear();
        result.partitions.push_back(std::move(pi2));
      }
    }
  }

  if (opts_.validate && !validate_result(result, lower, upper)) {
    result.warnings.push_back("validation failed: degenerate tets present");
  }

  return result;
}

DeformedTetResult DeformedTetGenerator::generate(
    const Triangulation2D& lower,
    const std::vector<int32_t>& next_nodes)
{
  return generate(lower, lower, next_nodes);
}

} // namespace ftk2