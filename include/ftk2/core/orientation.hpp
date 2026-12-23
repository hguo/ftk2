#pragma once
#include <ftk2/core/mesh.hpp>
#include <cstdint>
#include <array>
#include <vector>
#ifndef FTK_HOST_DEVICE
#ifdef __CUDACC__
#define FTK_HOST_DEVICE __host__ __device__
#else
#define FTK_HOST_DEVICE
#endif
#endif
namespace ftk2 {
namespace orientation {
FTK_HOST_DEVICE inline int permutation_parity(const uint64_t* v, int n) {
    int inversions = 0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (v[i] > v[j]) ++inversions;
    return (inversions % 2 == 0) ? 1 : -1;
}
FTK_HOST_DEVICE inline int simplex_orientation(const Simplex& s) {
    return permutation_parity(s.vertices, s.dimension + 1);
}
struct OrientedSimplex {
    Simplex simplex;
    int     orientation = 1;
};
inline OrientedSimplex canonicalize(const Simplex& s) {
    OrientedSimplex out;
    out.simplex = s;
    out.orientation = simplex_orientation(s);
    out.simplex.sort_vertices();
    return out;
}
FTK_HOST_DEVICE inline int induced_face_orientation(const Simplex& cell, int dropped) {
    int cell_parity = simplex_orientation(cell);
    int face_sign = (dropped % 2 == 0) ? 1 : -1;
    return cell_parity * face_sign;
}
inline bool are_consistently_oriented(const Simplex& a, const Simplex& b,
                                      const Simplex& shared) {
    if (a.dimension != b.dimension || shared.dimension != a.dimension - 1)
        return false;
    auto find_dropped = [](const Simplex& cell, const Simplex& face) -> int {
        Simplex sorted_cell = cell;
        sorted_cell.sort_vertices();
        for (int i = 0; i <= sorted_cell.dimension; ++i) {
            bool in_face = false;
            for (int j = 0; j <= face.dimension; ++j)
                if (sorted_cell.vertices[i] == face.vertices[j]) { in_face = true; break; }
            if (!in_face) return i;
        }
        return -1;
    };
    int da = find_dropped(a, shared);
    int db = find_dropped(b, shared);
    if (da < 0 || db < 0) return false;
    return induced_face_orientation(a, da) == -induced_face_orientation(b, db);
}
inline bool ghost_orientation_matches(const Simplex& local, const Simplex& ghost) {
    OrientedSimplex cl = canonicalize(local);
    OrientedSimplex cg = canonicalize(ghost);
    if (!(cl.simplex == cg.simplex)) return false;
    return cl.orientation == cg.orientation;
}
inline void canonicalize_manifold(std::vector<Simplex>& facets,
                                  std::vector<int>* out_orientations = nullptr) {
    if (out_orientations) out_orientations->clear();
    for (auto& s : facets) {
        int ori = simplex_orientation(s);
        s.sort_vertices();
        if (out_orientations) out_orientations->push_back(ori);
    }
}
} // namespace orientation
} // namespace ftk2
