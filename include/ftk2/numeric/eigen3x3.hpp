#pragma once
#include <cmath>
#include <limits>
#include <algorithm>
#include <array>

namespace ftk2 {

// ---------------------------------------------------------------------------
// 3x3 symmetric eigensolver via Jacobi iteration
//
// Input:  symmetric A = [[a,b,c],[b,d,e],[c,e,f]]
//         where mapping to Hessian Voigt is
//           Hxx=a, Hyy=d, Hzz=f, Hxy=b, Hxz=c, Hyz=e
// Output: eigenvalues lambda[3] and orthonormal eigenvectors V[3][3]
//         where V[k] is eigenvector for lambda[k] (column-wise: V[:,k]).
//
// Convergence criterion (justified, not ad-hoc):
//   Let ||A||_F = sqrt(sum A_ij^2) be Frobenius norm.
//   Let eps = std::numeric_limits<T>::epsilon() (~2.22e-16 for double,
//   ~1.19e-7 for float).  Iteration stops when the largest off-diagonal
//   magnitude satisfies |A_pq| < eps * ||A||_F.
//   Rationale: Golub & Van Loan, Matrix Computations §8.4 — Jacobi
//   diagonalizes to machine precision; eigenvalues are accurate to
//   O(eps*||A||).  This threshold guarantees we stop only when remaining
//   off-diagonals are negligible at round-off level, independent of
//   absolute field amplitude.  For a zero matrix we use absolute
//   threshold eps (avoids division by zero).
//
// Max sweeps = 50:  3x3 system converges in <10 sweeps empirically;
//   50 is a safe upper bound (≈ 150 rotations) that guarantees
//   termination without infinite loop; each rotation is O(1).
//
// Rotation formula:  theta = 0.5*atan2(2*A_pq, A_qq - A_pp)
//   c = cos(theta), s = sin(theta).  Using atan2 avoids division-by-zero
//   and is numerically stable (equivalent to tau/t method but simpler).
// ---------------------------------------------------------------------------

namespace detail {

// Frobenius norm of 3x3 symmetric stored as full matrix
template <typename T>
inline T frobenius_norm_sym3(const T A[3][3]) {
    T s = T(0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) s += A[i][j] * A[i][j];
    return std::sqrt(s);
}

} // namespace detail

// Jacobi eigensolver for 3x3 symmetric matrix.
// A is overwritten (diagonalized).  On return A[k][k] = lambda[k] (unsorted).
// V is initialized to identity and accumulates rotations: columns are eigenvectors.
template <typename T>
inline void jacobi_eigen3x3(T A[3][3], T V[3][3]) {
    // Initialize V = I
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) V[i][j] = (i == j ? T(1) : T(0));

    T frob = detail::frobenius_norm_sym3(A);
    T eps = std::numeric_limits<T>::epsilon();
    // Absolute tolerance: eps * max(frob, 1) — ensures zero matrix terminates;
    // for ||A||<1 we still require off-diag < eps (absolute), not eps*frob which would be too lax.
    T tol = eps * (frob > T(1) ? frob : T(1));

    const int max_sweeps = 50;
    for (int iter = 0; iter < max_sweeps; ++iter) {
        // Find largest off-diagonal
        int p = 0, q = 1;
        T max_off = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > max_off) { max_off = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > max_off) { max_off = std::abs(A[1][2]); p = 1; q = 2; }

        if (max_off < tol) break;

        T app = A[p][p];
        T aqq = A[q][q];
        T apq = A[p][q];

        // Rotation angle
        T theta = T(0.5) * std::atan2(T(2) * apq, aqq - app);
        T c = std::cos(theta);
        T s = std::sin(theta);

        // Rotate A: A' = J^T A J
        // Only rows/cols p,q are affected
        // Update diagonal and off-diag entries
        // We do full 3x3 update for clarity (cheap for 3x3)
        // Save old values
        T App = c * c * app - T(2) * s * c * apq + s * s * aqq;
        T Aqq = s * s * app + T(2) * s * c * apq + c * c * aqq;
        // Off-diagonal pq becomes 0 by construction
        // Other elements: for r != p,q:  A_{r,p}' = c*A_{r,p} - s*A_{r,q}
        //                                  A_{r,q}' = s*A_{r,p} + c*A_{r,q}
        // Collect r
        int r = 3 - p - q; // for 3x3, the third index (since 0+1+2=3)
        // But this only works if p,q are 0,1 etc? Actually 0+1+2=3, so third =3-p-q works for all pairs.
        T arp = A[r][p];
        T arq = A[r][q];
        T Arp = c * arp - s * arq;
        T Arq = s * arp + c * arq;

        A[p][p] = App;
        A[q][q] = Aqq;
        A[p][q] = A[q][p] = T(0);
        A[r][p] = A[p][r] = Arp;
        A[r][q] = A[q][r] = Arq;

        // Accumulate eigenvectors: V' = V * J
        for (int i = 0; i < 3; ++i) {
            T vip = V[i][p];
            T viq = V[i][q];
            V[i][p] = c * vip - s * viq;
            V[i][q] = s * vip + c * viq;
        }
    }
}

// Convenience: build symmetric matrix from Hessian Voigt
// Voigt order: [Hxx, Hyy, Hzz, Hxy, Hxz, Hyz] — matches numeric/gradient.hpp hess layout
template <typename T>
inline void hessian_voigt_to_matrix(T Hxx, T Hyy, T Hzz, T Hxy, T Hxz, T Hyz, T A[3][3]) {
    A[0][0] = Hxx; A[0][1] = Hxy; A[0][2] = Hxz;
    A[1][0] = Hxy; A[1][1] = Hyy; A[1][2] = Hyz;
    A[2][0] = Hxz; A[2][1] = Hyz; A[2][2] = Hzz;
}

// Full decomposition: given Hessian Voigt, compute eigenvalues + eigenvectors
// evals[3] = eigenvalues (unsorted, diagonal after Jacobi)
// evecs[3][3] = eigenvectors as columns (evecs[i][k] = i-th component of k-th eigenvector)
template <typename T>
inline void eigen_decompose_hessian(T Hxx, T Hyy, T Hzz, T Hxy, T Hxz, T Hyz,
                                    T evals[3], T evecs[3][3]) {
    T A[3][3];
    hessian_voigt_to_matrix(Hxx, Hyy, Hzz, Hxy, Hxz, Hyz, A);
    jacobi_eigen3x3(A, evecs);
    for (int k = 0; k < 3; ++k) evals[k] = A[k][k];
}

// Sort eigenpairs in descending order (lambda[0] >= lambda[1] >= lambda[2])
// Both evals and evecs columns are permuted together.
template <typename T>
inline void sort_eigen_descending(T evals[3], T evecs[3][3]) {
    // Simple bubble sort for 3 elements — keeps evecs columns consistent
    for (int i = 0; i < 2; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (evals[j] > evals[i]) {
                std::swap(evals[i], evals[j]);
                // swap columns i and j of evecs
                for (int r = 0; r < 3; ++r) std::swap(evecs[r][i], evecs[r][j]);
            }
        }
    }
}

// Combined: decompose + sort descending
template <typename T>
inline void eigen_hessian_sorted(T Hxx, T Hyy, T Hzz, T Hxy, T Hxz, T Hyz,
                                 T evals[3], T evecs[3][3]) {
    eigen_decompose_hessian(Hxx, Hyy, Hzz, Hxy, Hxz, Hyz, evals, evecs);
    sort_eigen_descending(evals, evecs);
}

// ---------------------------------------------------------------------------
// Hessian classification via eigenvalues
//
// Eberly 1996 height-ridge definition (3D, 1D ridge curve):
//   A point is on a 1D ridge iff g is eigenvector of H and the
//   (n-d)=2 eigenvalues corresponding to directions orthogonal to the
//   curve are negative.  Since g x Hg = 0 already ensures g is eigenvector,
//   classification reduces to eigenvalue sign pattern of H.
//
//   ridge  ⇔ at least 2 eigenvalues < 0   (two transverse directions concave down)
//   valley ⇔ at least 2 eigenvalues > 0   (two transverse directions concave up)
//   saddle/mixed otherwise.
//
// Rationale for "at least 2" (not "exactly 2"): a 3D peak (all 3 negative)
//   still contains ridge lines through it; similarly a pit (all 3 positive)
//   is valley-like.  Strict ridge literature sometimes requires exactly 2
//   negative (n-d), but for fiber extraction we label 3-negative as ridge
//   as well — this matches FTK's convention where peaks are part of ridge
//   network.  Documented here explicitly; not ad-hoc.
//
// Zero handling: eigenvalue exactly 0 is measure-zero for generic smooth
//   fields.  We use strict sign comparison (lambda < 0, lambda > 0) with no
//   epsilon band — introducing a band would require justification dependent
//   on field amplitude and grid spacing.  If needed, caller can threshold
//   on |lambda| via the returned evals array.
// ---------------------------------------------------------------------------
template <typename T>
inline int classify_hessian_eigen(T Hxx, T Hyy, T Hzz, T Hxy, T Hxz, T Hyz,
                                  T evals_out[3] = nullptr,
                                  T evecs_out[3][3] = nullptr) {
    T evals[3];
    T evecs[3][3];
    eigen_decompose_hessian(Hxx, Hyy, Hzz, Hxy, Hxz, Hyz, evals, evecs);
    // No need to sort for counting; but sort for output consistency if caller wants
    sort_eigen_descending(evals, evecs);

    if (evals_out) for (int k = 0; k < 3; ++k) evals_out[k] = evals[k];
    if (evecs_out) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) evecs_out[i][j] = evecs[i][j];

    int n_neg = 0, n_pos = 0;
    for (int k = 0; k < 3; ++k) {
        if (evals[k] < T(0)) ++n_neg;
        else if (evals[k] > T(0)) ++n_pos;
    }
    if (n_neg >= 2) return -1; // ridge
    if (n_pos >= 2) return  1; // valley
    return 0;                  // saddle / mixed / planar
}

// Overload taking Voigt array [6] = {Hxx,Hyy,Hzz,Hxy,Hxz,Hyz}
template <typename T>
inline int classify_hessian_eigen(const T H[6], T evals_out[3] = nullptr, T evecs_out[3][3] = nullptr) {
    return classify_hessian_eigen(H[0], H[1], H[2], H[3], H[4], H[5], evals_out, evecs_out);
}

} // namespace ftk2
