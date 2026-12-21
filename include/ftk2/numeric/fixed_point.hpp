#pragma once
// ============================================================================
// ftk2::FixedPoint — unified fixed-point / quantization abstraction
//
// Milestone 4 — Robust Fixed-Point Arithmetic (scaffold/design phase).
//
// Replaces the scattered hard-coded SoS quantization (scale 1e6 / QUANT_SCALE
// = 1<<20) with a single parameterized type so that predicates, SoS, and the
// ExactPV integer pipeline share one definition of "quantize".
//
// Design goals
//   - No floating-point *logic* in predicates: FixedPoint stores an integer
//     raw value; conversion to/from double is explicit (quantize/dequantize).
//   - Integer-only comparison and sign: predicates call FixedPoint::sign()
//     or compare raw integers, never float thresholds.
//   - Composable scales: different subsystems (SoS vs ExactPV tri vs tet) can
//     instantiate different ScaleBits while reusing the same API.
//   - GPU-compatible: all operations are FTK_HOST_DEVICE.
//   - Odd-T count is never silently tolerated — FixedPoint itself does not
//     hide topology bugs; it only provides exact sign/ordering primitives.
//
// Relationship to existing code
//   SoS Q=1e6  ≈ 2^20 = 1,048,576  →  FixedPoint<int64_t, 20>  (SoS / tri)
//   Tet Q=2^16 = 65,536            →  FixedPoint<int64_t, 16>  (tet)
//   The old `quant()` / `quant_tet()` helpers become thin wrappers around
//   FixedPoint<...,20>::quantize() / FixedPoint<...,16>::quantize().
//
// Full migration plan: see docs/FIXED_POINT_DESIGN.md
// ============================================================================

#include <cstdint>
#include <cmath>
#include <limits>
#include <type_traits>

#ifndef FTK_HOST_DEVICE
#ifdef __CUDACC__
#define FTK_HOST_DEVICE __host__ __device__
#else
#define FTK_HOST_DEVICE
#endif
#endif

namespace ftk2 {

// ---------------------------------------------------------------------------
// pvs_llround — shared rounding helper (avoids pulling <cmath> llround into
// device code where it may be unavailable).
// ---------------------------------------------------------------------------
FTK_HOST_DEVICE inline int64_t fp_llround(double x) {
    return static_cast<int64_t>(x >= 0.0 ? x + 0.5 : x - 0.5);
}

// ---------------------------------------------------------------------------
// FixedPoint<Storage, ScaleBits>
//   Storage   : underlying signed integer type (int32_t / int64_t / __int128)
//   ScaleBits : number of fractional bits; scale = 2^ScaleBits
//
// The real value represented is  raw / 2^ScaleBits.
// ---------------------------------------------------------------------------
template <typename Storage = int64_t, int ScaleBits = 20>
struct FixedPoint {
    static_assert(std::is_integral<Storage>::value && std::is_signed<Storage>::value,
                  "FixedPoint Storage must be a signed integral type");
    static_assert(ScaleBits >= 0 && ScaleBits < 62,
                  "ScaleBits must be in [0, 62) to keep scale in int64_t range");

    using storage_type = Storage;
    static constexpr int  kScaleBits = ScaleBits;
    static constexpr int64_t kScale = int64_t(1) << ScaleBits;
    static constexpr double  kScaleInv = 1.0 / static_cast<double>(kScale);
    // Approximate decimal scale (for diagnostics only, never used in predicates)
    static constexpr double  kDecimalScaleApprox = static_cast<double>(kScale);

    Storage raw = 0; // quantized integer: real_value * 2^ScaleBits

    // --- construction -------------------------------------------------------
    FTK_HOST_DEVICE FixedPoint() = default;
    FTK_HOST_DEVICE explicit FixedPoint(Storage r) : raw(r) {}

    // --- quantization / dequantization --------------------------------------
    // quantize: double → FixedPoint  (round to nearest)
    FTK_HOST_DEVICE static FixedPoint quantize(double x) {
        return FixedPoint(static_cast<Storage>(fp_llround(x * static_cast<double>(kScale))));
    }
    // dequantize: FixedPoint → double  (exact division by power of two)
    FTK_HOST_DEVICE double dequantize() const {
        return static_cast<double>(raw) * kScaleInv;
    }
    // Convenience alias matching old API names
    FTK_HOST_DEVICE static FixedPoint from_double(double x) { return quantize(x); }
    FTK_HOST_DEVICE double to_double() const { return dequantize(); }

    // --- sign / comparison (integer-only, no float) -------------------------
    FTK_HOST_DEVICE int sign() const {
        if (raw > 0) return 1;
        if (raw < 0) return -1;
        return 0;
    }
    // SoS tie-break: when raw==0, use index parity for deterministic sign
    FTK_HOST_DEVICE int sign_sos(uint64_t index) const {
        if (raw > 0) return 1;
        if (raw < 0) return -1;
        return (index % 2 == 0) ? 1 : -1;
    }

    FTK_HOST_DEVICE bool operator==(const FixedPoint& o) const { return raw == o.raw; }
    FTK_HOST_DEVICE bool operator!=(const FixedPoint& o) const { return raw != o.raw; }
    FTK_HOST_DEVICE bool operator< (const FixedPoint& o) const { return raw <  o.raw; }
    FTK_HOST_DEVICE bool operator<=(const FixedPoint& o) const { return raw <= o.raw; }
    FTK_HOST_DEVICE bool operator> (const FixedPoint& o) const { return raw >  o.raw; }
    FTK_HOST_DEVICE bool operator>=(const FixedPoint& o) const { return raw >= o.raw; }

    // --- arithmetic (stubs — promote to wider type where needed) -----------
    // Addition / subtraction stay in the same scale (exact).
    FTK_HOST_DEVICE FixedPoint operator+(const FixedPoint& o) const { return FixedPoint(raw + o.raw); }
    FTK_HOST_DEVICE FixedPoint operator-(const FixedPoint& o) const { return FixedPoint(raw - o.raw); }
    FTK_HOST_DEVICE FixedPoint operator-() const { return FixedPoint(-raw); }
    FTK_HOST_DEVICE FixedPoint& operator+=(const FixedPoint& o) { raw += o.raw; return *this; }
    FTK_HOST_DEVICE FixedPoint& operator-=(const FixedPoint& o) { raw -= o.raw; return *this; }

    // Multiplication: (a*2^-S) * (b*2^-S) = (a*b)*2^-2S → need rescale.
    // Returns raw product in __int128 scale; caller must decide truncation.
    // Scaffold: provide exact widened product; rescaling policy is TODO.
    FTK_HOST_DEVICE __int128 widened_product(const FixedPoint& o) const {
        return static_cast<__int128>(raw) * static_cast<__int128>(o.raw);
    }
    // Multiply returning FixedPoint with rounding (shifts right by ScaleBits)
    FTK_HOST_DEVICE FixedPoint mul(const FixedPoint& o) const {
        __int128 p = widened_product(o);
        // Round-to-nearest before shifting
        __int128 adj = (p >= 0) ? (__int128(1) << (ScaleBits - 1)) : -(__int128(1) << (ScaleBits - 1));
        p = (p + adj) >> ScaleBits;
        return FixedPoint(static_cast<Storage>(p));
    }

    // --- determinant helpers (integer-exact) --------------------------------
    // 2×2 determinant of FixedPoint values — result is __int128 in units of
    // scale^2 (i.e. real_det * 2^(2*ScaleBits)).
    FTK_HOST_DEVICE static __int128 det2_raw(const FixedPoint& a, const FixedPoint& b,
                                             const FixedPoint& c, const FixedPoint& d) {
        return static_cast<__int128>(a.raw) * static_cast<__int128>(d.raw)
             - static_cast<__int128>(b.raw) * static_cast<__int128>(c.raw);
    }
    FTK_HOST_DEVICE static int det2_sign(const FixedPoint& a, const FixedPoint& b,
                                         const FixedPoint& c, const FixedPoint& d) {
        __int128 det = det2_raw(a, b, c, d);
        if (det > 0) return 1;
        if (det < 0) return -1;
        return 0;
    }

    // --- overflow / range diagnostics ---------------------------------------
    // Maximum |double| that quantizes without overflow of Storage.
    static constexpr double max_representable() {
        return static_cast<double>(std::numeric_limits<Storage>::max()) * kScaleInv;
    }
    FTK_HOST_DEVICE static bool quantizable(double x) {
        double q = x * static_cast<double>(kScale);
        return q >= static_cast<double>(std::numeric_limits<Storage>::min()) &&
               q <= static_cast<double>(std::numeric_limits<Storage>::max());
    }
};

// ---------------------------------------------------------------------------
// Common aliases — mirror the two quantization regimes currently in the
// codebase so call-sites can migrate incrementally.
// ---------------------------------------------------------------------------
using FixedPointSoS = FixedPoint<int64_t, 20>; // SoS + ExactPV triangle (Q≈1e6)
using FixedPointTet = FixedPoint<int64_t, 16>; // ExactPV tetrahedron (Q=65536)
using FixedPoint32  = FixedPoint<int32_t, 16>; // compact 32-bit variant (future)

// ---------------------------------------------------------------------------
// Free-function quantize helpers — drop-in replacements for the old
// quant() / quant_tet() in parallel_vector_solver.hpp.  Kept here so new
// code can include only fixed_point.hpp.
// ---------------------------------------------------------------------------
FTK_HOST_DEVICE inline int64_t quantize_sos(double x) {
    return FixedPointSoS::quantize(x).raw;
}
FTK_HOST_DEVICE inline int64_t quantize_tet(double x) {
    return FixedPointTet::quantize(x).raw;
}

// ---------------------------------------------------------------------------
// FixedPointSoS::sign_with_sos — convenience for predicate SoS tie-breaking
// ---------------------------------------------------------------------------
FTK_HOST_DEVICE inline int fixed_sign_sos(double v, uint64_t index) {
    auto fp = FixedPointSoS::quantize(v);
    return fp.sign_sos(index);
}
FTK_HOST_DEVICE inline int fixed_det2_sign_sos(double a, double b, double c, double d,
                                               uint64_t i0, uint64_t i1) {
    auto qa = FixedPointSoS::quantize(a);
    auto qb = FixedPointSoS::quantize(b);
    auto qc = FixedPointSoS::quantize(c);
    auto qd = FixedPointSoS::quantize(d);
    __int128 det = FixedPointSoS::det2_raw(qa, qb, qc, qd);
    if (det > 0) return 1;
    if (det < 0) return -1;
    if (i0 < i1) return 1;
    if (i0 > i1) return -1;
    return 0;
}

} // namespace ftk2
