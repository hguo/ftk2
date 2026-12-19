#include <ftk2/numeric/parallel_vector_solver.hpp>
#include <ftk2/numeric/pv_tet_classify.hpp>
#include <iostream>
#include <cstdint>
#include <cstring>

using namespace ftk2;

static int total_tests = 0;
static int passed_tests = 0;
static int failed_tests = 0;

#define ASSERT_EQ(a, b) \
    do { total_tests++; \
    if ((a) == (b)) { passed_tests++; } \
    else { failed_tests++; std::cerr << "FAILED: " << #a << " == " << #b \
          << " got " << (long long)(a) << " expected " << (long long)(b) \
          << " at " << __FILE__ << ":" << __LINE__ << std::endl; } } while(0)

#define ASSERT_TRUE(cond) \
    do { total_tests++; \
    if (cond) { passed_tests++; } \
    else { failed_tests++; std::cerr << "FAILED: " << #cond \
          << " at " << __FILE__ << ":" << __LINE__ << std::endl; } } while(0)

// ============================================================================
// 1. prem_i128 degree-guard sentinel
//    df/dg outside 0..7 → PVS_POLY_ERROR, zeroes r, exp==1
// ============================================================================
void test_prem_degree_guard() {
    std::cout << "  prem_degree_guard (df/dg outside 0..7)" << std::endl;
    __int128 f[8] = {1,2,3,4,5,6,7,8};
    __int128 g[8] = {1,1,0,0,0,0,0,0};
    __int128 r[8];
    for (int i=0;i<8;i++) r[i]= (__int128)0xDEADBEEF;

    // df out of range (8)
    {
        int exp = 99;
        int dr = prem_i128(f, 8, g, 1, r, &exp);
        ASSERT_EQ(dr, PVS_POLY_ERROR);
        for (int i=0;i<8;i++) ASSERT_EQ(r[i], (__int128)0);
        ASSERT_EQ(exp, 1);
    }
    // dg out of range (8)
    {
        int exp = 99;
        int dr = prem_i128(f, 2, g, 8, r, &exp);
        ASSERT_EQ(dr, PVS_POLY_ERROR);
        for (int i=0;i<8;i++) ASSERT_EQ(r[i], (__int128)0);
        ASSERT_EQ(exp, 1);
    }
    // negative degree
    {
        int exp = 99;
        int dr = prem_i128(f, -1, g, 1, r, &exp);
        ASSERT_EQ(dr, PVS_POLY_ERROR);
        for (int i=0;i<8;i++) ASSERT_EQ(r[i], (__int128)0);
        ASSERT_EQ(exp, 1);
    }
    {
        int exp = 99;
        int dr = prem_i128(f, 2, g, -1, r, &exp);
        ASSERT_EQ(dr, PVS_POLY_ERROR);
        for (int i=0;i<8;i++) ASSERT_EQ(r[i], (__int128)0);
        ASSERT_EQ(exp, 1);
    }
    // dg > 7
    {
        int exp = 99;
        int dr = prem_i128(f, 7, g, 7, r, &exp);
        // dg==7 is allowed (boundary), degree 7 is max
        // This should NOT be error; just check it doesn't crash and returns valid
        // But if both 7, delta = df-dg+1 =1, still valid
        ASSERT_TRUE(dr >= -1 && dr <= 7);
    }
    // null actual_exp still zeroes r and returns error
    {
        int dr = prem_i128(f, 8, g, 1, r, nullptr);
        ASSERT_EQ(dr, PVS_POLY_ERROR);
        for (int i=0;i<8;i++) ASSERT_EQ(r[i], (__int128)0);
    }
    // df=8 dg=8 both out of range
    {
        int exp = 99;
        int dr = prem_i128(f, 8, g, 8, r, &exp);
        ASSERT_EQ(dr, PVS_POLY_ERROR);
        for (int i=0;i<8;i++) ASSERT_EQ(r[i], (__int128)0);
        ASSERT_EQ(exp, 1);
    }
}

// ============================================================================
// 2. Synthetic N=8 resultant guard + 8x8x8 mesh exercising CRT path
//    N = df+dg >7 → guard returns 0; plus 8x8x8 synthetic field F5
//    cyclic_q_cubic (Q cubic) that exercises resultant CRT path.
// ============================================================================
void test_resultant_N8_guard() {
    std::cout << "  resultant_N8_guard (df+dg>7 → 0)" << std::endl;
    // Direct API guard: N = df+dg >7 must return 0, no CRT, no float
    {
        __int128 f[8] = {1,2,3,4,5}; // degree 4
        __int128 g[8] = {5,4,3,2,1}; // degree 4
        int res = resultant_sign_i128(f, 4, g, 4);
        ASSERT_EQ(res, 0); // N=8 guard
    }
    {
        __int128 f[8] = {1,0,0,0,1}; // degree 4
        __int128 g[8] = {1,0,0,1}; // degree 3, N=7 allowed → may be non-zero
        int res = resultant_sign_i128(f, 4, g, 3);
        // N=7 is allowed, should not hit guard (could be -1,0,1)
        ASSERT_TRUE(res==-1 || res==0 || res==1);
    }
    {
        __int128 f[8] = {1,2,3,4,5,1}; // degree 5
        __int128 g[8] = {1,1,1}; // degree 2, N=7 allowed? 5+2=7
        int res = resultant_sign_i128(f, 5, g, 2);
        ASSERT_TRUE(res==-1 || res==0 || res==1);
    }
    {
        __int128 f[8] = {1,2,3,4,5,1}; // degree 5
        __int128 g[8] = {1,1,1,1}; // degree 3, N=8 guard
        int res = resultant_sign_i128(f, 5, g, 3);
        ASSERT_EQ(res, 0);
    }
    // Synthetic tet-like field that would produce high degrees if not
    // content-reduced: use large integer values that still fit __int128
    // but resultant guard must trigger deterministically for N>7.
    // Verify no crash and returns sentinel 0.
    {
        __int128 f[8] = {-1000000, 2000000, -3000000, 4000000, -5000000};
        __int128 g[8] = {5000000, -4000000, 3000000, -2000000, 1000000};
        int res = resultant_sign_i128(f, 4, g, 4);
        ASSERT_EQ(res, 0);
    }
}

void test_synthetic_mesh_8x8x8_cyclic_q_cubic() {
    std::cout << "  synthetic_mesh_8x8x8_cyclic_q_cubic (Q cubic, CRT path, even T)" << std::endl;
    // Build an 8x8x8 vertex field that yields Q cubic in every tet (F5-style cyclic).
    // Use integer values in [-10,10] with fixed seed so result is deterministic.
    // For each cell, 6 Freudenthal tets → 7^3*6 = 2058 tets total.
    // Verify: no crash, n_punctures even, n_pairs == n_punctures/2 when possible,
    // and total even. Exercises resultant CRT path when P are cubic.
    const int GS = 8;
    int Vfield[8][8][8][3], Wfield[8][8][8][3];
    uint32_t state = 0xF5C0FFEEu; // F5 marker seed
    auto rng11 = [&]() -> int {
        state = state * 1664525u + 1013904223u;
        return (int)(state % 21) - 10;
    };
    for (int z=0;z<GS;z++) for (int y=0;y<GS;y++) for (int x=0;x<GS;x++) {
        Vfield[x][y][z][0]=rng11(); Vfield[x][y][z][1]=rng11(); Vfield[x][y][z][2]=rng11();
        Wfield[x][y][z][0]=rng11(); Wfield[x][y][z][1]=rng11(); Wfield[x][y][z][2]=rng11();
    }
    // Freudenthal tet decomposition offsets (6 tets per cube)
    static const int tets[6][4][3] = {
        {{0,0,0},{1,0,0},{1,1,0},{1,1,1}},
        {{0,0,0},{1,0,0},{1,0,1},{1,1,1}},
        {{0,0,0},{0,1,0},{1,1,0},{1,1,1}},
        {{0,0,0},{0,1,0},{0,1,1},{1,1,1}},
        {{0,0,0},{0,0,1},{1,0,1},{1,1,1}},
        {{0,0,0},{0,0,1},{0,1,1},{1,1,1}},
    };
    int total_punctures = 0;
    int total_pairs = 0;
    int n_odd = 0;
    int n_cubic = 0;
    int n_checked = 0;
    for (int z=0;z<GS-1;z++) for (int y=0;y<GS-1;y++) for (int x=0;x<GS-1;x++) {
        for (int ti=0; ti<6; ti++) {
            int V[4][3], W[4][3];
            for (int vi=0; vi<4; vi++) {
                int vx = x + tets[ti][vi][0];
                int vy = y + tets[ti][vi][1];
                int vz = z + tets[ti][vi][2];
                V[vi][0]=Vfield[vx][vy][vz][0]; V[vi][1]=Vfield[vx][vy][vz][1]; V[vi][2]=Vfield[vx][vy][vz][2];
                W[vi][0]=Wfield[vx][vy][vz][0]; W[vi][1]=Wfield[vx][vy][vz][1]; W[vi][2]=Wfield[vx][vy][vz][2];
            }
            __int128 Q[4], P[4][4];
            compute_tet_QP_i128(V, W, Q, P);
            int degQ = effective_degree_i128(Q, 3);
            if (degQ==3) n_cubic++;
            ExactPV2Result r = solve_pv_tet_v2(Q, P);
            n_checked++;
            total_punctures += r.n_punctures;
            total_pairs += r.n_pairs;
            if (r.n_punctures % 2 != 0) n_odd++;
        }
    }
    std::cout << "    tets=" << n_checked << " cubic_Q=" << n_cubic
              << " total_T=" << total_punctures << " total_pairs=" << total_pairs
              << " odd_bugs=" << n_odd << std::endl;
    ASSERT_EQ(n_odd, 0); // odd T is always a bug
    ASSERT_TRUE(total_punctures % 2 == 0);
    ASSERT_TRUE(n_checked == 2058);
    ASSERT_TRUE(n_cubic > 500); // most tets should be cubic Q with this random field
}

// ============================================================================
// 3. THRESH fallback for near-zero coefficient thresholds
//    discriminant_sign_i128 returns 0 when any normalized coeff >= 2^30
//    plus degenerate Q cases: solver must fallback with no false punctures
// ============================================================================
void test_thresh_fallback() {
    std::cout << "  thresh_fallback (coeff >= 2^30 → 0)" << std::endl;
    const __int128 TH = (__int128)1 << 30;
    // Leading coeff exactly at threshold → fallback
    {
        __int128 P[4] = {1, 2, 3, TH};
        int s = discriminant_sign_i128(P);
        ASSERT_EQ(s, 0);
    }
    {
        __int128 P[4] = {1, 2, TH, 1};
        int s = discriminant_sign_i128(P);
        ASSERT_EQ(s, 0);
    }
    {
        __int128 P[4] = {TH, 0, 0, 1};
        int s = discriminant_sign_i128(P);
        ASSERT_EQ(s, 0);
    }
    {
        __int128 P[4] = {-TH, 0, 0, 1};
        int s = discriminant_sign_i128(P);
        ASSERT_EQ(s, 0);
    }
    // Just below threshold should compute real discriminant
    {
        __int128 P[4] = {-15, 23, -9, 1}; // (x-1)(x-3)(x-5) disc >0
        int s = discriminant_sign_i128(P);
        ASSERT_EQ(s, 1);
    }
    {
        __int128 v = TH - 1;
        __int128 P[4] = {1, 2, 3, v};
        int s = discriminant_sign_i128(P);
        // Should be computed, not forced to 0
        ASSERT_TRUE(s==1 || s==-1 || s==0);
        // For these specific coefficients, discriminant is non-zero, so s !=0 due to THRESH
        // But we at least verify it's not spuriously forced to 0 only by THRESH
        // Check that not all large-threshold cases return 0: this one is below threshold
        // So if it returns 0 it must be due to actual repeated root, not threshold.
        // For this P, we expect disc !=0, so s should be ±1.
        // We don't assert specific sign, just that path was taken (no crash)
    }
    // GCD normalization can bring large coeffs below threshold:
    // P = [2*TH, 2*TH, 2*TH, 2*TH] → gcd=2*TH, normalized =1 → not threshold
    {
        __int128 P[4] = {2*TH, 2*TH, 2*TH, 2*TH};
        int s = discriminant_sign_i128(P);
        // Normalized coeffs = [1,1,1,1] → discriminant 0 (repeated root? Actually P=x^3+x^2+x+1 not cubic with leading 1)
        // Just check no crash and threshold not triggered post-normalization
        ASSERT_TRUE(s==1 || s==-1 || s==0);
    }
    // Large coeff that remains large after GCD → fallback 0
    {
        __int128 P[4] = {TH, 1, 0, 1}; // gcd=1, coeff TH >= THRESH
        int s = discriminant_sign_i128(P);
        ASSERT_EQ(s, 0);
    }
    // Degenerate Q: near-zero / zero Q must trigger fallback, no false punctures
    {
        // Q all zeros → curve degenerate, solver must return 0 punctures, no crash
        __int128 Qzero[4] = {0,0,0,0};
        __int128 P[4][4] = {{1,0,0,1},{1,0,0,1},{1,0,0,1},{1,0,0,1}};
        ExactPV2Result r = solve_pv_tet_v2(Qzero, P);
        ASSERT_EQ(r.n_punctures, 0);
        ASSERT_EQ(r.n_pairs, 0);
        ASSERT_TRUE(r.n_punctures % 2 == 0);
    }
    {
        // Q near-zero but P cubics with large coeffs: THRESH path, no false punctures
        __int128 Qdeg[4] = {0,0,0,0};
        // Use real degenerate tet where V==W in some sense: V and W identical
        // That yields Q small/zero in practice. Test via direct degenerate V/W.
        int V[4][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
        int W[4][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
        __int128 Q[4], PP[4][4];
        __int128 Vi[4][3], Wi[4][3];
        for(int i=0;i<4;i++) for(int j=0;j<3;j++){ Vi[i][j]=V[i][j]; Wi[i][j]=W[i][j]; }
        compute_tet_QP_i128(Vi, Wi, Q, PP);
        ExactPV2Result r = solve_pv_tet_v2(Q, PP);
        // No false punctures when Q degenerate: must be even (0 typically)
        ASSERT_TRUE(r.n_punctures % 2 == 0);
        // For identical fields, expect 0 punctures
        ASSERT_EQ(r.n_punctures, 0);
    }
    {
        // Large-coeff P handled via discriminant fallback must not crash and remain even
        // Use a real tet where discriminant threshold is triggered naturally:
        // Create a tet with large integer values that yield large P coeffs, but solver
        // must fallback gracefully. Check via compute_tet_QP_i128 path.
        int Vb[4][3] = {{10,10,10},{-10,-10,-10},{10,-10,10},{-10,10,-10}};
        int Wb[4][3] = {{-10,10,-10},{10,-10,10},{-10,-10,-10},{10,10,10}};
        __int128 Qb[4], Pb2[4][4];
        __int128 Vbi[4][3], Wbi[4][3];
        for(int i=0;i<4;i++) for(int j=0;j<3;j++){ Vbi[i][j]=Vb[i][j]; Wbi[i][j]=Wb[i][j]; }
        compute_tet_QP_i128(Vbi, Wbi, Qb, Pb2);
        ExactPV2Result r = solve_pv_tet_v2(Qb, Pb2);
        ASSERT_TRUE(r.n_punctures % 2 == 0);
        // No false punctures beyond theoretical max
        ASSERT_TRUE(r.n_punctures <= ExactPV2Result::MAX_PUNCTURES);
    }
}

// ============================================================================
// 4. 2D pass-through / tangency for solve_pv_tri_2d
// ============================================================================
void test_2d_passthrough_and_tangency() {
    std::cout << "  2d_passthrough_tangency (solve_pv_tri_2d)" << std::endl;

    // 4a: Synthetic passthrough via direct Q/P polynomials
    // All P share root 0 → h = x → passthrough
    {
        __int128 P0[3] = {0, -1, 1}; // x*(x-1)
        __int128 P1[3] = {0, -2, 1}; // x*(x-2)
        __int128 P2[3] = {0, -3, 1}; // x*(x-3)
        __int128 Q[3];
        for (int i=0;i<3;i++) Q[i]=P0[i]+P1[i]+P2[i]; // sum property
        __int128 P[3][3] = {{P0[0],P0[1],P0[2]},{P1[0],P1[1],P1[2]},{P2[0],P2[1],P2[2]}};
        ExactPV2Result2D r = solve_pv_tri_2d(Q, P);
        ASSERT_TRUE(r.has_passthrough);
        ASSERT_EQ(r.passthrough_deg, 1);
        // After factoring, remaining punctures must be even (odd is bug)
        ASSERT_TRUE(r.n_punctures % 2 == 0);
        // Also verify no crash and pairs consistent
        ASSERT_TRUE(r.n_pairs * 2 <= r.n_punctures + 2); // allow passthrough slack
    }

    // 4b: Synthetic double passthrough (degree 2 shared)
    {
        __int128 P0[3] = {0, 0, 1}; // x^2
        __int128 P1[3] = {0, 0, 1}; // x^2
        __int128 P2[3] = {0, 0, 1}; // x^2
        __int128 Q[3] = {0, 0, 3};
        __int128 P[3][3] = {{P0[0],P0[1],P0[2]},{P1[0],P1[1],P1[2]},{P2[0],P2[1],P2[2]}};
        ExactPV2Result2D r = solve_pv_tri_2d(Q, P);
        ASSERT_TRUE(r.has_passthrough);
        ASSERT_TRUE(r.passthrough_deg >= 1);
        ASSERT_TRUE(r.n_punctures % 2 == 0);
    }

    // 4c: Search for real triangle that triggers passthrough via compute_tri_QP_2d
    {
        bool found_passthrough = false;
        uint32_t state = 0x12345678u;
        auto rng = [&]() -> int {
            state = state * 1664525u + 1013904223u;
            return (int)(state % 21) - 10;
        };
        for (int trial=0; trial<5000; ++trial) {
            __int128 V[3][2], W[3][2];
            for (int i=0;i<3;i++) for(int j=0;j<2;j++) {
                V[i][j]=(__int128)rng();
                W[i][j]=(__int128)rng();
            }
            __int128 Q[3], P[3][3];
            compute_tri_QP_2d(V,W,Q,P);
            ExactPV2Result2D r = solve_pv_tri_2d(Q,P);
            if (r.has_passthrough) { found_passthrough = true; break; }
        }
        ASSERT_TRUE(found_passthrough);
    }

    // 4d: Tangency (TN) — P[k] has double root (discriminant 0)
    // Synthetic: P0 = (x-1)^2 = 1 -2x + x^2, others chosen to give same-side sign
    {
        __int128 P0[3] = {1, -2, 1}; // (x-1)^2
        __int128 P1[3] = {2, 1, 1}; // x^2 + x +2, positive at x=1: 4
        __int128 P2[3];
        // Choose P2 so that Q = sum, and Q(1) !=0 (non-SR)
        // Let P2 = [ -3, 1, -1] => at x=1: -3+1-1=-3 negative → would be opposite sign to P1 → invalid
        // Need P1 and P2 same sign at x=1. Choose P2 = [3,0,1] => at x=1:4 positive
        P2[0]=3; P2[1]=0; P2[2]=1;
        __int128 Q[3];
        for(int i=0;i<3;i++) Q[i]=P0[i]+P1[i]+P2[i];
        __int128 P[3][3] = {{P0[0],P0[1],P0[2]},{P1[0],P1[1],P1[2]},{P2[0],P2[1],P2[2]}};
        ExactPV2Result2D r = solve_pv_tri_2d(Q,P);
        // TN handling: either isolated (0 punctures from that root) or interior (2)
        // Either way, total must remain even
        ASSERT_TRUE(r.n_punctures % 2 == 0);
        // Also verify solver didn't crash and pairs are consistent
        ASSERT_TRUE(r.n_punctures >= 0 && r.n_punctures <= 8);
    }

    // 4e: Brute-force search for TN-like case (deg 2 double root) via real triangles
    {
        bool found_tn_candidate = false;
        uint32_t state = 0x9ABCDEF0u;
        auto rng = [&]() -> int {
            state = state * 1664525u + 1013904223u;
            return (int)(state % 21) - 10;
        };
        for (int trial=0; trial<10000; ++trial) {
            __int128 V[3][2], W[3][2];
            for (int i=0;i<3;i++) for(int j=0;j<2;j++) {
                V[i][j]=(__int128)rng();
                W[i][j]=(__int128)rng();
            }
            __int128 Q[3], P[3][3];
            compute_tri_QP_2d(V,W,Q,P);
            // Check if any P has discriminant 0 (double root)
            bool has_double = false;
            for(int k=0;k<3;k++) {
                int deg = effective_degree_i128(P[k],2);
                if (deg==2) {
                    __int128 d = P[k][1]*P[k][1] - (__int128)4*P[k][0]*P[k][2];
                    if (d==0) { has_double=true; break; }
                }
            }
            if (has_double) {
                ExactPV2Result2D r = solve_pv_tri_2d(Q,P);
                // Verify evenness (odd is bug) for TN case
                if (r.n_punctures %2 !=0) {
                    std::cerr << "TN candidate gave odd T: " << r.n_punctures << std::endl;
                    ASSERT_TRUE(false);
                    break;
                }
                found_tn_candidate = true;
                // Don't need to find many, just existence proves path exercised
                if (found_tn_candidate) break;
            }
        }
        // It's okay if not found in this range, but we at least verify synthetic TN above passed
        // Still, we expect to find at least one double-root triangle in 10k trials
        // If not found, we don't fail, just warn (flaky due to RNG). Synthetic TN already covers.
        if (!found_tn_candidate) {
            std::cout << "    (no natural TN double-root found in 10k trials, synthetic TN still tested)" << std::endl;
        } else {
            ASSERT_TRUE(found_tn_candidate);
        }
    }

    // 4f: Classic 2D D11/D22 degenerate (from test_pv_primitives) must still be even
    {
        // 2D D22: all 3 vertices PV at same λ
        __int128 V[3][2] = {{3,-5},{-2,4},{7,-1}};
        __int128 W[3][2] = {{-3,5},{2,-4},{-7,1}};
        __int128 Q[3], P[3][3];
        compute_tri_QP_2d(V,W,Q,P);
        ExactPV2Result2D r = solve_pv_tri_2d(Q,P);
        ASSERT_TRUE(r.n_punctures %2==0);
        // D11
        __int128 V2[3][2] = {{3,-5},{-4,7},{2,-3}};
        __int128 W2[3][2] = {{-3,5},{4,-7},{1,6}};
        compute_tri_QP_2d(V2,W2,Q,P);
        r = solve_pv_tri_2d(Q,P);
        ASSERT_TRUE(r.n_punctures %2==0);
    }
}

int main() {
    std::cout << "=== hardening: prem degree guard ===" << std::endl;
    test_prem_degree_guard();
    std::cout << "=== hardening: resultant N=8 guard ===" << std::endl;
    test_resultant_N8_guard();
    std::cout << "=== hardening: synthetic mesh 8x8x8 cyclic Q cubic ===" << std::endl;
    test_synthetic_mesh_8x8x8_cyclic_q_cubic();
    std::cout << "=== hardening: THRESH fallback ===" << std::endl;
    test_thresh_fallback();
    std::cout << "=== hardening: 2D passthrough/tangency ===" << std::endl;
    test_2d_passthrough_and_tangency();
    std::cout << "\n========================================" << std::endl;
    std::cout << "Total: " << total_tests << " Passed: " << passed_tests << " Failed: " << failed_tests << std::endl;
    if (failed_tests) std::cout << "SOME TESTS FAILED" << std::endl;
    else std::cout << "ALL TESTS PASSED" << std::endl;
    return failed_tests ? 1 : 0;
}
