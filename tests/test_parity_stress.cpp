#include <ftk2/numeric/parallel_vector_solver.hpp>
#include <iostream>
#include <cstdint>

using namespace ftk2;

static int total_tests = 0;
static int passed_tests = 0;
static int failed_tests = 0;

#define ASSERT_EQ(a,b) do { total_tests++; if ((a)==(b)) { passed_tests++; } else { failed_tests++; std::cerr << "FAILED: " << #a << " == " << #b << " got " << (long long)(a) << " exp " << (long long)(b) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } } while(0)
#define ASSERT_TRUE(c) do { total_tests++; if (c) { passed_tests++; } else { failed_tests++; std::cerr << "FAILED: " << #c << " at " << __FILE__ << ":" << __LINE__ << std::endl; } } while(0)

// 2000 random tets, seed 12345, values [-10,10], even T count; odd is bug
void test_tet_parity_stress_2000() {
    std::cout << "  tet_parity_stress_2000 (seed 12345, 2000 random tets, even T; odd is bug)" << std::endl;
    uint32_t state = 12345u;
    auto rand_int = [&]() -> int {
        state = state * 1664525u + 1013904223u;
        return (int)(state % 21) - 10; // -10..10
    };

    int n_odd = 0;
    int n_total_nonzero = 0;
    int max_T = 0;
    int n_pairs_mismatch = 0;

    for (int trial=0; trial<2000; ++trial) {
        int Vi[4][3], Wi[4][3];
        __int128 V[4][3], W[4][3];
        for (int i=0;i<4;i++) for(int j=0;j<3;j++) {
            Vi[i][j]=rand_int();
            Wi[i][j]=rand_int();
            V[i][j]=(__int128)Vi[i][j];
            W[i][j]=(__int128)Wi[i][j];
        }
        __int128 Q[4], P[4][4];
        compute_tet_QP_i128(V, W, Q, P);
        ExactPV2Result r = solve_pv_tet_v2(Q, P);

        if (r.n_punctures % 2 != 0) {
            n_odd++;
            std::cerr << "  odd T at trial " << trial << " T=" << r.n_punctures
                      << " V=" << Vi[0][0] << "," << Vi[0][1] << "," << Vi[0][2]
                      << " ..." << std::endl;
        }
        if (r.n_punctures > 0) n_total_nonzero++;
        if (r.n_punctures > max_T) max_T = r.n_punctures;
        if (r.n_punctures %2==0 && r.n_punctures>0) {
            if (r.n_pairs *2 != r.n_punctures) {
                n_pairs_mismatch++;
            }
        }
        if (r.n_punctures > ExactPV2Result::MAX_PUNCTURES) {
            std::cerr << "  T exceeds MAX_PUNCTURES at trial " << trial << std::endl;
            n_odd++;
        }
    }

    std::cout << "    max T=" << max_T << " nonzero=" << n_total_nonzero
              << " pair_mismatch=" << n_pairs_mismatch
              << " odd_bugs=" << n_odd << std::endl;
    ASSERT_EQ(n_odd, 0);
    ASSERT_TRUE(n_total_nonzero > 100);
    ASSERT_TRUE(max_T >= 2);
}

int main() {
    std::cout << "=== parity stress ===" << std::endl;
    test_tet_parity_stress_2000();
    std::cout << "\n========================================" << std::endl;
    std::cout << "Total: " << total_tests << " Passed: " << passed_tests << " Failed: " << failed_tests << std::endl;
    if (failed_tests) std::cout << "SOME TESTS FAILED — odd T count is always a bug!" << std::endl;
    else std::cout << "ALL TESTS PASSED" << std::endl;
    return failed_tests ? 1 : 0;
}
