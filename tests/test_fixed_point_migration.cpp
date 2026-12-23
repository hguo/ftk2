#include <iostream>
#include <cassert>
#include <cmath>
#include <ftk2/numeric/fixed_point.hpp>
#include <ftk2/numeric/parallel_vector_solver.hpp>
#include <ftk2/core/sos.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/orientation.hpp>
using namespace ftk2;
static int total = 0, passed = 0;
#define ASSERT_TRUE(...) do { ++total; if ((__VA_ARGS__)) ++passed; else std::cerr << "FAIL " << #__VA_ARGS__ << " at " << __FILE__ << ":" << __LINE__ << "\n"; } while(0)
#define ASSERT_EQ(a,b) do { ++total; if ((a)==(b)) ++passed; else std::cerr << "FAIL ASSERT_EQ(" << #a << "," << #b << ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << "\n"; } while(0)
#define ASSERT_NEAR(a,b,eps) do { ++total; if (std::abs((double)(a)-(double)(b)) <= (eps)) ++passed; else std::cerr << "FAIL ASSERT_NEAR(" << #a << "," << #b << ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << "\n"; } while(0)
void test_scale_constants() {
    std::cout << "[scale constants]\n";
    ASSERT_EQ(QUANT_BITS, 20);
    ASSERT_EQ(QUANT_BITS_TET, 16);
    ASSERT_EQ(QUANT_SCALE, FixedPointSoS::kScale);
    ASSERT_EQ(QUANT_SCALE_TET, FixedPointTet::kScale);
    ASSERT_EQ(FixedPointSoS::kScaleBits, 20);
    ASSERT_EQ(FixedPointTet::kScaleBits, 16);
}
void test_quant_delegation() {
    std::cout << "[quant delegation]\n";
    double vals[] = {0.0, 1.0, -1.0, 0.5, -0.5, 1e-6, -1e-6, 3.14159, 1e3, -1e3, 1e6, -1e6};
    for (double v : vals) {
        int64_t q1 = quant(v);
        int64_t q2 = FixedPointSoS::quantize(v).raw;
        ASSERT_EQ(q1, q2);
    }
    for (double v : vals) {
        int64_t q1 = quant_tet(v);
        int64_t q2 = FixedPointTet::quantize(v).raw;
        ASSERT_EQ(q1, q2);
    }
    double V[3][3] = {{1.0,2.0,3.0},{4.0,5.0,6.0},{7.0,8.0,9.0}};
    int64_t Vq[3][3], Vq2[3][3];
    quantize_field_3x3(V, Vq);
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) Vq2[i][j]=FixedPointSoS::quantize(V[i][j]).raw;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) ASSERT_EQ(Vq[i][j], Vq2[i][j]);
}
void test_roundtrip() {
    std::cout << "[roundtrip]\n";
    for (double v : {0.0, 1.0, -1.0, 0.123456, 1e3}) {
        auto fp = FixedPointSoS::quantize(v);
        double r = fp.dequantize();
        ASSERT_NEAR(r, v, 1e-6);
    }
}
void test_sign_sos_parity() {
    std::cout << "[sign_sos parity]\n";
    ASSERT_EQ(FixedPointSoS::quantize(0.0).sign_sos(0), sos::sign(0.0, 0));
    ASSERT_EQ(FixedPointSoS::quantize(0.0).sign_sos(1), sos::sign(0.0, 1));
}
void test_det2() {
    std::cout << "[det2]\n";
    double v0[2]={1.0,0.0}, v1[2]={0.0,1.0};
    ASSERT_EQ(sos::det2(v0,v1,0,1), 1);
    ASSERT_EQ(sos::det2_fixed(v0,v1,0,1), sos::det2(v0,v1,0,1));
}
void test_orientation() {
    std::cout << "[orientation]\n";
    Simplex s; s.dimension=2; s.vertices[0]=0; s.vertices[1]=1; s.vertices[2]=2;
    ASSERT_EQ(orientation::simplex_orientation(s), 1);
    Simplex s2; s2.dimension=2; s2.vertices[0]=1; s2.vertices[1]=0; s2.vertices[2]=2;
    ASSERT_EQ(orientation::simplex_orientation(s2), -1);
    auto c = orientation::canonicalize(s2);
    ASSERT_EQ(c.simplex.vertices[0], 0);
    ASSERT_EQ(c.orientation, -1);
}
int main() {
    std::cout << "Running FixedPoint migration tests...\n";
    test_scale_constants();
    test_quant_delegation();
    test_roundtrip();
    test_sign_sos_parity();
    test_det2();
    test_orientation();
    std::cout << "Summary: " << passed << "/" << total << " passed\n";
    return (passed==total)?0:1;
}
