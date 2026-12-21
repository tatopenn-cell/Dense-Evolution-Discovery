// Copyright Salvatore Pennacchio 2026.
// Boost Software License, Version 1.0.
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>

template <int K, int V, int E>
struct Qty {
    double val;
    constexpr explicit Qty(double v = 0.0) : val(v) {}
    constexpr Qty operator+(Qty o) const { return Qty(val + o.val); }
    constexpr Qty operator-(Qty o) const { return Qty(val - o.val); }
    constexpr Qty operator*(double s) const { return Qty(val * s); }
    template <int K2, int V2, int E2>
    constexpr auto operator*(Qty<K2, V2, E2> o) const {
        if constexpr (K+K2==0 && V+V2==0 && E+E2==0) return val * o.val;
        else return Qty<K+K2, V+V2, E+E2>(val * o.val);
    }
    template <int K2, int V2, int E2>
    constexpr auto operator/(Qty<K2, V2, E2> o) const {
        if constexpr (K-K2==0 && V-V2==0 && E-E2==0) return val / o.val;
        else return Qty<K-K2, V-V2, E-E2>(val / o.val);
    }
};
template <int K, int V, int E>
constexpr auto operator/(double s, Qty<K, V, E> o) { return Qty<-K, -V, -E>(s / o.val); }

#include "unit_interpolator.hpp"

int main() {
    using Temp = Qty<1,0,0>; using Vol = Qty<0,1,0>; using Energy = Qty<0,0,1>;
    std::vector<Temp> Ts = {Temp(400.0), Temp(250.0), Temp(320.0)};
    std::vector<Vol>  Vs = {Vol(0.05),   Vol(0.01),   Vol(0.03)};
    auto law = [](Temp T, Vol V) { return Energy(12.5 * T.val + 8000.0 * V.val * V.val); };
    std::vector<std::vector<Energy>> G(3, std::vector<Energy>(3));
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) G[i][j] = law(Ts[i], Vs[j]);

    boost::math::interpolators::unit_bivariate_lagrange<Temp, Vol, Energy> itp(Ts, Vs, G);
    Temp Tq(298.15); Vol Vq(0.022);
    auto E  = itp(Tq, Vq);
    auto dT = itp.partial_x(Tq, Vq);
    auto dV = itp.partial_y(Tq, Vq);

    constexpr long double ref_E  = 3730.747000000000000000L;
    constexpr long double ref_dT = 12.50000000000000000000L;
    constexpr long double ref_dV = 352.0000000000000000000L;
    long double err_E  = std::abs((long double)E.val  - ref_E)  / ref_E;
    long double err_dT = std::abs((long double)dT.val - ref_dT) / ref_dT;
    long double err_dV = std::abs((long double)dV.val - ref_dV) / ref_dV;

    std::cout << std::setprecision(16)
              << "Arb-256 E [J]  = " << E.val  << " | rel err: " << err_E  << "\n"
              << "Arb-256 dE/dT  = " << dT.val << " | rel err: " << err_dT << "\n"
              << "Arb-256 dE/dV  = " << dV.val << " | rel err: " << err_dV << "\n";
    assert(err_E < 1e-14L && err_dT < 1e-14L && err_dV < 1e-13L);
    return 0;
}
