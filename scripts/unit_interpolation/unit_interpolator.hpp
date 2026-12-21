// Copyright Salvatore Pennacchio 2026.
// Boost Software License, Version 1.0.

#ifndef BOOST_MATH_INTERPOLATORS_UNIT_INTERPOLATOR_HPP
#define BOOST_MATH_INTERPOLATORS_UNIT_INTERPOLATOR_HPP

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace boost { namespace math { namespace interpolators {

template <typename X>
auto lagrange_basis_unit(const std::vector<X>& nodes, std::size_t i, X x) {
    using scalar = decltype((x - nodes[0]) / (nodes[0] - nodes[0]));
    scalar li = scalar(1);
    for (std::size_t j = 0; j < nodes.size(); ++j) {
        if (i != j) li = li * ((x - nodes[j]) / (nodes[i] - nodes[j]));
    }
    return li;
}

template <typename X>
auto lagrange_basis_prime_unit(const std::vector<X>& nodes, std::size_t i, X x) {
    using scalar = decltype((x - nodes[0]) / (nodes[0] - nodes[0]));
    using inv_x  = decltype(scalar(1) / (nodes[0] - nodes[0]));
    inv_x dli = (scalar(1) / (nodes[1] - nodes[0])) * scalar(0);
    for (std::size_t m = 0; m < nodes.size(); ++m) {
        if (m == i) continue;
        scalar prod = scalar(1);
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            if (j != i && j != m) prod = prod * ((x - nodes[j]) / (nodes[i] - nodes[j]));
        }
        dli = dli + prod / (nodes[i] - nodes[m]);
    }
    return dli;
}

template <typename X, typename Y, typename Z>
class unit_bivariate_lagrange {
public:
    using scalar = decltype(std::declval<X>() / std::declval<X>());
    using dz_dx  = decltype(std::declval<Z>() / std::declval<X>());
    using dz_dy  = decltype(std::declval<Z>() / std::declval<Y>());

    unit_bivariate_lagrange(std::vector<X> xs, std::vector<Y> ys, std::vector<std::vector<Z>> grid)
        : xs_(std::move(xs)), ys_(std::move(ys)), grid_(std::move(grid)) {
        if (xs_.size() < 2 || ys_.size() < 2 || grid_.size() != xs_.size())
            throw std::domain_error("Invalid grid dimensions");
    }

    Z operator()(X x, Y y) const {
        Z sum = grid_[0][0] * scalar(0);
        for (std::size_t i = 0; i < xs_.size(); ++i) {
            const scalar lx = lagrange_basis_unit(xs_, i, x);
            for (std::size_t j = 0; j < ys_.size(); ++j)
                sum = sum + grid_[i][j] * (lx * lagrange_basis_unit(ys_, j, y));
        }
        return sum;
    }

    dz_dx partial_x(X x, Y y) const {
        dz_dx sum = (grid_[0][0] / (xs_[1] - xs_[0])) * scalar(0);
        for (std::size_t i = 0; i < xs_.size(); ++i) {
            const auto dlx = lagrange_basis_prime_unit(xs_, i, x);
            for (std::size_t j = 0; j < ys_.size(); ++j)
                sum = sum + grid_[i][j] * (dlx * lagrange_basis_unit(ys_, j, y));
        }
        return sum;
    }

    dz_dy partial_y(X x, Y y) const {
        dz_dy sum = (grid_[0][0] / (ys_[1] - ys_[0])) * scalar(0);
        for (std::size_t i = 0; i < xs_.size(); ++i) {
            const scalar lx = lagrange_basis_unit(xs_, i, x);
            for (std::size_t j = 0; j < ys_.size(); ++j)
                sum = sum + (grid_[i][j] * lx) * lagrange_basis_prime_unit(ys_, j, y);
        }
        return sum;
    }

private:
    std::vector<X> xs_;
    std::vector<Y> ys_;
    std::vector<std::vector<Z>> grid_;
};

}}} // namespace boost::math::interpolators
#endif
