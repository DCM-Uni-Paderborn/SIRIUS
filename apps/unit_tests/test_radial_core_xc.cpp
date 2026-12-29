/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "radial/radial_core_solver.hpp"
#include <sirius.hpp>
#include <testing.hpp>
#include <numeric>

using namespace sirius;

int
test_radial_core_xc()
{
    auto grid = Radial_grid_factory<double>(radial_grid_t::power, 4001, 1e-8, 24.0, 3.0);
    std::vector<double> v(grid.num_points()), zero(v.size(), 0), dt(v.size());
    for (int i = 0; i < grid.num_points(); i++) {
        double r = grid[i];
        v[i]     = -2 / r;
        dt[i]    = 4 * pi * r * r * grid.dx(std::min(i, grid.num_points() - 2)) * std::exp(-r - 1 / r);
    }
    constexpr double h = 1e-4;
    auto plus = dt, minus = dt;
    for (size_t i = 0; i < dt.size(); i++) {
        plus[i] *= h;
        minus[i] *= -h;
    }
    for (auto rel : {relativity_t::none, relativity_t::zora}) {
        Radial_core_solver solver(grid, 0, 2, v, 128, 0, false, {}, rel);
        auto response      = solver.solve_response(1, zero, zero, zero, zero, dt).front();
        auto const& state  = response.value;
        double ep          = solver.solve(1, zero, plus).front().energy;
        double em          = solver.solve(1, zero, minus).front().energy;
        double norm        = fourpi * Spline<double>(grid, state.rho).integrate(2);
        double slope       = (ep - em) / (2 * h);
        double contraction = std::inner_product(dt.begin(), dt.end(), state.tau.begin(), 0.0);
        // For V=-Z/r the ZORA 1s orbital obeys R'=-k M R, k=2Z/(1+sqrt(1-(Z/c)^2)).
        double gamma = rel == relativity_t::none ? 1 : std::sqrt(1 - std::pow(2 / speed_of_light, 2));
        double k     = 4 / (1 + gamma);
        // The valence initial-value solver must reproduce the same logarithmic derivative inside the MT.
        auto mt          = grid.segment(grid.index_of(1.0) + 1);
        auto aw          = Radial_solver(2, v, mt).solve(rel, 0, 0, state.energy);
        double log_deriv = aw.rdudr.back() / aw.p.back();
        if (!(std::abs(norm - 1) < 2e-8 && std::abs(response.derivative.energy - slope) < 2e-8 &&
              std::abs(log_deriv - ((gamma - 1) / mt.last() - k)) < 2e-8 && std::abs(contraction - slope) < 2e-8 &&
              std::abs(state.energy + 0.5 * k * k) < 2e-8)) {
            std::cout << "Radial energy, norm, log derivative and kinetic response (analytic, finite difference): "
                      << state.energy << ' ' << norm << ' ' << log_deriv << ' ' << response.derivative.energy << ' '
                      << slope << '\n';
            return 1;
        }
    }
    return 0;
}

int
main()
{
    sirius::initialize(1);
    int error = call_test("radial core XC", test_radial_core_xc);
    sirius::finalize();
    return error;
}
