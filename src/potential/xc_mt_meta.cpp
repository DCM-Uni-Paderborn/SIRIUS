/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "xc_mt_meta.hpp"

namespace sirius {

meta_gga_values_t
meta_gga_response(std::vector<XC_functional> const& functionals, int nr, std::vector<double> const& rho,
                  std::vector<double> const& sigma, std::vector<double> const& tau, meta_gga_values_t const& delta)
{
    meta_gga_values_t out;
    if (!nr)
        return out;
    int ns = rho.size() / nr, ng = sigma.size() / nr;
    out.rho.resize(rho.size());
    out.tau.resize(tau.size());
    out.sigma.resize(sigma.size());
    std::vector<double> rr(nr * ng), rs(nr * ns * ng), rt(nr * ns * ns), ss(nr * ng * (ng + 1) / 2), st(nr * ng * ns),
            tt(nr * ng);
    std::vector<double> lapl(nr * ns), rl(nr * ns * ns), sl(nr * ng * ns), ll(nr * ng), lt(nr * ns * ns);
    for (auto const& f : functionals) {
        auto h = f.handler();
        if (!(h->info->flags & XC_FLAGS_HAVE_FXC))
            RTE_THROW("LAPW meta-GGA geometry derivatives require Libxc second derivatives");
        if (f.is_meta_gga()) {
            xc_mgga_fxc(h, nr, rho.data(), sigma.data(), lapl.data(), tau.data(), rr.data(), rs.data(), rl.data(),
                        rt.data(), ss.data(), sl.data(), st.data(), ll.data(), lt.data(), tt.data());
        } else if (f.is_gga()) {
            xc_gga_fxc(h, nr, rho.data(), sigma.data(), rr.data(), rs.data(), ss.data());
        } else {
            xc_lda_fxc(h, nr, rho.data(), rr.data());
        }
        // Libxc packs diagonal spin blocks by upper triangle. Each rectangular
        // block contributes both its product and the transposed product.
        auto apply = [&](auto const& block, auto& x, auto& y, auto const& dx, auto const& dy) {
            int m = x.size() / nr, n = y.size() / nr;
            size_t k{0};
            for (int p = 0; p < nr; ++p)
                for (int i = 0; i < m; ++i)
                    for (int j = (&x == &y ? i : 0); j < n; ++j) {
                        double a = f.weight() * block[k++];
                        x[p * m + i] += a * dy[p * n + j];
                        if (&x != &y || i != j)
                            y[p * n + j] += a * dx[p * m + i];
                    }
        };
        apply(rr, out.rho, out.rho, delta.rho, delta.rho);
        if (f.is_gga() || f.is_meta_gga()) {
            apply(rs, out.rho, out.sigma, delta.rho, delta.sigma);
            apply(ss, out.sigma, out.sigma, delta.sigma, delta.sigma);
        }
        if (f.is_meta_gga()) {
            apply(rt, out.rho, out.tau, delta.rho, delta.tau);
            apply(st, out.sigma, out.tau, delta.sigma, delta.tau);
            apply(tt, out.tau, out.tau, delta.tau, delta.tau);
        }
    }
    for (auto values : {&out.rho, &out.tau, &out.sigma})
        if (std::any_of(values->begin(), values->end(), [](double v) { return !std::isfinite(v); }))
            RTE_THROW("Nonfinite Libxc Hessian response");
    return out;
}

spheric_xc_derivatives_t
xc_mt_meta(SHT const& sht__, std::vector<XC_functional> const& functionals__, std::vector<Flm> const& rho__,
           std::vector<Flm> const& tau__, std::array<std::vector<Flm>, 2> const* variation)
{
    int ns = static_cast<int>(rho__.size());
    if ((ns != 1 && ns != 2) || tau__.size() != rho__.size()) {
        RTE_THROW("spherical meta-GGA requires one or two matching spin channels");
    }
    auto const& grid = rho__[0].radial_grid();
    int nr = grid.num_points(), lmmax = rho__[0].angular_domain_size(), nt = sht__.num_points();
    int np = nr * nt, ng = ns == 1 ? 1 : 3;
    if (nr < 4 || grid.first() <= 0 || lmmax > sht__.lmmax()) {
        RTE_THROW("spherical meta-GGA: invalid radial or angular quadrature");
    }
    for (int s = 0; s < ns; s++) {
        if (rho__[s].angular_domain_size() != lmmax || tau__[s].angular_domain_size() != lmmax ||
            rho__[s].radial_grid().hash() != grid.hash() || tau__[s].radial_grid().hash() != grid.hash()) {
            RTE_THROW("spherical meta-GGA: incompatible fields");
        }
    }
    // The energy integrates the spline of r^2 times its angular integral, as inner() does.
    Spline<double> prototype(grid);
    auto radial_weights = prototype.integration_weights();
    std::vector<double> weights(np), n(np * ns), t(np * ns), sigma(np * ng);
    mdarray<double, 3> angular_gradient({lmmax, 3, nt});
    for (int p = 0; p < nt; p++) {
        mdarray<double, 2> g({lmmax, 3}, &angular_gradient(0, 0, p));
        auto direction = sht__.coord(p);
        sf::dRlm_dr(sf::lmax(lmmax), direction, g);
        for (int ir = 0; ir < nr; ir++) {
            weights[ir * nt + p] = fourpi * sht__.weight(p) * radial_weights[ir] * grid[ir] * grid[ir];
        }
    }
    mdarray<double, 3> gradients({np, 3, ns});
    auto expand = [&](auto const& rho, auto const& tau, auto& n, auto& t, auto& gradients) {
        gradients.zero();
        for (int s = 0; s < ns; s++) {
            for (int lm = 0; lm < lmmax; lm++) {
                auto spline = rho[s].component(lm);
                for (int ir = 0; ir < nr; ir++) {
                    double slope = spline.deriv(1, ir);
                    for (int p = 0; p < nt; p++) {
                        int point = ir * nt + p;
                        double y  = sht__.rlm_backward(lm, p);
                        n[point * ns + s] += y * rho[s](lm, ir);
                        t[point * ns + s] += y * tau[s](lm, ir);
                        for (int x = 0; x < 3; x++) {
                            gradients(point, x, s) += slope * sht__.coord(x, p) * y +
                                                      rho[s](lm, ir) * angular_gradient(lm, x, p) / grid[ir];
                        }
                    }
                }
            }
        }
    };
    expand(rho__, tau__, n, t, gradients);
    for (int p = 0; p < np; p++) {
        for (int s = 0; s < ns; s++) {
            if (!std::isfinite(n[p * ns + s]) || !std::isfinite(t[p * ns + s]) || n[p * ns + s] < 0 ||
                t[p * ns + s] < 0) {
                RTE_THROW("spherical meta-GGA requires finite nonnegative spin density and tau");
            }
        }
        for (int x = 0; x < 3; x++) {
            sigma[p * ng] += std::pow(gradients(p, x, 0), 2);
            if (ns == 2) {
                sigma[p * ng + 1] += gradients(p, x, 0) * gradients(p, x, 1);
                sigma[p * ng + 2] += std::pow(gradients(p, x, 1), 2);
            }
        }
    }
    spheric_xc_derivatives_t result;
    auto [exc, drho, dtau, dsigma] = evaluate_meta_gga(functionals__, np, n, sigma, t);
    mdarray<double, 3> dg;
    std::vector<double> base_sigma;
    if (variation) {
        meta_gga_values_t delta;
        delta.rho.resize(n.size());
        delta.tau.resize(t.size());
        delta.sigma.resize(sigma.size());
        dg = mdarray<double, 3>({np, 3, ns});
        expand((*variation)[0], (*variation)[1], delta.rho, delta.tau, dg);
        for (int p = 0; p < np; ++p)
            for (int x = 0; x < 3; ++x)
                for (int i = 0; i < ns; ++i)
                    for (int j = i; j < ns; ++j)
                        delta.sigma[p * ng + i + j] +=
                                dg(p, x, i) * gradients(p, x, j) + gradients(p, x, i) * dg(p, x, j);
        auto response = meta_gga_response(functionals__, np, n, sigma, t, delta);
        drho          = std::move(response.rho);
        dtau          = std::move(response.tau);
        base_sigma    = std::move(dsigma);
        dsigma        = std::move(response.sigma);
    }
    for (int p = 0; p < np; p++) {
        for (int s = 0; s < ns; s++) {
            result.energy += weights[p] * n[p * ns + s] * exc[p];
            drho[p * ns + s] *= weights[p];
            dtau[p * ns + s] *= weights[p];
        }
        for (int g = 0; g < ng; g++) {
            dsigma[p * ng + g] *= weights[p];
            if (variation)
                base_sigma[p * ng + g] *= weights[p];
        }
    }
    for (int s = 0; s < ns; s++) {
        result.fields[0].emplace_back(lmmax, grid);
        result.fields[1].emplace_back(lmmax, grid);
        result.fields[0].back().zero();
        result.fields[1].back().zero();
        for (int lm = 0; lm < lmmax; lm++) {
            mdarray<double, 2> coefficients({nr, 4});
            coefficients.zero();
            for (int ir = 0; ir < nr; ir++) {
                double slope_covector{0};
                for (int p = 0; p < nt; p++) {
                    int point = ir * nt + p;
                    double y  = sht__.rlm_backward(lm, p);
                    result.fields[0][s](lm, ir) += y * drho[point * ns + s];
                    result.fields[1][s](lm, ir) += y * dtau[point * ns + s];
                    for (int x = 0; x < 3; x++) {
                        double flux = 2 * dsigma[point * ng + 2 * s] * gradients(point, x, s);
                        if (ns == 2) {
                            flux += dsigma[point * ng + 1] * gradients(point, x, 1 - s);
                        }
                        if (variation) {
                            flux += 2 * base_sigma[point * ng + 2 * s] * dg(point, x, s);
                            if (ns == 2)
                                flux += base_sigma[point * ng + 1] * dg(point, x, 1 - s);
                        }
                        result.fields[0][s](lm, ir) += flux * angular_gradient(lm, x, p) / grid[ir];
                        slope_covector += flux * sht__.coord(x, p) * y;
                    }
                }
                int segment = std::min(ir, nr - 2);
                double h    = grid[ir] - grid[segment];
                coefficients(segment, 1) += slope_covector;
                coefficients(segment, 2) += 2 * h * slope_covector;
                coefficients(segment, 3) += 3 * h * h * slope_covector;
            }
            auto derivative = prototype.interpolation_adjoint(coefficients);
            for (int ir = 0; ir < nr; ir++) {
                result.fields[0][s](lm, ir) += derivative[ir];
            }
        }
        for (int field = 0; field < 2; field++) {
            for (size_t i = 0; i < result.fields[field][s].size(); i++) {
                if (!std::isfinite(result.fields[field][s][i])) {
                    RTE_THROW("spherical meta-GGA returned a nonfinite field derivative");
                }
            }
        }
    }
    if (!std::isfinite(result.energy)) {
        RTE_THROW("spherical meta-GGA returned a nonfinite energy");
    }
    return result;
}

} // namespace sirius
