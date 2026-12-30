/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "potential.hpp"
#include "xc_mt_meta.hpp"
#include "hamiltonian/lapw_matrix_response.hpp"
#include "lapw/valence_map.hpp"

namespace sirius {

meta_gga_values_t
evaluate_meta_gga(std::vector<XC_functional> const& functionals, int nr, std::vector<double> const& rho,
                  std::vector<double> const& sigma, std::vector<double> const& tau)
{
    meta_gga_values_t total;
    if (!nr) {
        return total;
    }
    total.exc.resize(nr);
    total.rho.resize(rho.size());
    total.tau.resize(tau.size());
    total.sigma.resize(sigma.size());
    std::vector<double> vrho(rho.size()), vtau(tau.size()), vsigma(sigma.size()), exc(nr);
    for (auto const& functional : functionals) {
        std::fill(vsigma.begin(), vsigma.end(), 0);
        std::fill(vtau.begin(), vtau.end(), 0);
        if (functional.is_meta_gga()) {
            functional.get_meta(nr, rho.data(), sigma.data(), tau.data(), vrho.data(), vsigma.data(), vtau.data(),
                                exc.data());
        } else if (functional.is_gga()) {
            xc_gga_exc_vxc(functional.handler(), nr, rho.data(), sigma.data(), exc.data(), vrho.data(), vsigma.data());
        } else if (functional.is_lda()) {
            xc_lda_exc_vxc(functional.handler(), nr, rho.data(), exc.data(), vrho.data());
        } else {
            RTE_THROW("unsupported Libxc functional in meta-GGA evaluation");
        }
        double weight = functional.weight();
        for (size_t i = 0; i < rho.size(); i++) {
            total.rho[i] += weight * vrho[i];
            total.tau[i] += weight * vtau[i];
        }
        for (size_t i = 0; i < sigma.size(); i++) {
            total.sigma[i] += weight * vsigma[i];
        }
        for (int ir = 0; ir < nr; ir++) {
            total.exc[ir] += weight * exc[ir];
        }
    }
    for (auto values : {&total.rho, &total.tau, &total.sigma, &total.exc}) {
        if (std::any_of(values->begin(), values->end(), [](double v) { return !std::isfinite(v); })) {
            RTE_THROW("Libxc returned nonfinite fields");
        }
    }
    return total;
}

void
Potential::xc_rg_meta(Density const& density__, lapw_xc_field_adjoint_t* lapw__)
{
    PROFILE("sirius::Potential::xc_rg_meta");
    int ns      = ctx_.num_spins();
    int nr      = ctx_.spfft<double>().local_slice_size();
    int ng      = ns == 1 ? 1 : 3;
    int invalid = !density__.has_kinetic_density() || add_delta_rho_xc_ != 0 || add_delta_mag_xc_ != 0 ||
                  ctx_.full_potential() != bool(lapw__);
    ctx_.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("meta-GGA requires stored kinetic density and unscaled physical fields");
    }

    std::vector<Smooth_periodic_function<double>> spin_rho;
    std::vector<Smooth_periodic_vector_function<double>> gradient_rho;
    std::vector<Smooth_periodic_function<double>> compensation;
    if (!lapw__ && unit_cell_.num_paw_atoms()) {
        // Bloechl PAW XC uses orbital valence + pseudo core, with no compensation
        // charge in either the grid or the matching local pseudo contribution.
        auto q = density__.generate_rho_aug();
        for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
            compensation.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
            for (int ig = 0; ig < ctx_.gvec().count(); ig++) {
                compensation.back().f_pw_local(ig) = q(ig, j);
            }
            compensation.back().fft_transform(1);
        }
    }
    std::vector<double> rho(nr * ns), tau(nr * ns), sigma(nr * ng);
    for (int s = 0; s < ns; s++) {
        spin_rho.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        for (int ir = 0; ir < nr; ir++) {
            double n = density__.rho().rg().value(ir);
            double t = density__.kinetic_density().scalar().rg().value(ir);
            if (!compensation.empty()) {
                n += density__.rho_pseudo_core().value(ir);
                t += density__.tau_pseudo_core().value(ir);
            }
            if (ns == 2) {
                n = 0.5 * (n + (1 - 2 * s) * density__.mag(0).rg().value(ir));
                t = 0.5 * (t + (1 - 2 * s) * density__.kinetic_density().vector(0).rg().value(ir));
            }
            if (!compensation.empty()) {
                n -= (compensation[0].value(ir) + (ns == 1 ? 0 : (1 - 2 * s) * compensation[1].value(ir))) / ns;
            }
            invalid |= !std::isfinite(n) || !std::isfinite(t) || n < 0 || t < 0;
            spin_rho.back().value(ir) = rho[ns * ir + s] = n;
            tau[ns * ir + s]                             = t;
        }
    }
    ctx_.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        double minimum_rho = std::numeric_limits<double>::infinity();
        double minimum_tau = minimum_rho;
        for (double n : rho) {
            minimum_rho = std::min(minimum_rho, n);
        }
        for (double t : tau) {
            minimum_tau = std::min(minimum_tau, t);
        }
        ctx_.comm().allreduce<double, mpi::op_t::min>(&minimum_rho, 1);
        ctx_.comm().allreduce<double, mpi::op_t::min>(&minimum_tau, 1);
        std::stringstream message;
        message << "meta-GGA grid contains nonfinite or negative spin density/tau; check mixing and grid resolution"
                << "; minimum rho=" << minimum_rho << ", tau=" << minimum_tau;
        RTE_THROW(message);
    }
    for (auto& n : spin_rho) {
        n.fft_transform(-1);
        gradient_rho.push_back(to_rg(gradient(n)));
    }
    for (int ir = 0; ir < nr; ir++) {
        for (int x = 0; x < 3; x++) {
            double up = gradient_rho[0][x].value(ir);
            sigma[ng * ir] += up * up;
            if (ns == 2) {
                double dn = gradient_rho[1][x].value(ir);
                sigma[ng * ir + 1] += up * dn;
                sigma[ng * ir + 2] += dn * dn;
            }
        }
    }

    meta_gga_values_t values;
    vdw_energy_ = 0;
    try {
        values = evaluate_meta_gga(xc_func_, nr, rho, sigma, tau);
    } catch (std::exception const&) {
        invalid = 1;
    }
    ctx_.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("Libxc meta-GGA evaluation failed or returned nonfinite fields");
    }

    auto const& [exc, total_rho, total_tau, total_sigma] = values;
    for (int ir = 0; ir < nr; ir++) {
        xc_energy_density_->rg().value(ir) = exc[ir];
    }
    if (lapw__ || !compensation.empty()) {
        double energy{0};
        for (int ir = 0; ir < nr; ir++) {
            for (int s = 0; s < ns; s++) {
                energy += (lapw__ ? ctx_.theta(ir) : 1) * rho[ns * ir + s] * exc[ir];
            }
        }
        energy *= unit_cell_.omega() / ctx_.fft_grid().num_points();
        ctx_.comm_fft().allreduce(&energy, 1);
        meta_xc_energy_ = energy;
    }

    for (int s = 0; s < ns; s++) {
        if (lapw__) {
            lapw__->rho.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
            lapw__->tau.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        }
        Smooth_periodic_vector_function<double> flux(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        for (int x = 0; x < 3; x++) {
            for (int ir = 0; ir < nr; ir++) {
                flux[x].value(ir) = 2 * total_sigma[ng * ir + 2 * s] * gradient_rho[s][x].value(ir);
                if (ns == 2) {
                    flux[x].value(ir) += total_sigma[ng * ir + 1] * gradient_rho[1 - s][x].value(ir);
                }
                // Differentiate the interstitial quadrature, including its boundary.
                if (lapw__) {
                    flux[x].value(ir) *= ctx_.theta(ir);
                }
            }
            flux[x].fft_transform(-1);
        }
        auto div = to_rg(divergence(flux));
        for (int ir = 0; ir < nr; ir++) {
            if (lapw__) {
                lapw__->rho[s].value(ir) = ctx_.theta(ir) * total_rho[ns * ir + s] - div.value(ir);
                lapw__->tau[s].value(ir) = ctx_.theta(ir) * total_tau[ns * ir + s];
                continue;
            }
            double v = (total_rho[ns * ir + s] - div.value(ir)) / ns;
            double t = total_tau[ns * ir + s] / ns;
            xc_potential_->rg().value(ir) += v;
            kinetic_potential_->scalar().rg().value(ir) += t;
            if (ns == 2) {
                effective_magnetic_field(0).rg().value(ir) += (1 - 2 * s) * v;
                kinetic_potential_->vector(0).rg().value(ir) += (1 - 2 * s) * t;
            }
        }
        if (lapw__) {
            lapw__->rho[s].fft_transform(-1);
            lapw__->tau[s].fft_transform(-1);
        }
    }
    for (int i = 0; i < ng; i++) {
        for (int ir = 0; ir < nr; ir++) {
            vsigma_[i]->value(ir) = total_sigma[ng * ir + i];
        }
    }
    if (!lapw__) {
        kinetic_potential_->fft_transform(-1);
    }
}

void
Potential::xc_lapw_meta(Density const& density__)
{
    lapw_xc_field_adjoint_t d;
    xc_rg_meta(density__, &d);
    *meta_xc_energy_ += lapw_meta_spheres(density__, d, nullptr, nullptr);
    lapw_xc_ = std::make_shared<lapw_xc_field_adjoint_t>(std::move(d));
}

static void
init_sphere_derivatives(Simulation_context const& ctx, lapw_xc_field_adjoint_t& d)
{
    auto const& cell = ctx.unit_cell();
    d.local.resize(cell.num_atoms());
    d.core.resize(cell.num_atoms());
    for (int ia = 0; ia < cell.num_atoms(); ++ia) {
        auto const& grid = cell.atom(ia).type().radial_grid();
        for (int part = 0; part < 2; ++part) {
            d.core[ia][part].resize(grid.num_points());
            for (int s = 0; s < ctx.num_spins(); ++s) {
                d.local[ia][part].emplace_back(sf::lmmax(ctx.lmax_rho()), grid);
                d.local[ia][part].back().zero();
            }
        }
    }
}

double
Potential::lapw_meta_spheres(Density const& density__, lapw_xc_field_adjoint_t& d, Field4D const* drho,
                             Field4D const* dtau) const
{
    int ns = ctx_.num_spins(), lmmax = sf::lmmax(ctx_.lmax_rho());
    double mt_energy{0};
    int failed{0};
    std::string error;
    try {
        init_sphere_derivatives(ctx_, d);
        for (auto it : unit_cell_.spl_num_atoms()) {
            auto& fields = d.local[it.i];
            auto extract = [&](Field4D const& rho, Field4D const& tau, auto& fields) {
                for (int s = 0; s < ns; ++s) {
                    for (size_t i = 0; i < fields[0][s].size(); ++i) {
                        auto spin = [&](auto const& f) {
                            double v = f.scalar().mt()[it.i][i];
                            return ns == 1 ? v : 0.5 * (v + (1 - 2 * s) * f.vector(0).mt()[it.i][i]);
                        };
                        fields[0][s][i] = spin(rho);
                        fields[1][s][i] = spin(tau);
                    }
                }
            };
            extract(density__, density__.kinetic_density(), fields);
            std::array<std::vector<Flm>, 2> delta;
            if (drho) {
                for (auto& f : delta)
                    for (int s = 0; s < ns; ++s)
                        f.emplace_back(lmmax, unit_cell_.atom(it.i).type().radial_grid());
                extract(*drho, *dtau, delta);
            }
            auto result = xc_mt_meta(*sht_, xc_func_, fields[0], fields[1], drho ? &delta : nullptr);
            mt_energy += result.energy;
            fields = std::move(result.fields);
        }
    } catch (std::exception const& e) {
        failed = 1;
        error  = e.what();
    }
    ctx_.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("LAPW meta-GGA sphere evaluation failed on a context rank: " + error);
    }
    ctx_.comm().allreduce(&mt_energy, 1);
    // The occupied core is spin summed and contributes only to the Y00 coefficient.
    for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
        int owner = unit_cell_.spl_num_atoms().location(atom_index_t::global(ia)).ib;
        for (int part = 0; part < 2; part++) {
            for (int s = 0; s < ns; s++) {
                auto& field = d.local[ia][part][s];
                ctx_.comm().bcast(&field[0], field.size(), owner);
                for (int ir = 0; ir < field.radial_grid().num_points(); ir++) {
                    d.core[ia][part][ir] += field(0, ir) / (ns * y00);
                }
            }
        }
    }
    return mt_energy;
}

lapw_xc_field_adjoint_t
Potential::lapw_meta_response(Density const& density, Field4D const* drho, Field4D const* dtau,
                              xc_geometry_direction_t const* direction, double* explicit_energy) const
{
    if (bool(drho) != bool(dtau) || (!drho && !direction))
        RTE_THROW("Expected a complete field variation or a geometry direction");
    int ns = ctx_.num_spins(), ng = ns == 1 ? 1 : 3, nr = ctx_.spfft<double>().local_slice_size();
    auto& fft = ctx_.spfft<double>();
    auto gv   = ctx_.gvec_fft_sptr();
    r3::matrix<double> strain;
    Smooth_periodic_function<double> mask(fft, gv);
    mask.zero();
    if (direction) {
        strain  = lapw_strain(unit_cell_, *direction);
        auto dm = lapw_interstitial_mask_derivative(unit_cell_, ctx_.gvec(), *direction, strain);
        for (int i = 0; i < ctx_.gvec().count(); ++i)
            mask.f_pw_local(i) = dm[ctx_.gvec().offset() + i];
        mask.fft_transform(1);
    }
    double trace = strain(0, 0) + strain(1, 1) + strain(2, 2);
    meta_gga_values_t base, delta;
    std::vector<Smooth_periodic_vector_function<double>> g, dg;
    auto sample = [&](Field4D const* rho, Field4D const* tau, auto& v, auto& gradients) {
        v.rho.resize(nr * ns);
        v.tau.resize(nr * ns);
        v.sigma.resize(nr * ng);
        Smooth_periodic_function<double> n(fft, gv);
        for (int s = 0; s < ns; ++s) {
            for (int i = 0; i < nr; ++i) {
                auto spin = [&](auto f) {
                    if (!f)
                        return 0.;
                    double val = f->scalar().rg().value(i);
                    return ns == 1 ? val : 0.5 * (val + (1 - 2 * s) * f->vector(0).rg().value(i));
                };
                n.value(i) = v.rho[ns * i + s] = spin(rho);
                v.tau[ns * i + s]              = spin(tau);
            }
            n.fft_transform(-1);
            gradients.push_back(to_rg(gradient(n)));
        }
    };
    sample(&density, &density.kinetic_density(), base, g);
    sample(drho, dtau, delta, dg);
    // Under strain, the Cartesian gradient transforms by the inverse transpose.
    for (int i = 0; i < nr; ++i)
        for (int x = 0; x < 3; ++x) {
            for (int s = 0; s < ns; ++s)
                for (int y = 0; y < 3; ++y)
                    dg[s][x].value(i) -= strain(y, x) * g[s][y].value(i);
            for (int s = 0; s < ns; ++s)
                for (int t = s; t < ns; ++t) {
                    base.sigma[i * ng + s + t] += g[s][x].value(i) * g[t][x].value(i);
                    delta.sigma[i * ng + s + t] +=
                            dg[s][x].value(i) * g[t][x].value(i) + g[s][x].value(i) * dg[t][x].value(i);
                }
        }
    meta_gga_values_t v, dv;
    ctx_.comm().collective_call([&] {
        v  = evaluate_meta_gga(xc_func_, nr, base.rho, base.sigma, base.tau);
        dv = meta_gga_response(xc_func_, nr, base.rho, base.sigma, base.tau, delta);
    });
    lapw_xc_field_adjoint_t d;
    double energy{0};
    for (int s = 0; s < ns; ++s) {
        d.rho.emplace_back(fft, gv);
        d.tau.emplace_back(fft, gv);
        Smooth_periodic_vector_function<double> df(fft, gv);
        for (int i = 0; i < nr; ++i) {
            double w = ctx_.theta(i), dw = mask.value(i);
            int k             = ns * i + s;
            d.rho[s].value(i) = dw * v.rho[k] + w * dv.rho[k];
            d.tau[s].value(i) = dw * v.tau[k] + w * dv.tau[k];
            energy += (dw + w * trace) * base.rho[k] * v.exc[i];
            auto flux = [&](auto const& a, auto const& b, int x) {
                double f = 2 * a.sigma[i * ng + 2 * s] * b[s][x].value(i);
                if (ns == 2)
                    f += a.sigma[i * ng + 1] * b[1 - s][x].value(i);
                return f;
            };
            // Differentiate the weighted gradient flux and its divergence.
            for (int x = 0; x < 3; ++x) {
                double f       = flux(v, g, x);
                df[x].value(i) = dw * f + w * (flux(dv, g, x) + flux(v, dg, x));
                for (int y = 0; y < 3; ++y) {
                    df[x].value(i) -= w * strain(x, y) * flux(v, g, y);
                    energy -= w * f * strain(y, x) * g[s][y].value(i);
                }
            }
        }
        for (int x = 0; x < 3; ++x)
            df[x].fft_transform(-1);
        auto div = to_rg(divergence(df));
        for (int i = 0; i < nr; ++i)
            d.rho[s].value(i) -= div.value(i);
        d.rho[s].fft_transform(-1);
        d.tau[s].fft_transform(-1);
    }
    if (explicit_energy) {
        ctx_.comm_fft().allreduce(&energy, 1);
        *explicit_energy = energy * unit_cell_.omega() / ctx_.fft_grid().num_points();
    }
    // The local quadrature follows its atom at fixed sphere radius.
    if (drho) {
        lapw_meta_spheres(density, d, drho, dtau);
    } else {
        init_sphere_derivatives(ctx_, d);
    }
    return d;
}

} // namespace sirius
