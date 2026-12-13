/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <sirius.hpp>

using namespace sirius;

namespace {

// Probe the same Fourier coefficients and muffin-tin harmonics on each perturbed cell.
using sample_t = std::array<double, 9>;

sample_t
probe(Periodic_function<double> const& v)
{
    sample_t out{};
    auto& ctx = v.ctx();
    for (auto it : ctx.gvec()) {
        auto g = ctx.gvec().gvec(it.igloc);
        if (g[0] == 1 && g[1] == 0 && g[2] == -1) {
            auto z = v.rg().f_pw_local(it.igloc);
            out[0] = z.real();
            out[1] = z.imag();
        }
    }
    for (auto it : ctx.unit_cell().spl_num_atoms()) {
        auto const& f = v.mt()[it.i];
        int nr        = f.radial_grid().num_points();
        for (int lm = 0; lm < 3; ++lm) {
            out[2 + 2 * lm] = f(lm, nr / 2);
            out[3 + 2 * lm] = f(lm, nr - 1);
        }
        out[8] = f(5, nr - 1);
    }
    ctx.comm().allreduce(out.data(), out.size());
    return out;
}

std::array<sample_t, 3>
evaluate(double h, double t, bool derivatives)
{
    Simulation_context ctx(R"({"parameters":{"electronic_structure_method":"full_potential_lapwlo",
        "use_symmetry":false,"auto_rmt":0,"pw_cutoff":5.19,"gk_cutoff":1.0,"lmax_apw":2,"lmax_rho":3,
        "lmax_pot":3,"num_bands":2,"core_relativity":"none","valence_relativity":"none"},
        "control":{"processing_unit":"CPU","verbosity":0}})"_json);
    auto& cell = ctx.unit_cell();
    r3::matrix<double> lattice{{6.2, 0, 0}, {0, 7.1, 0}, {0, 0, 8.3}}, dl;
    dl(0, 0) = 0.31;
    dl(1, 0) = -0.27;
    dl(0, 2) = 0.14;
    cell.set_lattice_vectors(lattice + dl * h);
    auto& type = cell.add_atom_type("He");
    type.zn(2);
    type.set_radial_grid(radial_grid_t::power, 151, 1e-5, 1.8, 2.0);
    auto grid = Radial_grid_factory<double>(radial_grid_t::power, 400, 1e-6, 18.0, 3.0);
    std::vector<double> free_atom(grid.num_points());
    for (int i = 0; i < grid.num_points(); ++i) {
        free_atom[i] = 16 / pi * std::exp(-4 * grid[i]);
    }
    type.free_atom_density(free_atom);
    type.set_free_atom_radial_grid(std::move(grid));
    for (int l = 0; l <= 2; ++l) {
        type.add_aw_descriptor(l + 1, l, -0.3, 0, 0);
        type.add_aw_descriptor(l + 1, l, -0.3, 1, 0);
    }
    r3::vector<double> pos{1.7, 2.4, 3.8}, dx{0.25, -0.12, 0.18};
    cell.add_atom("He", cell.get_fractional_coordinates(pos + dx * h));
    ctx.initialize();
    auto make = [&] {
        return Periodic_function<double>(ctx, [&](int) { return lmax_t(ctx.lmax_rho()); }, &cell.spl_num_atoms());
    };
    auto rho = make(), drho = make();
    rho.zero();
    drho.zero();
    for (auto it : ctx.gvec()) {
        auto g      = ctx.gvec().gvec(it.igloc);
        double norm = dot(g, g), a = std::exp(-0.9 * norm);
        auto z                         = a * std::complex<double>(0.02, 0.005 * g[1]);
        auto dz                        = a * std::complex<double>(0.013, -0.007 * g[0]);
        rho.rg().f_pw_local(it.igloc)  = z + t * dz;
        drho.rg().f_pw_local(it.igloc) = dz;
    }
    for (auto it : cell.spl_num_atoms()) {
        for (int ir = 0; ir < type.num_mt_points(); ++ir) {
            double r = type.radial_grid(ir);
            for (int lm = 0; lm < 4; ++lm) {
                double d                = std::exp(-r) * (lm ? 0.07 * r / lm : 0.16);
                rho.mt()[it.i](lm, ir)  = std::exp(-2 * r) * (lm ? 0.04 * r * lm : 2.) + t * d;
                drho.mt()[it.i](lm, ir) = d;
            }
        }
    }
    rho.rg().fft_transform(1);
    Potential p(ctx);
    p.poisson(rho);
    std::array<sample_t, 3> samples{};
    samples[0] = probe(p.hartree_potential());
    if (derivatives) {
        xc_geometry_direction_t direction(1);
        direction.atoms[0] = {dx[0], dx[1], dx[2]};
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                direction.lattice[i + 3 * j] = dl(i, j);
        samples[1] = probe(*p.hartree_geometry_response(rho, direction));
        samples[2] = probe(*p.hartree_response(drho));
        if (probe(p.hartree_potential()) != samples[0]) {
            RTE_THROW("Poisson response changed the reference potential");
        }
    }
    return samples;
}
} // namespace

int
main(int argc, char** argv)
{
    sirius::initialize(1);
    auto base          = evaluate(0, 0, true);
    constexpr double h = 2e-5;
    int failed{0};
    for (int part : {1, 2}) {
        auto plus  = evaluate(part == 1 ? h : 0, part == 2 ? h : 0, false);
        auto minus = evaluate(part == 1 ? -h : 0, part == 2 ? -h : 0, false);
        double peak{0};
        for (size_t j = 0; j < base[0].size(); ++j) {
            double fd = (plus[0][j] - minus[0][j]) / (2 * h);
            peak      = std::max(peak, std::abs(fd));
            if (!std::isfinite(base[part][j]) || !std::isfinite(fd) ||
                std::abs(fd - base[part][j]) > 2e-6 * (1 + std::abs(fd))) {
                std::cerr << "Poisson derivative " << part << ", component " << j << ": " << base[part][j]
                          << ", finite difference " << fd << '\n';
                failed = 1;
            }
        }
        failed |= peak < 1e-4;
    }
    sirius::finalize();
    return failed;
}
