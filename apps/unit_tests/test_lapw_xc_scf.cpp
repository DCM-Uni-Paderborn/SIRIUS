/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <sirius.hpp>
#include "density/lapw_xc_field_map.hpp"
#include "density/lapw_valence_fields.hpp"
#include "dft/dft_ground_state.hpp"
#include "dft/lapw_response.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "hamiltonian/lapw_valence_response.hpp"
#include "hamiltonian/lapw_matrix_response.hpp"

using namespace sirius;

int
check_sampling_derivative(Density const& density, std::array<double, 3> centre)
{
    auto& ctx = density.ctx();
    int ns    = ctx.num_spins();
    std::vector<r3::vector<double>> p;
    if (ctx.comm().rank() == 0) {
        p = {{centre[0] + 6.35, centre[1] + 0.15, centre[2] + 0.25},
             {centre[0] + 2.2, centre[1] + 0.2, centre[2] + 0.3}};
    }
    std::vector<Smooth_periodic_function<double>> rho, tau;
    xc_point_fields_t d(p.size(), ns);
    for (int s = 0; s < ns; ++s) {
        rho.emplace_back(ctx.spfft<double>(), ctx.gvec_fft_sptr());
        tau.emplace_back(ctx.spfft<double>(), ctx.gvec_fft_sptr());
        for (int ig = 0; ig < ctx.gvec().count(); ++ig) {
            double sign     = 1 - 2 * s;
            auto spin_field = [&](auto const& f) {
                auto v = f.component(0).rg().f_pw_local(ig);
                return ns == 1 ? v : 0.5 * (v + sign * f.component(1).rg().f_pw_local(ig));
            };
            rho.back().f_pw_local(ig) = spin_field(density);
            tau.back().f_pw_local(ig) = spin_field(density.kinetic_density());
        }
        for (int j = 0; j < static_cast<int>(p.size()); ++j) {
            d.rho(j, s) = 0.4 + s;
            d.tau(j, s) = 0.07;
            for (int x = 0; x < 3; ++x) {
                d.gradient(j, x, s) = 0.02 * (x + 1);
            }
        }
    }
    auto a = LAPW_xc_field_map(density, p).geometry_adjoint(rho, tau, d);
    auto f = [&](double h, int target) {
        auto q = p;
        if (!q.empty()) {
            q[target][0] += h;
        }
        auto v = LAPW_xc_field_map(density, q).sample(rho, tau);
        double sum{0};
        for (size_t j = 0; j < v.rho.size(); ++j) {
            sum += v.rho[j] * d.rho[j] + v.tau[j] * d.tau[j];
        }
        for (size_t j = 0; j < v.gradient.size(); ++j) {
            sum += v.gradient[j] * d.gradient[j];
        }
        ctx.comm().allreduce(&sum, 1);
        return sum;
    };
    int failed{0};
    constexpr double h = 2e-6;
    for (int j : {0, 1}) {
        double fd = (f(h, j) - f(-h, j)) / (2 * h);
        if (!p.empty()) {
            failed |= !std::isfinite(fd) || std::abs(fd - a.points[j][0]) > 1e-6;
            if (j == 0) {
                failed |= std::abs(fd + a.atoms(0, 0)) > 1e-6;
            }
        }
    }
    auto q = p;
    if (!q.empty()) {
        q[0][0] -= 6;
    }
    auto unwrapped = LAPW_xc_field_map(density, q).geometry_adjoint(rho, tau, d);
    if (!q.empty()) {
        for (int x = 0; x < 3; ++x) {
            failed |= std::abs(a.lattice(x, 0) - unwrapped.lattice(x, 0) + a.points[0][x]) > 1e-8;
        }
    }
    ctx.comm().allreduce(&failed, 1);
    return failed;
}

std::vector<double>
field_values(Field4D const& rho, Field4D const& tau)
{
    auto& ctx      = rho.ctx();
    auto const& uc = ctx.unit_cell();
    std::vector<double> v;
    for (auto const* f : {&rho, &tau}) {
        for (int s = 0; s < ctx.num_spins(); ++s) {
            auto const& part = f->component(s);
            for (int ir = 0; ir < ctx.spfft<double>().local_slice_size(); ++ir)
                v.push_back(part.rg().value(ir));
            for (auto it : uc.spl_num_atoms()) {
                auto const& mt = part.mt()[it.i];
                v.insert(v.end(), mt.at(memory_t::host), mt.at(memory_t::host) + mt.size());
            }
        }
    }
    return v;
}

std::vector<std::complex<double>>
matrix_values(K_point_set& ks, Hamiltonian0<double> const& h, LAPW_matrix_response const* tangent = nullptr)
{
    auto& ctx = ks.ctx();
    std::vector<std::complex<double>> data;
    for (auto it : ks.spl_num_kpoints()) {
        auto& kp = *ks.get<double>(it.i);
        int n = kp.gklo_basis_size(), bs = ctx.cyclic_block_size();
        LAPW_valence_response::matrix_t sm(n, n, ctx.blacs_grid(), bs, bs), hm(n, n, ctx.blacs_grid(), bs, bs);
        for (int s = 0; s < ctx.num_spins(); ++s) {
            if (tangent)
                tangent->apply(kp, s, hm, sm);
            else
                Hamiltonian_k<double>(h, kp).set_fv_h_o(s, hm, sm);
            for (auto const* m : {&sm, &hm}) {
                if (m->size_local())
                    data.insert(data.end(), m->at(memory_t::host), m->at(memory_t::host) + m->size_local());
            }
        }
    }
    return data;
}

template <class T>
double
derivative_error(Simulation_context const& ctx, std::vector<T> const& tangent, std::vector<T> const& plus,
                 std::vector<T> const& minus, double step)
{
    double err{0};
    for (size_t i = 0; i < tangent.size(); ++i) {
        auto fd   = (plus.at(i) - minus.at(i)) / (2 * step);
        auto diff = std::abs(tangent[i] - fd) / (1 + std::abs(fd));
        err       = std::isfinite(diff) ? std::max(err, diff) : std::numeric_limits<double>::infinity();
    }
    ctx.comm().allreduce<double, mpi::op_t::max>(&err, 1);
    return err;
}

// Compare every field value to SIRIUS's ordinary orbital reconstruction, including a moving basis at fixed C.
int
check_valence_fields(K_point_set& ks, Hamiltonian0<double> const& h0,
                     std::vector<mdarray<std::complex<double>, 3>> const& p,
                     std::vector<LAPW_valence_response::matrix_t>& z)
{
    auto& ctx         = ks.ctx();
    auto& uc          = ctx.unit_cell();
    auto const& basis = h0.lapw_basis();
    auto const& rb    = basis.radial_basis(atom_index_t::global(0));
    auto const& type  = uc.atom(0).type();
    auto const& xc    = h0.potential().lapw_point_xc()->core;
    auto dv           = type.radial_grid().values();
    std::vector<lapw_radial_basis_t::radial_response_t> dr;
    dr.emplace_back(type);
    if (ctx.comm().rank() == 0) {
        auto zero = xc[0];
        for (auto& f : zero)
            std::fill(f.begin(), f.end(), 0);
        auto dcore = rb.point_core_->orbital_response(type, rb.spherical_potential_, xc[0], dv, zero);
        dr[0]      = rb.potential_response(dv, dcore);
    }
    for (auto data : {std::pair{dr[0].radial.at(memory_t::host), dr[0].radial.size()},
                      std::pair{dr[0].surface.at(memory_t::host), dr[0].surface.size()}}) {
        ctx.comm().bcast(data.first, data.second, 0);
    }
    xc_geometry_direction_t geometry(1);
    geometry.atoms[0] = {0.27, -0.13, 0.19};
    geometry.lattice  = {0.46, -0.11, 0, 0.21, 0.17, 0, 0, 0.04, -0.22};
    auto a0           = uc.lattice_vectors();
    auto x0           = uc.get_cartesian_coordinates(uc.atom(0).position());
    auto set_cell     = [&](double t) {
        auto a = a0;
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                a(i, j) += t * geometry.lattice[i + 3 * j];
        uc.set_lattice_vectors(a);
        auto x = x0;
        for (int i = 0; i < 3; ++i)
            x[i] += t * geometry.atoms[0][i];
        uc.atom(0).set_position(uc.get_fractional_coordinates(x));
        ctx.update();
        ks.update();
    };
    Density d(ctx, true);
    auto orbitals = [&](double t) {
        set_cell(t);
        auto v = rb.spherical_potential_;
        for (size_t ir = 0; ir < v.size(); ++ir)
            v[ir] += t * dv[ir];
        auto b = std::make_shared<LAPW_radial_basis>(uc, relativity_t::none, std::vector<std::vector<double>>{v}, xc);
        size_t k{0};
        for (auto it : ks.spl_num_kpoints()) {
            auto& kp   = *ks.get<double>(it.i);
            auto& slab = kp.fv_eigen_vectors_slab();
            for (int s = 0; s < ctx.num_spins(); ++s) {
                remap_lapw_evec_to_slab(kp.gkvec().num_gvec(), uc.mt_lo_basis_size(), ctx.num_fv_states(), z[k++], slab,
                                        kp.comm());
                kp.generate_lapw_wave_functions(slab, kp.spinor_wave_functions(), s, *b);
            }
        }
        d.generate<double>(ks, *b, false, false, true);
        return std::pair{field_values(d, d.kinetic_density()),
                         matrix_values(ks, Hamiltonian0<double>(h0.potential(), b))};
    };
    auto base          = lapw_valence_fields(ks, basis, p);
    auto result        = field_values(base.rho, base.tau);
    auto tangent       = lapw_valence_fields(ks, basis, p, &geometry, &dr);
    auto deriv         = field_values(tangent.rho, tangent.tau);
    constexpr double h = 4e-4;
    LAPW_matrix_response matrix_direction(h0, &geometry, &dr, {dv});
    auto ds              = matrix_values(ks, h0, &matrix_direction);
    auto [reference, s0] = orbitals(0);
    auto [plus, sp]      = orbitals(h);
    auto [minus, sm]     = orbitals(-h);
    set_cell(0);
    std::array<double, 2> error{};
    for (size_t i = 0; i < result.size(); ++i) {
        double fd  = (plus[i] - minus[i]) / (2 * h);
        auto check = [](double computed, double expected) {
            double e = std::abs(computed - expected) / (1 + std::abs(expected));
            return std::isfinite(e) ? e : std::numeric_limits<double>::infinity();
        };
        error[0] = std::max(error[0], check(result[i], reference[i]));
        error[1] = std::max(error[1], check(deriv[i], fd));
    }
    auto err = derivative_error(ctx, ds, sp, sm, h);
    if (err > 2e-6) {
        std::cerr << "LAPW overlap/Hamiltonian derivative error: " << err << '\n';
        return 1;
    }
    ctx.comm().allreduce<double, mpi::op_t::max>(error.data(), 2);
    if (error[0] > 2e-8 || error[1] > 2e-5) {
        std::cerr << "LAPW valence field and basis derivative errors: " << error[0] << ", " << error[1] << '\n';
        return 1;
    }
    return 0;
}

int
check_valence_response(Hamiltonian0<double> const& h0)
{
    auto& ctx = h0.ctx();
    K_point_set ks(ctx);
    ks.add_kpoint({0.07, -0.03, 0.02}, 0.35);
    ks.add_kpoint({0.11, 0.08, -0.04}, 0.65);
    ks.initialize();
    auto direction = [](auto const& kp, int spin, auto& dh, auto& ds) {
        for (int j = 0; j < dh.num_cols_local(); ++j) {
            for (int i = 0; i < dh.num_rows_local(); ++i) {
                int a = dh.irow(i), b = dh.icol(j);
                dh(i, j) = a == b ? (1 - 2 * spin) * (kp.weight() + 0.03 * a)
                                  : std::complex<double>{0.05, 0.02 * (a - b)} / (1.0 + a + b);
                ds(i, j) = (a == b ? 0.03 : 0.01) / (1.0 + a + b);
            }
        }
    };
    std::vector<LAPW_valence_response::matrix_t> eigenvectors;
    auto sample = [&](double step) {
        if (step == 0)
            eigenvectors.clear();
        using matrix_t = LAPW_valence_response::matrix_t;
        std::vector<mdarray<std::complex<double>, 2>> vectors;
        for (auto it : ks.spl_num_kpoints()) {
            auto& kp = *ks.get<double>(it.i);
            Hamiltonian_k<double> hk(h0, kp);
            int n = kp.gklo_basis_size(), bs = ctx.cyclic_block_size();
            auto matrix = [&] {
                return matrix_t(n, n, ctx.blacs_grid(), bs, bs, get_memory_pool(ctx.gen_evp_solver().host_memory_t()));
            };
            auto h = matrix(), s = matrix(), dh = matrix(), ds = matrix(), c = matrix();
            for (int spin = 0; spin < ctx.num_spins(); ++spin) {
                hk.set_fv_h_o(spin, h, s);
                direction(kp, spin, dh, ds);
                for (int j = 0; j < h.num_cols_local(); ++j) {
                    for (int i = 0; i < h.num_rows_local(); ++i) {
                        h(i, j) += step * dh(i, j);
                        s(i, j) += step * ds(i, j);
                    }
                }
                std::vector<double> e(n);
                if (ctx.gen_evp_solver().solve(n, n, h, s, e.data(), c)) {
                    RTE_THROW("Failed to diagonalize perturbed LAPW Hamiltonian");
                }
                vectors.push_back(c.get_full_matrix());
                if (step == 0) {
                    eigenvectors.push_back(std::move(c));
                    c = matrix();
                }
                for (int b = 0; b < ctx.num_bands(); ++b) {
                    kp.band_energy(b, spin, e[b]);
                }
            }
        }
        ks.sync_band<double, sync_band_t::energy>();
        ks.find_band_occupancies<double>();
        std::vector<std::complex<double>> density;
        size_t k{0};
        for (auto it : ks.spl_num_kpoints()) {
            auto const& kp = *ks.get<double>(it.i);
            for (int spin = 0; spin < ctx.num_spins(); ++spin) {
                auto const& c = vectors[k++];
                for (int j = 0; j < static_cast<int>(c.size(0)); ++j) {
                    for (int i = 0; i < static_cast<int>(c.size(0)); ++i) {
                        std::complex<double> p{0};
                        for (int b = 0; b < ctx.num_bands(); ++b) {
                            p += c(i, b) * kp.band_occupancy(b, spin) * std::conj(c(j, b));
                        }
                        density.push_back(p);
                    }
                }
            }
        }
        return std::tuple{std::move(density), ks.valence_eval_sum(), ks.entropy_sum()};
    };
    auto reference = std::get<0>(sample(0));
    LAPW_valence_response valence(h0, ks);
    auto base = valence.density_matrices();
    if (check_valence_fields(ks, h0, base, eigenvectors))
        return 1;
    auto response      = valence.apply(direction);
    constexpr double h = 1e-5;
    auto [p1, e1, s1]  = sample(h);
    auto [p0, e0, s0]  = sample(-h);
    size_t i{0};
    double err{0};
    auto check = [&](auto v, auto fd) {
        double diff = std::abs(v - fd) / (1 + std::abs(fd));
        err         = std::isfinite(diff) ? std::max(err, diff) : std::numeric_limits<double>::infinity();
    };
    for (auto const& p : base) {
        for (size_t j = 0; j < p.size(); ++j, ++i) {
            check(p[j], reference[i]);
        }
    }
    i = 0;
    for (auto const& p : response.density) {
        for (size_t j = 0; j < p.size(); ++j, ++i) {
            check(p[j], (p1[i] - p0[i]) / (2 * h));
        }
    }
    check(response.band_energy, (e1 - e0) / (2 * h));
    check(response.entropy, (s1 - s0) / (2 * h));
    ctx.comm().allreduce<double, mpi::op_t::max>(&err, 1);
    if (err > 1e-5) {
        std::cerr << "LAPW valence response finite difference error: " << err << '\n';
        return 1;
    }
    return 0;
}

int
test_lapw_xc_scf(bool collinear)
{
    auto config                          = R"({"parameters": {
        "electronic_structure_method": "full_potential_lapwlo", "use_symmetry": false,
        "pw_cutoff": 5.0, "gk_cutoff": 1.5, "num_bands": 4, "xc_functionals": [],
        "core_relativity": "none", "valence_relativity": "none", "auto_rmt": 0,
        "lmax_apw": 3, "lmax_rho": 6, "lmax_pot": 6, "smearing_width": 0.01
    }, "control": {"processing_unit": "CPU", "verbosity": 0, "use_second_variation": false},
    "iterative_solver": {"type": "exact", "min_tolerance": 1e-11},
    "mixer": {"type": "linear", "beta": 0.4, "use_hartree": false}})"_json;
    config["parameters"]["num_mag_dims"] = collinear ? 1 : 0;
    Simulation_context ctx(config);
    auto& cell = ctx.unit_cell();
    cell.set_lattice_vectors({{6, 0, 0}, {0, 7, 0}, {0, 0, 8}});
    auto label = collinear ? "Li" : "He";
    auto& type = cell.add_atom_type(label);
    type.zn(collinear ? 3 : 2);
    if (collinear) {
        type.set_configuration(1, 0, 1, 2, true);
    }
    type.set_radial_grid(radial_grid_t::power, 201, 1e-5, 1.8, 2.0);
    auto grid = Radial_grid_factory<double>(radial_grid_t::power, 3000, 1e-7, 20.0, 3.0);
    std::vector<double> rho(grid.num_points());
    for (int ir = 0; ir < grid.num_points(); ++ir) {
        rho[ir] = collinear ? (54 * std::exp(-6 * grid[ir]) + std::exp(-2 * grid[ir])) / pi
                            : (16 / pi) * std::exp(-4 * grid[ir]);
    }
    type.free_atom_density(rho);
    type.set_free_atom_radial_grid(std::move(grid));
    for (int l = 0; l <= 3; ++l) {
        int auto_enu = collinear && l == 2 ? 1 : 0;
        type.add_aw_descriptor(l + 1, l, -0.3, 0, auto_enu);
        type.add_aw_descriptor(l + 1, l, -0.3, 1, auto_enu);
    }
    type.add_lo_descriptor(0, 1, 0, -0.7, 0, 0);
    type.add_lo_descriptor(0, 1, 0, -0.7, 1, 0);
    cell.add_atom(label, {0.41, 0.43, 0.46}, {0, 0, collinear ? 0.5 : 0.0});
    auto points = std::make_shared<xc_point_set_t>(ctx);
    std::array<double, 3> centre{6 * 0.41, 7 * 0.43, 8 * 0.46};
    auto add = [&](std::array<double, 3> xyz, double weight) {
        if (ctx.comm().rank() == 0) {
            points->coordinates.push_back(xyz);
            points->energy_weights.push_back(weight);
            points->descriptor_weights.push_back(weight);
        }
    };
    constexpr int n = 10;
    for (int z = 0; z < n; ++z) {
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                std::array<double, 3> xyz{6 * (x + 0.37) / n, 7 * (y + 0.29) / n, 8 * (z + 0.41) / n};
                if (std::hypot(xyz[0] - centre[0], xyz[1] - centre[1], xyz[2] - centre[2]) > type.mt_radius()) {
                    add(xyz, 336.0 / (n * n * n));
                }
            }
        }
    }
    // Resolve the core on radial shells rather than sampling it on the coarse interstitial grid.
    auto const& radial = type.radial_grid();
    for (int ir = 1; ir + 1 < radial.num_points(); ++ir) {
        double r = radial[ir], dr = (radial[ir + 1] - radial[ir - 1]) / 2;
        for (int axis = 0; axis < 3; ++axis) {
            for (int sign : {-1, 1}) {
                auto xyz = centre;
                xyz[axis] += sign * r;
                add(xyz, fourpi * r * r * dr / 6);
            }
        }
    }
    if (!points->coordinates.empty()) {
        points->block_sizes   = {static_cast<int>(points->coordinates.size())};
        points->block_centres = {centre};
    }
    ctx.cb().external_xc_points_ = points;
    int calls{0};
    double strength{1};
    double spin_difference{0};
    ctx.cb().external_xc_ = [&](Simulation_context const& context, xc_callback_input_t const& in,
                                xc_callback_output_t& out) {
        ++calls;
        spin_difference = 0;
        for (int s = 0; s < in.num_spins; ++s) {
            for (int p = 0; p < in.num_points; ++p) {
                int i       = p + s * in.num_points;
                double w    = strength * 0.1 * in.points->energy_weights[p];
                out.vrho[i] = -(0.1 + 0.05 * s) * w * in.rho[i];
                out.vtau[i] = (0.03 + 0.01 * s) * w * in.tau[i];
                double e    = 0.5 * (in.rho[i] * out.vrho[i] + in.tau[i] * out.vtau[i]);
                for (int x = 0; x < 3; ++x) {
                    int j            = p + in.num_points * (x + 3 * s);
                    out.vgradient[j] = 0.002 * w * in.gradient[j];
                    e += 0.5 * in.gradient[j] * out.vgradient[j];
                }
                out.energy += e;
                if (out.geometry) {
                    out.geometry->energy_weights[p] += e / in.points->energy_weights[p];
                }
                if (s == 1) {
                    spin_difference += w * std::abs(in.rho[i] - in.rho[p]);
                }
            }
        }
        context.comm().allreduce(&out.energy, 1);
        context.comm().allreduce(&spin_difference, 1);
    };
    auto reference_points  = points->coordinates;
    auto reference_weights = points->energy_weights;
    auto x_velocity        = [&](size_t p) {
        auto const& xyz = reference_points[p];
        double r        = std::hypot(xyz[0] - centre[0], xyz[1] - centre[1], xyz[2] - centre[2]);
        return r < type.mt_radius() ? 1 + 0.1 * r * r : 0.17;
    };
    ctx.cb().external_xc_geometry_ = ctx.cb().external_xc_;
    ctx.cb().external_xc_pullback_ = [&](auto const& c, auto const&, auto const& d, auto& out) {
        for (size_t j = 0; j < reference_points.size(); ++j) {
            out.atoms[0][0] += x_velocity(j) * d.coordinates[j][0] + 0.12 * reference_weights[j] * d.energy_weights[j];
        }
        c.comm().allreduce(&out.atoms[0][0], 1);
    };
    ctx.cb().external_xc_quadrature_direction_ = [&](auto const&, auto const&, auto const& dir, auto& out) {
        double u = dir.atoms[0][0];
        for (size_t j = 0; j < reference_points.size(); ++j) {
            out.coordinates[j][0] = u * x_velocity(j);
            out.energy_weights[j] = u * 0.12 * reference_weights[j];
        }
        for (auto& c : out.block_centres)
            c[0] = u;
    };
    ctx.cb().external_xc_response_ = [&](auto const&, auto const& in, auto const& dir, auto& out) {
        for (int s = 0; s < in.num_spins; ++s)
            for (int p = 0; p < in.num_points; ++p) {
                int i       = p + s * in.num_points;
                double w    = 0.1 * strength * in.points->energy_weights[p];
                double dw   = dir.geometry ? 0.1 * strength * dir.geometry->energy_weights[p] : 0;
                out.vrho[i] = -(0.1 + 0.05 * s) * (w * dir.rho[i] + dw * in.rho[i]);
                out.vtau[i] = (0.03 + 0.01 * s) * (w * dir.tau[i] + dw * in.tau[i]);
                for (int x = 0; x < 3; ++x) {
                    int j            = p + in.num_points * (x + 3 * s);
                    out.vgradient[j] = 0.002 * (w * dir.gradient[j] + dw * in.gradient[j]);
                }
            }
    };
    ctx.initialize();
    K_point_set ks(ctx);
    ks.add_kpoint({0.07, -0.03, 0.02}, 1);
    ks.initialize();
    DFT_ground_state gs(ks);
    gs.initial_state();
    auto const result     = gs.find(1e-9, 1e-10, 1e-11, 120, false);
    auto const& potential = gs.potential();
    auto c                = potential.lapw_xc_contractions(gs.density());
    auto energy           = potential.energy_exc(gs.density());
    if (!result.at("converged").get<bool>() || !std::isfinite(energy) || std::abs(c.tau) < 1e-8 || calls < 2 ||
        (collinear && spin_difference < 1e-6) || std::abs(c.rho + c.magnetic + c.tau - 2 * energy) > 1e-8) {
        std::cerr << "SCF converged: " << result.at("converged") << ", spin difference: " << spin_difference
                  << ", tau contraction: " << c.tau
                  << ", XC contraction residual: " << c.rho + c.magnetic + c.tau - 2 * energy << '\n';
        return 1;
    }
    // At fixed density, occupations and radial basis the band-energy derivative is the valence XC contraction.
    auto basis = potential.create_lapw_basis();
    double core_term{0};
    double radial_response_error{0};
    if (ctx.comm().rank() == 0) {
        auto const& rb   = basis->radial_basis(atom_index_t::global(0));
        auto const& core = *rb.point_core_;
        auto const& xc   = potential.lapw_point_xc()->core[0];
        for (size_t ir = 0; ir < core.rho.size(); ++ir) {
            core_term += core.rho[ir] * xc[0][ir] + core.tau[ir] * xc[1][ir];
        }
        if (collinear) {
            std::vector<double> dv = radial.values();
            auto const& vs         = rb.spherical_potential_;
            auto dcore             = core.orbital_response(type, vs, xc, dv, xc);
            auto perturbed         = [&](double h) {
                auto v = vs;
                auto x = xc;
                for (size_t i = 0; i < v.size(); ++i) {
                    v[i] += h * dv[i];
                    for (auto& f : x) {
                        f[i] *= 1 + h;
                    }
                }
                auto rb1         = std::make_unique<lapw_radial_basis_t>(type, relativity_t::none, v);
                rb1->point_core_ = std::make_unique<lapw_point_core_t>(type, v, std::move(x));
                if (rb1->find_enu() || rb1->generate_radial_functions()) {
                    RTE_THROW("Failed to generate perturbed radial basis");
                }
                return std::pair{std::move(rb1), Radial_solver(type.zn(), v, radial)};
            };
            constexpr double h = 1e-3;
            auto p = perturbed(h), m = perturbed(-h);
            auto check = [&](double plus, double minus, double deriv) {
                double fd = (plus - minus) / (2 * h);
                if (!std::isfinite(fd) || !std::isfinite(deriv)) {
                    radial_response_error = std::numeric_limits<double>::infinity();
                } else {
                    radial_response_error = std::max(radial_response_error, std::abs(fd - deriv) / (1 + std::abs(fd)));
                }
            };
            auto const& cp      = p.first->point_core_->states.at(0).front();
            auto const& cm      = m.first->point_core_->states.at(0).front();
            auto const& tangent = dcore.at(0).front();
            check(cp.energy, cm.energy, tangent.energy);
            for (size_t i = 0; i < dv.size(); ++i) {
                check(cp.rho[i], cm.rho[i], tangent.rho[i]);
                check(cp.tau[i], cm.tau[i], tangent.tau[i]);
            }
            Radial_solver solver(type.zn(), vs, radial);
            for (int dme : {0, 1, 2}) {
                auto [f, df] = solver.solve_potential_response(dme, 0, -0.3, dv);
                core.project_response(0, radial, f, df, dcore);
                auto fp = p.second.solve(relativity_t::none, dme, 0, -0.3);
                auto fm = m.second.solve(relativity_t::none, dme, 0, -0.3);
                p.first->point_core_->project(0, radial, fp);
                m.first->point_core_->project(0, radial, fm);
                for (size_t i = 0; i < dv.size(); ++i) {
                    check(fp.p[i], fm.p[i], df.p[i]);
                    check(fp.rdudr[i], fm.rdudr[i], df.rdudr[i]);
                }
                for (int i = 0; i < 3; ++i) {
                    check(fp.uderiv[i], fm.uderiv[i], df.uderiv[i]);
                }
            }
            auto dr = rb.potential_response(dv, dcore);
            for (size_t j = 0; j < dr.radial.size(); ++j) {
                check(p.first->radial_functions_[j], m.first->radial_functions_[j], dr.radial[j]);
            }
            for (size_t j = 0; j < dr.surface.size(); ++j) {
                check(p.first->surface_derivatives_[j], m.first->surface_derivatives_[j], dr.surface[j]);
            }

            // Recompute the same three plane waves at displaced atoms in a strained cell.
            int miller[] = {0, 0, 0, 1, 0, -1, 0, -1, 1};
            r3::vector<double> k{0.07, -0.03, 0.02}, dx{0.24, -0.17, 0.32};
            r3::matrix<double> strain;
            strain(0, 0) = 0.13;
            strain(0, 1) = strain(1, 0) = -0.23;
            auto L                      = cell.lattice_vectors();
            auto pos = cell.atom(0).position(), x = cell.get_cartesian_coordinates(pos);
            auto gvec = [&] {
                return fft::Gvec(k, cell.reciprocal_lattice_vectors(), 3, miller, mpi::Communicator::self(), false);
            };
            auto g = gvec();
            Matching_coefficients match(cell, g);
            auto matrix = [&] { return mdarray<std::complex<double>, 2>({3, type.mt_aw_basis_size()}); };
            auto geom = matrix(), pot = matrix();
            match.generate_geometry_response<true>(cell.atom(0), dx, strain, geom, rb);
            match.generate_potential_response<true>(cell.atom(0), dr, pot, rb);
            auto shifted = [&](double step, auto const& basis) {
                cell.set_lattice_vectors(L + dot(strain, L) * step);
                cell.atom(0).set_position(cell.get_fractional_coordinates(x + dx * step));
                auto gv = gvec();
                auto a  = matrix();
                Matching_coefficients(cell, gv).generate<true>(cell.atom(0), a, basis);
                return a;
            };
            auto ap = shifted(h, *p.first), am = shifted(-h, *m.first);
            cell.set_lattice_vectors(L);
            cell.atom(0).set_position(pos);
            for (size_t j = 0; j < pot.size(); ++j) {
                auto deriv = geom[j] + pot[j];
                check(ap[j].real(), am[j].real(), deriv.real());
                check(ap[j].imag(), am[j].imag(), deriv.imag());
            }
        }
    }
    ctx.comm().bcast(&radial_response_error, 1, 0);
    if (radial_response_error > 2e-5) {
        std::cerr << "Radial response error: " << radial_response_error << '\n';
        return 1;
    }
    ctx.comm().bcast(&core_term, 1, 0);
    auto bands = [&](double scale) {
        strength = scale;
        Potential p(ctx);
        p.generate(gs.density(), false, true);
        Hamiltonian0<double> h(p, basis);
        diagonalize<double, double>(h, ks, 1e-11, 1);
        auto sum = ks.valence_eval_sum();
        axpy(scale - 1, gs.potential().hartree_potential(), p.effective_potential());
        return std::pair{sum, matrix_values(ks, Hamiltonian0<double>(p, basis))};
    };
    constexpr double eps  = 1e-4;
    auto [eplus, mplus]   = bands(1 + eps);
    auto [eminus, mminus] = bands(1 - eps);
    double slope          = (eplus - eminus) / (2 * eps);
    double expected       = c.rho + c.magnetic + c.tau - core_term;
    if (!std::isfinite(slope) || std::abs(slope - expected) > 1e-7) {
        std::cerr << "Band-energy derivative: " << slope << ", valence XC contraction: " << expected << '\n';
        return 1;
    }
    strength         = 1;
    auto explicit_xc = potential.external_xc_geometry(gs.density());
    auto flatten     = [&](lapw_xc_field_adjoint_t const& x) {
        std::vector<std::complex<double>> v;
        for (auto const* f : {&x.rho, &x.tau})
            for (auto const& spin : *f)
                for (auto z : spin.f_pw_local())
                    v.push_back(z);
        for (auto it : cell.spl_num_atoms())
            for (int part = 0; part < 2; ++part) {
                auto const& core = x.core[it.i][part];
                v.insert(v.end(), core.begin(), core.end());
                for (auto const& mt : x.local[it.i][part])
                    v.insert(v.end(), mt.at(memory_t::host), mt.at(memory_t::host) + mt.size());
            }
        return v;
    };
    xc_geometry_direction_t direction(1);
    direction.atoms[0][0] = 1;
    auto joint            = flatten(
            potential.lapw_xc_response(gs.density(), &gs.density(), &gs.density().kinetic_density(), &direction));
    Density perturbed(ctx, true);
    auto pos           = cell.atom(0).position();
    auto lattice       = cell.lattice_vectors();
    auto move_geometry = [&](xc_geometry_direction_t const& dir, double t) {
        double h = t * dir.atoms[0][0];
        auto a   = lattice;
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                a(i, j) += t * dir.lattice[i + 3 * j];
        cell.set_lattice_vectors(a);
        cell.atom(0).set_position(cell.get_fractional_coordinates(dot(lattice, pos) + r3::vector<double>{h, 0, 0}));
        auto q                = std::make_shared<xc_point_set_t>(ctx);
        q->coordinates        = reference_points;
        q->energy_weights     = reference_weights;
        q->descriptor_weights = points->descriptor_weights;
        q->block_sizes        = points->block_sizes;
        q->block_centres      = points->block_centres;
        for (auto& b : q->block_centres) {
            b[0] += h;
        }
        ctx.cb().external_xc_points_ = q;
        for (size_t j = 0; j < reference_points.size(); ++j) {
            q->coordinates[j][0] = reference_points[j][0] + h * x_velocity(j);
            q->energy_weights[j] = reference_weights[j] * (1 + 0.12 * h);
        }
    };
    auto xc_at = [&](double h) {
        move_geometry(direction, h);
        Potential p(ctx);
        p.xc(gs.density());
        double e = p.energy_exc(gs.density());
        copy(gs.density(), perturbed);
        for (int s = 0; s < ctx.num_spins(); ++s) {
            perturbed.component(s) *= 1 + h;
            perturbed.kinetic_density().component(s) *= 1 + h;
        }
        p.xc(perturbed);
        return std::pair{e, flatten(*p.lapw_point_xc())};
    };
    auto [forward, xplus]   = xc_at(eps);
    auto [backward, xminus] = xc_at(-eps);
    double fd               = (forward - backward) / (2 * eps);
    auto hv_error           = derivative_error(ctx, joint, xplus, xminus, eps);
    if (hv_error > 2e-6) {
        std::cerr << "LAPW joint XC Hessian / moving quadrature error: " << hv_error << '\n';
        return 1;
    }
    cell.atom(0).set_position(pos);
    ctx.cb().external_xc_points_ = points;
    if (!std::isfinite(fd) || std::abs(fd - explicit_xc.atoms[0][0]) > 1e-6) {
        std::cerr << "Explicit point XC geometry: " << explicit_xc.atoms[0][0] << ", finite difference: " << fd << '\n';
        return 1;
    }
    Hamiltonian0<double> h0(gs.potential(), basis);
    LAPW_matrix_response fields(h0, nullptr, nullptr, {}, &gs.potential().hartree_potential(),
                                potential.lapw_point_xc());
    auto err = derivative_error(ctx, matrix_values(ks, h0, &fields), mplus, mminus, eps);
    if (err > 2e-8) {
        std::cerr << "LAPW Hartree/XC Hamiltonian derivative error: " << err << '\n';
        return 1;
    }
    if (check_sampling_derivative(gs.density(), centre) || check_valence_response(h0))
        return 1;

    // Change the potential at fixed SCF input, then rebuild the core, radial basis,
    // wave functions and occupations as in a normal density update.
    auto step = [&](double t, bool analytic) {
        strength = 1 + t;
        Potential p(ctx);
        p.generate(gs.density(), false, true);
        auto const& dv = gs.potential().hartree_potential();
        axpy(t, dv, p.effective_potential());
        p.effective_potential().mt().sync(cell.spl_num_atoms());
        auto b = p.create_lapw_basis();
        Hamiltonian0<double> h(p, b);
        diagonalize<double, double>(h, ks, 1e-11, 1);
        ks.find_band_occupancies<double>();
        if (analytic) {
            LAPW_response solver(h, ks);
            auto result = solver.potential_response(dv, *p.lapw_point_xc());
            auto values = field_values(result.rho, result.tau);
            values.insert(values.end(), {result.band_energy, result.core_energy, result.entropy});
            return values;
        }
        Density d(ctx, true);
        d.generate_core_charge_density(p.get_spherical_potential(), b.get());
        d.generate<double>(ks, *b, false, true, true);
        auto values = field_values(d, d.kinetic_density());
        values.insert(values.end(), {ks.valence_eval_sum(), d.core_eval_sum(), ks.entropy_sum()});
        return values;
    };
    auto tangent = step(0, true);
    auto high = step(eps, false), low = step(-eps, false);
    double orbital_error = derivative_error(ctx, tangent, high, low, eps);
    if (orbital_error > 2e-5) {
        std::cerr << "LAPW orbital field/energy response error: " << orbital_error << '\n';
        return 1;
    }
    strength = 1;
    diagonalize<double, double>(h0, ks, 1e-11, 1);
    ks.find_band_occupancies<double>();
    LAPW_response solver(h0, ks);
    std::array<xc_geometry_direction_t, 3> dirs{direction, xc_geometry_direction_t(1), xc_geometry_direction_t(1)};
    // Normal xx and simple xy strain, with the atom following the cell at fixed fractional position.
    dirs[1].lattice[0]  = lattice(0, 0);
    dirs[1].atoms[0][0] = centre[0];
    dirs[2].lattice[3]  = lattice(1, 1);
    dirs[2].atoms[0][0] = centre[1];
    std::array<std::vector<double>, 3> deriv;
    std::array<double, 3> slopes{};
    for (size_t j = 0; j < dirs.size(); ++j) {
        auto sc  = solver.geometry_response(gs.density(), dirs[j], 1e-7, 64);
        deriv[j] = field_values(sc.rho, sc.tau);
        deriv[j].insert(deriv[j].end(), {sc.band_energy, sc.core_energy, sc.entropy});
        slopes[j] = solver.free_energy_derivative(gs.density(), dirs[j], sc, explicit_xc);
    }
    if (!collinear) {
        auto const& force = gs.forces().calc_forces_total();
        auto stress       = gs.stress().calc_stress_total();
        std::array<double, 3> public_slopes{-force(0, 0), cell.omega() * stress(0, 0), cell.omega() * stress(0, 1)};
        for (size_t j = 0; j < dirs.size(); ++j) {
            if (!std::isfinite(public_slopes[j]) || std::abs(public_slopes[j] - slopes[j]) > 2e-7)
                return 1;
            slopes[j] = public_slopes[j];
        }
    }
    auto independent_scf = [&](xc_geometry_direction_t const& dir, double t) {
        move_geometry(dir, t);
        ctx.update();
        ks.update();
        DFT_ground_state displaced(ks);
        displaced.initial_state();
        if (!displaced.find(1e-11, 1e-12, 1e-11, 140, false).at("converged").get<bool>()) {
            RTE_THROW("Displaced LAPW reference calculation did not converge");
        }
        auto const& d = displaced.density();
        auto v        = field_values(d, d.kinetic_density());
        v.insert(v.end(), {ks.valence_eval_sum(), d.core_eval_sum(), ks.entropy_sum()});
        return std::pair{std::move(v), displaced.total_energy() + ks.entropy_sum()};
    };
    for (size_t j = 0; j < dirs.size(); ++j) {
        auto plus = independent_scf(dirs[j], eps), minus = independent_scf(dirs[j], -eps);
        double sc_error = derivative_error(ctx, deriv[j], plus.first, minus.first, eps);
        double fd_free  = (plus.second - minus.second) / (2 * eps);
        if (!std::isfinite(fd_free) || std::abs(fd_free - slopes[j]) > 2e-6 || sc_error > 2e-5) {
            std::cerr << "LAPW direction " << j << ", free-energy derivative: " << slopes[j]
                      << ", finite difference: " << fd_free << ", field error: " << sc_error << '\n';
            return 1;
        }
    }
    return 0;
}

int
main(int argc, char** argv)
{
    sirius::initialize(1);
    auto status = test_lapw_xc_scf(argc > 1 && std::string(argv[1]) == "collinear");
    sirius::finalize();
    return status;
}
