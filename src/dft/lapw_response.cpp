/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "lapw_response.hpp"

namespace sirius {

LAPW_response::LAPW_response(Hamiltonian0<double> const& h, K_point_set& ks)
    : h_(h)
    , ks_(ks)
    , spectrum_(h, ks)
    , occupied_(spectrum_.density_matrices())
{
    if (!h.potential().lapw_point_xc())
        RTE_THROW("LAPW orbital response requires external point XC");
}

LAPW_response::result_t
LAPW_response::potential_response(Periodic_function<double> const& dv, lapw_xc_field_adjoint_t const& dxc,
                                  xc_geometry_direction_t const* geometry) const
{
    auto& ctx         = ks_.ctx();
    auto const& uc    = ctx.unit_cell();
    auto const& basis = h_.lapw_basis();
    auto const& xc    = h_.potential().lapw_point_xc()->core;
    auto const& split = uc.spl_num_atom_symmetry_classes();
    int nc            = uc.num_atom_symmetry_classes();
    std::vector<lapw_radial_basis_t::radial_response_t> dr;
    std::vector<std::vector<double>> dvs(nc);
    std::vector<std::array<std::vector<double>, 2>> core(nc);
    double core_energy{0};
    for (int ic = 0; ic < nc; ++ic) {
        auto const& cls = uc.atom_symmetry_class(ic);
        int ia = cls.atom_id(0), nr = cls.atom_type().num_mt_points();
        dvs[ic].resize(nr);
        // Poisson distributes spheres by atom, the radial solver by symmetry class.
        int owner = uc.spl_num_atoms().location(atom_index_t::global(ia)).ib;
        if (ctx.comm().rank() == owner) {
            for (int ir = 0; ir < nr; ++ir)
                dvs[ic][ir] = y00 * dv.mt()[ia](0, ir);
        }
        ctx.comm().bcast(dvs[ic].data(), nr, owner);
        dr.emplace_back(cls.atom_type());
        for (auto& f : core[ic])
            f.resize(nr);
    }
    ctx.comm().collective_call([&] {
        for (auto it : split) {
            int ic          = it.i;
            auto const& cls = uc.atom_symmetry_class(ic);
            auto const& rb  = basis.radial_basis(atom_index_t::global(cls.atom_id(0)));
            if (!rb.point_core_)
                RTE_THROW("Missing external-XC LAPW core on its symmetry-class owner");
            std::array<std::vector<double>, 2> x, dx;
            for (int q = 0; q < 2; ++q) {
                int nr = dvs[ic].size();
                x[q].resize(nr);
                dx[q].resize(nr);
                for (int j = 0; j < cls.num_atoms(); ++j) {
                    int ia = cls.atom_id(j);
                    for (int ir = 0; ir < nr; ++ir) {
                        x[q][ir] += xc[ia][q][ir] / cls.num_atoms();
                        dx[q][ir] += dxc.core.at(ia)[q].at(ir) / cls.num_atoms();
                    }
                }
            }
            auto const& c = *rb.point_core_;
            auto dc       = c.orbital_response(cls.atom_type(), rb.spherical_potential_, x, dvs[ic], dx);
            dr[ic]        = rb.potential_response(dvs[ic], dc);
            for (auto const& [l, shells] : dc) {
                for (size_t j = 0; j < shells.size(); ++j) {
                    double occ = c.occupations.at(l).at(j);
                    core_energy += cls.num_atoms() * occ * shells[j].energy;
                    for (size_t ir = 0; ir < dvs[ic].size(); ++ir) {
                        core[ic][0][ir] += occ * shells[j].rho[ir];
                        core[ic][1][ir] += occ * shells[j].tau[ir];
                    }
                }
            }
        }
    });
    ctx.comm().allreduce(&core_energy, 1);
    for (int ic = 0; ic < nc; ++ic) {
        int owner = split.location(atom_symmetry_class_index_t::global(ic)).ib;
        ctx.comm().bcast(dr[ic].radial.at(memory_t::host), dr[ic].radial.size(), owner);
        ctx.comm().bcast(dr[ic].surface.at(memory_t::host), dr[ic].surface.size(), owner);
        for (auto& f : core[ic])
            ctx.comm().bcast(f.data(), f.size(), owner);
    }
    LAPW_matrix_response matrices(h_, geometry, &dr, dvs, &dv, &dxc);
    auto bands  = spectrum_.apply([&](auto const& kp, int s, auto& dh, auto& ds) { matrices.apply(kp, s, dh, ds); });
    auto fields = lapw_valence_fields(ks_, basis, bands.density);
    auto moving = lapw_valence_fields(ks_, basis, occupied_, geometry, &dr);
    for (int s = 0; s < ctx.num_spins(); ++s) {
        axpy(1., moving.rho.component(s), fields.rho.component(s));
        axpy(1., moving.tau.component(s), fields.tau.component(s));
    }
    // Closed core shells contribute to the total fields, not the magnetization.
    for (auto it : uc.spl_num_atoms()) {
        auto const& atom = uc.atom(it.i);
        int ic           = atom.symmetry_class().id();
        for (int ir = 0; ir < atom.num_mt_points(); ++ir) {
            fields.rho.scalar().mt()[it.i](0, ir) += core[ic][0][ir] / y00;
            fields.tau.scalar().mt()[it.i](0, ir) += core[ic][1][ir] / y00;
        }
    }
    fields.rho.scalar().mt().sync(uc.spl_num_atoms());
    fields.tau.scalar().mt().sync(uc.spl_num_atoms());
    return {std::move(fields.rho), std::move(fields.tau), bands.band_energy, core_energy, bands.entropy};
}

} // namespace sirius
