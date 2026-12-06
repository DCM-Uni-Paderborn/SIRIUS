/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "lapw_matrix_response.hpp"
#include "lapw/valence_map.hpp"

namespace sirius {
namespace {

using zmat        = matrix<std::complex<double>>;
using dist_matrix = la::dmatrix<std::complex<double>>;

// The sphere form factor is R^3 j_1(z)/z, with derivative -R^4 j_2(z)/z for z=|G|R.
std::vector<std::complex<double>>
mask_derivative(Unit_cell const& uc, fft::Gvec const& gvec, xc_geometry_direction_t const& direction,
                r3::matrix<double> const& strain)
{
    std::vector<std::complex<double>> mask(gvec.num_gvec());
    double trace = strain(0, 0) + strain(1, 1) + strain(2, 2);
    for (int ig = 0; ig < gvec.num_gvec(); ++ig) {
        auto g     = gvec.gvec_cart(gvec_index_t::global(ig));
        auto dg    = dot(transpose(strain), g) * (-1.);
        double len = g.length(), dl = len == 0 ? 0 : dot(dg, g) / len;
        for (int ia = 0; ia < uc.num_atoms(); ++ia) {
            auto const& atom = uc.atom(ia);
            auto x           = uc.get_cartesian_coordinates(atom.position());
            auto const& d    = direction.atoms[ia];
            r3::vector<double> dx{d[0], d[1], d[2]};
            double r = atom.mt_radius(), z = len * r;
            double f  = std::pow(r, 3) * (z == 0 ? 1. / 3 : gsl_sf_bessel_j1(z) / z);
            double df = z == 0 ? 0 : -std::pow(r, 4) * gsl_sf_bessel_j2(z) / z * dl;
            mask[ig] -= (fourpi / uc.omega()) * std::exp(std::complex<double>(0, -dot(g, x))) *
                        (df - f * std::complex<double>(trace, dot(dg, x) + dot(g, dx)));
        }
    }
    return mask;
}

// Project d(M^H A M) directly into the local block of the distributed PW/LO matrix.
void
add_projected(zmat const& m, zmat const& dm, zmat const& a, zmat const& da, dist_matrix& out)
{
    int mt = a.size(0), nr = out.num_rows_local(), nc = out.num_cols_local();
    if (!nr || !nc)
        return;
    zmat row({mt, nr}), drow({mt, nr}), col({mt, nc}), dcol({mt, nc}), work({mt, nc});
    for (int j = 0; j < nr; ++j) {
        std::copy_n(m.at(memory_t::host, 0, out.irow(j)), mt, row.at(memory_t::host, 0, j));
        std::copy_n(dm.at(memory_t::host, 0, out.irow(j)), mt, drow.at(memory_t::host, 0, j));
    }
    for (int j = 0; j < nc; ++j) {
        std::copy_n(m.at(memory_t::host, 0, out.icol(j)), mt, col.at(memory_t::host, 0, j));
        std::copy_n(dm.at(memory_t::host, 0, out.icol(j)), mt, dcol.at(memory_t::host, 0, j));
    }
    auto blas = la::wrap(la::lib_t::blas);
    auto one = la::constant<std::complex<double>>::one(), zero = la::constant<std::complex<double>>::zero();
    auto right = [&](zmat const& op, zmat const& c, auto beta) {
        blas.gemm('N', 'N', mt, nc, mt, &one, op.at(memory_t::host), op.ld(), c.at(memory_t::host), c.ld(), &beta,
                  work.at(memory_t::host), work.ld());
    };
    auto left = [&](zmat const& r) {
        blas.gemm('C', 'N', nr, nc, mt, &one, r.at(memory_t::host), r.ld(), work.at(memory_t::host), work.ld(), &one,
                  out.at(memory_t::host), out.ld());
    };
    right(a, col, zero);
    left(drow);
    right(a, dcol, zero);
    if (da.size())
        right(da, col, one);
    left(row);
}

} // namespace

void
lapw_overlap_response(K_point<double> const& kp, LAPW_radial_basis const& basis,
                      xc_geometry_direction_t const* geometry,
                      std::vector<lapw_radial_basis_t::radial_response_t> const* radial, dist_matrix& ds)
{
    auto const& ctx = kp.ctx();
    auto const& uc  = ctx.unit_cell();
    if (!ctx.full_potential() || ctx.valence_relativity() != relativity_t::none || (!geometry && !radial) ||
        (geometry && geometry->atoms.size() != static_cast<size_t>(uc.num_atoms())) ||
        (radial && radial->size() != static_cast<size_t>(uc.num_atom_symmetry_classes()))) {
        RTE_THROW("Invalid nonrelativistic LAPW overlap direction");
    }
    auto strain = geometry ? lapw_strain(uc, *geometry) : r3::matrix<double>{};
    ds.zero();
    if (geometry) {
        auto mask = mask_derivative(uc, ctx.gvec(), *geometry, strain);
        for (int j = 0; j < kp.num_gkvec_col(); ++j) {
            auto gj = kp.gkvec_col().gvec(gvec_index_t::local(j));
            for (int i = 0; i < kp.num_gkvec_row(); ++i) {
                auto gi  = kp.gkvec_row().gvec(gvec_index_t::local(i));
                ds(i, j) = mask[ctx.gvec().index_g12(gi, gj)];
            }
        }
    }
    int lo = kp.num_gkvec();
    for (int ia = 0; ia < uc.num_atoms(); ++ia) {
        auto const& atom = uc.atom(ia);
        auto const& type = atom.type();
        auto const& rb   = basis.radial_basis(atom_index_t::global(ia));
        auto const* dr   = radial ? &(*radial)[atom.symmetry_class().id()] : nullptr;
        auto d           = geometry ? geometry->atoms[ia] : std::array<double, 3>{};
        r3::vector<double> dx{d[0], d[1], d[2]};
        auto m  = lapw_atom_map(kp, atom, rb, lo, nullptr, nullptr, strain);
        auto dm = lapw_atom_map(kp, atom, rb, lo, dr, geometry ? &dx : nullptr, strain);
        int mt = type.mt_basis_size(), naw = type.mt_aw_basis_size(), nrf = type.mt_radial_basis_size();
        zmat a({mt, mt}), da;
        matrix<double> dori;
        if (dr) {
            da = zmat({mt, mt});
            da.zero();
            dori = matrix<double>({nrf, nrf});
            dori.zero();
            auto const& grid = type.radial_grid();
            Spline<double> f(grid);
            bool simple = ctx.cfg().settings().simple_lapw_ri();
            for (int j = 0; j < nrf; ++j) {
                for (int i = 0; i < j; ++i) {
                    if (type.indexr(i).am.l() != type.indexr(j).am.l())
                        continue;
                    for (int ir = 0; ir < grid.num_points(); ++ir) {
                        auto v = dr->radial(ir, i, 0) * rb.radial_function(ir, j) +
                                 rb.radial_function(ir, i) * dr->radial(ir, j, 0);
                        f(ir)  = simple ? v * grid[ir] * grid[ir] : v;
                    }
                    dori(i, j) = dori(j, i) = f.interpolate().integrate(simple ? 0 : 2);
                }
            }
        }
        a.zero();
        for (int j = 0; j < mt; ++j) {
            auto const& b = type.indexb(j);
            for (int i = 0; i < mt; ++i) {
                auto const& c = type.indexb(i);
                if (b.lm != c.lm)
                    continue;
                bool aw = i < naw && j < naw;
                a(i, j) = aw ? (i == j) : rb.o_radial_integral(c.am.l(), c.order, b.order);
                if (dr && !aw)
                    da(i, j) = dori(c.idxrf, b.idxrf);
            }
        }
        add_projected(m, dm, a, da, ds);
        lo += type.mt_lo_basis_size();
    }
}

} // namespace sirius
