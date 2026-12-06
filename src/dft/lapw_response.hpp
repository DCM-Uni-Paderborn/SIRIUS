/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_RESPONSE_HPP__
#define __LAPW_RESPONSE_HPP__

#include "density/lapw_valence_fields.hpp"
#include "hamiltonian/lapw_matrix_response.hpp"
#include "hamiltonian/lapw_valence_response.hpp"

namespace sirius {

/// Orbital part of the linearized external-XC SCF iteration. Keep the reference Hamiltonian fixed.
class LAPW_response
{
    Hamiltonian0<double> const& h_;
    K_point_set& ks_;
    LAPW_valence_response spectrum_;
    std::vector<mdarray<std::complex<double>, 3>> occupied_;

  public:
    struct result_t
    {
        Field4D rho, tau;
        double band_energy, core_energy, entropy;
    };

    LAPW_response(Hamiltonian0<double> const& h, K_point_set& ks);

    /// Given the changed Hartree potential and raw XC covectors, return the changed physical fields.
    result_t
    potential_response(Periodic_function<double> const& dv, lapw_xc_field_adjoint_t const& dxc,
                       xc_geometry_direction_t const* geometry = nullptr) const;
};

} // namespace sirius

#endif
