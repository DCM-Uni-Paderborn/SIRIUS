/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_MATRIX_RESPONSE_HPP__
#define __LAPW_MATRIX_RESPONSE_HPP__

#include "k_point/k_point.hpp"

namespace sirius {

/// Derivative of the FP-LAPW overlap in independent PW/LO order with fixed muffin-tin radii.
void
lapw_overlap_response(K_point<double> const& kp, LAPW_radial_basis const& basis,
                      xc_geometry_direction_t const* geometry,
                      std::vector<lapw_radial_basis_t::radial_response_t> const* radial,
                      la::dmatrix<std::complex<double>>& ds);

} // namespace sirius

#endif
