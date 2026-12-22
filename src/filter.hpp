#pragma once

#define _USE_MATH_DEFINES
#include <cmath>

#include "common.hpp"
#include "math.hpp"

namespace dvx
{

enum class FilterType
{
    Box = 0,
    Gaussian
};

template<typename Float, unsigned int N>
class Filter
{
    static_assert(N == 2 || N == 3, "Filters are only implemented for 2D and 3D");

public:
    static constexpr Float GaussianCutoff = Float(3); // Cutoff at 3 standard deviations

    HOST Filter(FilterType type, Float radius)
        : m_type(type)
        , m_radius(radius)
        , m_stddev{m_radius / GaussianCutoff}
        , m_inv_mass{Float(1) / compute_mass(type, radius, m_stddev)}
    {
    }

    HOST DEVICE inline Float eval(Vector<Float, N> const& difference) const
    {
        switch (m_type)
        {
        case FilterType::Box:
        {
            bool is_inside = true;
            for (unsigned int i = 0; i < N; ++i)
                is_inside &= MAYBE_STD(abs)(difference[i]) < m_radius;
            return Float(is_inside) * m_inv_mass;
        }
        case FilterType::Gaussian:
        {
            Float const d_sqr = squared_norm(difference);
            return Float(d_sqr < m_radius * m_radius) * MAYBE_STD(exp)(-Float(0.5) * d_sqr / (m_stddev * m_stddev)) * m_inv_mass;
        }
        default:
            return 0;
        }
    }

    HOST DEVICE inline Float radius() const
    {
        return m_radius;
    }

private:
    // Compute the mass of the filter (integral of the filter function over its support)
    HOST static Float compute_mass(FilterType type, Float radius, Float stddev)
    {
        switch (type)
        {
        case FilterType::Box:
        {
            if constexpr (N == 2)
                return Float(4) * radius * radius;
            if constexpr (N == 3)
                return Float(8) * radius * radius * radius;
        }
        case FilterType::Gaussian:
        {
            // Mass of a Gaussian truncated after `GaussianCutoff` standard deviations
            if constexpr (N == 2)
                return Float(2 * M_PI) * stddev * stddev * (Float(1) - MAYBE_STD(exp)(-Float(0.5) * GaussianCutoff * GaussianCutoff));
            if constexpr (N == 3)
                return Float(15.749609945722419) /* = (2*pi)^(3/2) */ * stddev * stddev * stddev *
                       (MAYBE_STD(erf)(Float(M_SQRT1_2) * GaussianCutoff) -
                        Float(M_SQRT1_2 * M_2_SQRTPI) /* = sqrt(2/pi) */ * GaussianCutoff * MAYBE_STD(exp)(-Float(0.5) * GaussianCutoff * GaussianCutoff));
        }
        default:
            return 0;
        }
    }

    FilterType m_type;
    Float      m_radius;   // Filter radius in world space
    Float      m_stddev;   // Gaussian-only standard deviation
    Float      m_inv_mass; // Inverse of the filter mass
};

} // namespace dvx