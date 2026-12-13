/// Physical constants and engineering unit conversions.
pub mod constants {
    /// Universal gas constant [J / (mol * K)]
    pub const GAS_CONSTANT_R: f64 = 8.314_462_618;
    /// Standard gravitational acceleration [m / s^2]
    pub const GRAVITY_G: f64 = 9.806_65;
    /// Seconds per Julian year (365.25 days)
    pub const SECONDS_PER_YEAR: f64 = 31_557_600.0;
    /// Celsius to Kelvin offset [K]
    pub const ZERO_CELSIUS_K: f64 = 273.15;
}

/// Convert temperature from Celsius to Kelvin.
#[inline]
pub fn celsius_to_kelvin(temp_c: f64) -> f64 {
    temp_c + constants::ZERO_CELSIUS_K
}

/// Convert temperature from Kelvin to Celsius.
#[inline]
pub fn kelvin_to_celsius(temp_k: f64) -> f64 {
    temp_k - constants::ZERO_CELSIUS_K
}

/// Convert pressure from bar to Pascals.
#[inline]
pub fn bar_to_pa(bar: f64) -> f64 {
    bar * 1e5
}

/// Convert wall thickness from millimeters to meters.
#[inline]
pub fn mm_to_m(mm: f64) -> f64 {
    mm * 1e-3
}

/// Convert corrosion rate from mm/year to m/s.
#[inline]
pub fn mm_per_year_to_m_per_s(rate_mm_yr: f64) -> f64 {
    mm_to_m(rate_mm_yr) / constants::SECONDS_PER_YEAR
}
