/**
 * MODEL SPECIFICATION
 *
 * System:        physical constants, CODATA 2018 recommended values (Tiesinga et al., Rev. Mod. Phys. 93, 025010
 *                (2021); NIST SP 959 / physics.nist.gov/constants), in SI and in the units the course uses (eV, nm,
 *                fm, MeV). Constants defined exactly by the 2019 SI redefinition are marked "exact"; the others
 *                carry their CODATA 2018 value rounded to the digits given (relative uncertainty ≤ 1.6e-10 except
 *                G, which is not included).
 * Dynamics:      none.
 * Boundary:      none.
 * Ignored:       uncertainties; the 2022 CODATA update (differences ≤ 1e-9 relative for every constant here).
 * Valid when:    always. The unit-system derived values (`HBAR_C_EV_NM`, `HBAR2_OVER_2ME_EV_NM2`, ...) are
 *                consistent with the SI values to the digits shown.
 * Failure modes: none. Engine modules do not import these: they work in dimensionless units (ħ = m = 1) and the
 *                figures convert with the helpers at the bottom of this file.
 */

/** Planck constant, J·s (exact) */
export const H_SI = 6.62607015e-34;
/** reduced Planck constant ħ = h/2π, J·s (exact given h) */
export const HBAR_SI = 1.054571817e-34;
/** speed of light in vacuum, m/s (exact) */
export const C_SI = 299792458;
/** elementary charge, C (exact); also the J per eV */
export const E_SI = 1.602176634e-19;
/** electron mass, kg (CODATA 2018: 9.1093837015(28)e-31) */
export const ME_SI = 9.1093837015e-31;
/** proton mass, kg (CODATA 2018: 1.67262192369(51)e-27) */
export const MP_SI = 1.67262192369e-27;
/** Boltzmann constant, J/K (exact) */
export const KB_SI = 1.380649e-23;
/** vacuum permittivity, F/m (CODATA 2018: 8.8541878128(13)e-12) */
export const EPS0_SI = 8.8541878128e-12;
/** fine-structure constant (CODATA 2018: 7.2973525693(11)e-3) */
export const ALPHA_FS = 7.2973525693e-3;
/** Bohr radius a₀, m (CODATA 2018: 5.29177210903(80)e-11) */
export const A0_SI = 5.29177210903e-11;
/** Avogadro constant, 1/mol (exact) */
export const NA_SI = 6.02214076e23;

/** ħc, eV·nm (CODATA 2018: 197.3269804... eV·nm, from ħ c / e) */
export const HBAR_C_EV_NM = 197.3269804;
/** ħc in MeV·fm (numerically the same number) */
export const HBAR_C_MEV_FM = 197.3269804;
/** hc, eV·nm (CODATA 2018: 1239.841984... eV·nm; the course quotes 1240) */
export const HC_EV_NM = 1239.841984;
/** m_e c², eV (CODATA 2018: 0.51099895000(15) MeV) */
export const ME_C2_EV = 510998.95;
/** m_e c², MeV */
export const ME_C2_MEV = 0.51099895;
/** Rydberg energy hcR∞ = m_e e⁴/(2(4πε₀)²ħ²), eV (CODATA 2018: 13.605693122994(26) eV) */
export const RYDBERG_EV = 13.605693122994;
/** Bohr radius a₀, nm */
export const A0_NM = 0.0529177210903;
/** Boltzmann constant, eV/K (CODATA 2018: 8.617333262...e-5 eV/K, exact given k_B and e) */
export const KB_EV_PER_K = 8.617333262e-5;
/** ħ²/(2 m_e) = (ħc)²/(2 m_e c²), eV·nm² (≈ 0.0380998); the kinetic constant of an electron in a nm-scale well */
export const HBAR2_OVER_2ME_EV_NM2 = (HBAR_C_EV_NM * HBAR_C_EV_NM) / (2 * ME_C2_EV);

// ----------------------------------------------------------------- conversions

/** photon wavelength in nm for an energy in eV: λ = hc/E */
export function photonWavelengthNm(energyEv: number): number {
  return HC_EV_NM / energyEv;
}
/** photon energy in eV for a wavelength in nm */
export function photonEnergyEv(wavelengthNm: number): number {
  return HC_EV_NM / wavelengthNm;
}
/** de Broglie wavelength in nm of a non-relativistic electron of kinetic energy ekEv (eV): λ = h/√(2 m_e E) */
export function electronWavelengthNm(ekEv: number): number {
  return (2 * Math.PI * HBAR_C_EV_NM) / Math.sqrt(2 * ME_C2_EV * ekEv);
}
/** infinite-well level of an electron, eV: E_n = n² π² (ħ²/2m_e)/L² with L in nm */
export function electronWellLevelEv(n: number, lengthNm: number): number {
  return (n * n * Math.PI * Math.PI * HBAR2_OVER_2ME_EV_NM2) / (lengthNm * lengthNm);
}
