use std::error::Error;
use std::f64::consts::TAU;
use std::fmt;

use crate::time::SimDuration;
use crate::units::{Angle, Length, Mass, Position, UnitError, Velocity};

pub const GRAVITATIONAL_CONSTANT: f64 = 6.674_30e-11;
const GRAVITATIONAL_CONSTANT_AU3_PER_SOLAR_MASS_YEAR2: f32 = 39.478_12;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitalElements {
    semi_major_axis: Length,
    eccentricity: f64,
    inclination: Angle,
    longitude_of_ascending_node: Angle,
    argument_of_periapsis: Angle,
    mean_anomaly_at_epoch: Angle,
    epoch: SimDuration,
}

impl OrbitalElements {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        semi_major_axis: Length,
        eccentricity: f64,
        inclination: Angle,
        longitude_of_ascending_node: Angle,
        argument_of_periapsis: Angle,
        mean_anomaly_at_epoch: Angle,
        epoch: SimDuration,
    ) -> Result<Self, OrbitalError> {
        if semi_major_axis.meters() <= 0.0 {
            return Err(OrbitalError::InvalidElements(
                "semi-major axis must be greater than zero".to_owned(),
            ));
        }
        if !eccentricity.is_finite() || !(0.0..1.0).contains(&eccentricity) {
            return Err(OrbitalError::InvalidElements(
                "eccentricity must be finite and in [0, 1)".to_owned(),
            ));
        }
        Ok(Self {
            semi_major_axis,
            eccentricity,
            inclination,
            longitude_of_ascending_node,
            argument_of_periapsis,
            mean_anomaly_at_epoch,
            epoch,
        })
    }

    pub const fn semi_major_axis(self) -> Length {
        self.semi_major_axis
    }

    pub const fn eccentricity(self) -> f64 {
        self.eccentricity
    }

    pub const fn inclination(self) -> Angle {
        self.inclination
    }

    pub const fn longitude_of_ascending_node(self) -> Angle {
        self.longitude_of_ascending_node
    }

    pub const fn argument_of_periapsis(self) -> Angle {
        self.argument_of_periapsis
    }

    pub const fn mean_anomaly_at_epoch(self) -> Angle {
        self.mean_anomaly_at_epoch
    }

    pub const fn epoch(self) -> SimDuration {
        self.epoch
    }

    pub fn with_semi_major_axis(self, semi_major_axis: Length) -> Result<Self, OrbitalError> {
        Self::new(
            semi_major_axis,
            self.eccentricity,
            self.inclination,
            self.longitude_of_ascending_node,
            self.argument_of_periapsis,
            self.mean_anomaly_at_epoch,
            self.epoch,
        )
    }

    pub fn with_eccentricity(self, eccentricity: f64) -> Result<Self, OrbitalError> {
        Self::new(
            self.semi_major_axis,
            eccentricity,
            self.inclination,
            self.longitude_of_ascending_node,
            self.argument_of_periapsis,
            self.mean_anomaly_at_epoch,
            self.epoch,
        )
    }
}

pub fn propagate_kepler(
    elements: OrbitalElements,
    primary_mass: Mass,
    elapsed: SimDuration,
    origin: Position,
    origin_velocity: Velocity,
) -> Result<(Position, Velocity), OrbitalError> {
    let mu = GRAVITATIONAL_CONSTANT * primary_mass.kilograms();
    if mu <= 0.0 || !mu.is_finite() {
        return Err(OrbitalError::InvalidPrimaryMass);
    }
    let time_seconds = if elapsed >= elements.epoch {
        (elapsed.seconds() - elements.epoch.seconds()) as f64
    } else {
        -((elements.epoch.seconds() - elapsed.seconds()) as f64)
    };
    let a = elements.semi_major_axis.meters();
    let eccentricity = elements.eccentricity;
    let mean_motion = (mu / a.powi(3)).sqrt();
    let mean_anomaly =
        (elements.mean_anomaly_at_epoch.radians() + mean_motion * time_seconds).rem_euclid(TAU);
    let eccentric_anomaly = solve_kepler(mean_anomaly, eccentricity)?;

    let cos_e = eccentric_anomaly.cos();
    let sin_e = eccentric_anomaly.sin();
    let one_minus_e_cos = 1.0 - eccentricity * cos_e;
    let sqrt_one_minus_e2 = (1.0 - eccentricity * eccentricity).sqrt();
    let plane_position = [
        a * (cos_e - eccentricity),
        a * sqrt_one_minus_e2 * sin_e,
        0.0,
    ];
    let velocity_scale = mean_motion * a / one_minus_e_cos;
    let plane_velocity = [
        -velocity_scale * sin_e,
        velocity_scale * sqrt_one_minus_e2 * cos_e,
        0.0,
    ];
    let position_delta = rotate_from_orbital_plane(plane_position, elements);
    let velocity_delta = rotate_from_orbital_plane(plane_velocity, elements);
    let [ox, oy, oz] = origin.meters();
    let [ovx, ovy, ovz] = origin_velocity.meters_per_second();
    Ok((
        Position::from_meters(
            ox + position_delta[0],
            oy + position_delta[1],
            oz + position_delta[2],
        )?,
        Velocity::from_meters_per_second(
            ovx + velocity_delta[0],
            ovy + velocity_delta[1],
            ovz + velocity_delta[2],
        )?,
    ))
}

/// Propagates a Kepler orbit with `f32` arithmetic in a host-centered frame.
///
/// The returned position is in AU and velocity is in AU/year. Keeping the
/// values local avoids losing orbital detail when galaxy-scale coordinates
/// are converted to `f32`. Epoch subtraction and phase reduction use `f64`
/// so long simulation times retain their orbital phase. This experimental
/// kernel does not change the authoritative simulation path.
pub fn propagate_kepler_f32_local(
    elements: OrbitalElements,
    primary_mass: Mass,
    elapsed: SimDuration,
) -> Result<LocalF32OrbitState, OrbitalError> {
    propagate_kepler_f32_parameters(prepare_kepler_f32_parameters(
        elements,
        primary_mass,
        elapsed,
    )?)
}

/// Propagates independent orbits on the CPU with local-frame `f32` arithmetic.
pub fn propagate_kepler_f32_batch_local(
    requests: &[(OrbitalElements, Mass, SimDuration)],
) -> Result<Vec<LocalF32OrbitState>, OrbitalError> {
    requests
        .iter()
        .map(|(elements, mass, elapsed)| propagate_kepler_f32_local(*elements, *mass, *elapsed))
        .collect()
}

/// Host-relative orbit coordinates calculated in single precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalF32OrbitState {
    /// Position relative to the host, in astronomical units.
    pub position_au: [f32; 3],
    /// Velocity relative to the host, in astronomical units per year.
    pub velocity_au_per_year: [f32; 3],
}

impl LocalF32OrbitState {
    /// Converts host-relative `f32` coordinates into the existing global SI state.
    pub fn translated_to_si(
        self,
        origin: Position,
        origin_velocity: Velocity,
    ) -> Result<(Position, Velocity), OrbitalError> {
        let [ox, oy, oz] = origin.meters();
        let [ovx, ovy, ovz] = origin_velocity.meters_per_second();
        let au = crate::units::METERS_PER_ASTRONOMICAL_UNIT;
        let seconds_per_year = crate::time::SECONDS_PER_YEAR as f64;
        Ok((
            Position::from_meters(
                ox + f64::from(self.position_au[0]) * au,
                oy + f64::from(self.position_au[1]) * au,
                oz + f64::from(self.position_au[2]) * au,
            )?,
            Velocity::from_meters_per_second(
                ovx + f64::from(self.velocity_au_per_year[0]) * au / seconds_per_year,
                ovy + f64::from(self.velocity_au_per_year[1]) * au / seconds_per_year,
                ovz + f64::from(self.velocity_au_per_year[2]) * au / seconds_per_year,
            )?,
        ))
    }
}

pub(crate) fn prepare_kepler_f32_parameters(
    elements: OrbitalElements,
    primary_mass: Mass,
    elapsed: SimDuration,
) -> Result<[f32; 8], OrbitalError> {
    let mass_solar = primary_mass.solar_masses();
    let semi_major_axis_au = elements.semi_major_axis.astronomical_units();
    if !mass_solar.is_finite() || mass_solar <= 0.0 {
        return Err(OrbitalError::InvalidPrimaryMass);
    }
    if !semi_major_axis_au.is_finite() || semi_major_axis_au <= 0.0 {
        return Err(OrbitalError::InvalidElements(
            "semi-major axis must be finite and greater than zero".to_owned(),
        ));
    }

    let elapsed_seconds = if elapsed >= elements.epoch {
        (elapsed.seconds() - elements.epoch.seconds()) as f64
    } else {
        -((elements.epoch.seconds() - elapsed.seconds()) as f64)
    };
    let mean_motion = (GRAVITATIONAL_CONSTANT * primary_mass.kilograms()
        / elements.semi_major_axis.meters().powi(3))
    .sqrt();
    let mean_anomaly = (elements.mean_anomaly_at_epoch.radians() + mean_motion * elapsed_seconds)
        .rem_euclid(std::f64::consts::TAU) as f32;

    let mean_motion_per_year = (mean_motion * crate::time::SECONDS_PER_YEAR as f64) as f32;
    if !mean_motion_per_year.is_finite() || mean_motion_per_year <= 0.0 {
        return Err(OrbitalError::InvalidElements(
            "mean motion is outside the f32 range".to_owned(),
        ));
    }
    Ok([
        semi_major_axis_au as f32,
        elements.eccentricity as f32,
        elements.inclination.radians() as f32,
        elements.longitude_of_ascending_node.radians() as f32,
        elements.argument_of_periapsis.radians() as f32,
        mean_anomaly,
        mean_motion_per_year,
        0.0,
    ])
}

pub(crate) fn propagate_kepler_f32_parameters(
    parameters: [f32; 8],
) -> Result<LocalF32OrbitState, OrbitalError> {
    let [
        a,
        eccentricity,
        inclination,
        node,
        periapsis,
        mean_anomaly,
        mean_motion,
        _,
    ] = parameters;
    let eccentric_anomaly = solve_kepler_f32(mean_anomaly, eccentricity)?;

    let (sin_e, cos_e) = eccentric_anomaly.sin_cos();
    let one_minus_e_cos = 1.0_f32 - eccentricity * cos_e;
    let sqrt_one_minus_e2 = (1.0_f32 - eccentricity * eccentricity).sqrt();
    let plane_position = [a * (cos_e - eccentricity), a * sqrt_one_minus_e2 * sin_e];
    let velocity_scale = mean_motion * a / one_minus_e_cos;
    let plane_velocity = [
        -velocity_scale * sin_e,
        velocity_scale * sqrt_one_minus_e2 * cos_e,
    ];
    let (sin_node, cos_node) = node.sin_cos();
    let (sin_inclination, cos_inclination) = inclination.sin_cos();
    let (sin_periapsis, cos_periapsis) = periapsis.sin_cos();
    let rotate = |[x, y]: [f32; 2]| {
        [
            (cos_node * cos_periapsis - sin_node * sin_periapsis * cos_inclination) * x
                + (-cos_node * sin_periapsis - sin_node * cos_periapsis * cos_inclination) * y,
            (sin_node * cos_periapsis + cos_node * sin_periapsis * cos_inclination) * x
                + (-sin_node * sin_periapsis + cos_node * cos_periapsis * cos_inclination) * y,
            sin_periapsis * sin_inclination * x + cos_periapsis * sin_inclination * y,
        ]
    };
    Ok(LocalF32OrbitState {
        position_au: rotate(plane_position),
        velocity_au_per_year: rotate(plane_velocity),
    })
}

fn solve_kepler_f32(mean_anomaly: f32, eccentricity: f32) -> Result<f32, OrbitalError> {
    let mut eccentric_anomaly = if eccentricity < 0.8_f32 {
        mean_anomaly
    } else {
        std::f32::consts::PI
    };
    for _ in 0..24 {
        let residual = eccentric_anomaly - eccentricity * eccentric_anomaly.sin() - mean_anomaly;
        let derivative = 1.0_f32 - eccentricity * eccentric_anomaly.cos();
        let correction = residual / derivative;
        eccentric_anomaly -= correction;
        if correction.abs() < 2.0e-6_f32 || residual.abs() < 2.0e-6_f32 {
            return Ok(eccentric_anomaly);
        }
    }
    Err(OrbitalError::KeplerDidNotConverge)
}

fn solve_kepler(mean_anomaly: f64, eccentricity: f64) -> Result<f64, OrbitalError> {
    let mut eccentric_anomaly = if eccentricity < 0.8 {
        mean_anomaly
    } else {
        std::f64::consts::PI
    };
    for _ in 0..20 {
        let residual = eccentric_anomaly - eccentricity * eccentric_anomaly.sin() - mean_anomaly;
        let derivative = 1.0 - eccentricity * eccentric_anomaly.cos();
        let correction = residual / derivative;
        eccentric_anomaly -= correction;
        if correction.abs() < 1e-13 {
            return Ok(eccentric_anomaly);
        }
    }
    Err(OrbitalError::KeplerDidNotConverge)
}

fn rotate_from_orbital_plane(vector: [f64; 3], elements: OrbitalElements) -> [f64; 3] {
    let node = elements.longitude_of_ascending_node.radians();
    let inclination = elements.inclination.radians();
    let periapsis = elements.argument_of_periapsis.radians();
    let (sin_node, cos_node) = node.sin_cos();
    let (sin_inclination, cos_inclination) = inclination.sin_cos();
    let (sin_periapsis, cos_periapsis) = periapsis.sin_cos();
    let [x, y, _] = vector;
    [
        (cos_node * cos_periapsis - sin_node * sin_periapsis * cos_inclination) * x
            + (-cos_node * sin_periapsis - sin_node * cos_periapsis * cos_inclination) * y,
        (sin_node * cos_periapsis + cos_node * sin_periapsis * cos_inclination) * x
            + (-sin_node * sin_periapsis + cos_node * cos_periapsis * cos_inclination) * y,
        sin_periapsis * sin_inclination * x + cos_periapsis * sin_inclination * y,
    ]
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravityBody {
    pub mass: Mass,
    pub position: Position,
    pub velocity: Velocity,
}

pub fn leapfrog_step(bodies: &mut [GravityBody], step_seconds: f64) -> Result<(), OrbitalError> {
    if !step_seconds.is_finite() || step_seconds <= 0.0 {
        return Err(OrbitalError::InvalidStep);
    }
    let initial_accelerations = accelerations(bodies)?;
    for (body, acceleration) in bodies.iter_mut().zip(&initial_accelerations) {
        let [vx, vy, vz] = body.velocity.meters_per_second();
        let half_velocity = [
            vx + 0.5 * step_seconds * acceleration[0],
            vy + 0.5 * step_seconds * acceleration[1],
            vz + 0.5 * step_seconds * acceleration[2],
        ];
        let [x, y, z] = body.position.meters();
        body.position = Position::from_meters(
            x + step_seconds * half_velocity[0],
            y + step_seconds * half_velocity[1],
            z + step_seconds * half_velocity[2],
        )?;
        body.velocity =
            Velocity::from_meters_per_second(half_velocity[0], half_velocity[1], half_velocity[2])?;
    }
    let final_accelerations = accelerations(bodies)?;
    for (body, acceleration) in bodies.iter_mut().zip(&final_accelerations) {
        let [vx, vy, vz] = body.velocity.meters_per_second();
        body.velocity = Velocity::from_meters_per_second(
            vx + 0.5 * step_seconds * acceleration[0],
            vy + 0.5 * step_seconds * acceleration[1],
            vz + 0.5 * step_seconds * acceleration[2],
        )?;
    }
    Ok(())
}

/// A gravity body stored in normalized single-precision local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalF32GravityBody {
    mass_solar: f32,
    position_au: [f32; 3],
    velocity_au_per_year: [f32; 3],
}

impl LocalF32GravityBody {
    /// Creates a body from solar masses, AU, and AU/year.
    pub fn new(
        mass_solar: f32,
        position_au: [f32; 3],
        velocity_au_per_year: [f32; 3],
    ) -> Result<Self, OrbitalError> {
        if !mass_solar.is_finite() || mass_solar <= 0.0 {
            return Err(OrbitalError::InvalidPrimaryMass);
        }
        if position_au
            .into_iter()
            .chain(velocity_au_per_year)
            .any(|value| !value.is_finite())
        {
            return Err(OrbitalError::InvalidF32Body);
        }
        Ok(Self {
            mass_solar,
            position_au,
            velocity_au_per_year,
        })
    }

    /// Converts a current SI gravity body into the local normalized frame.
    pub fn from_gravity_body(body: GravityBody) -> Result<Self, OrbitalError> {
        let position_au = body
            .position
            .meters()
            .map(|value| (value / crate::units::METERS_PER_ASTRONOMICAL_UNIT) as f32);
        let velocity_au_per_year = body.velocity.meters_per_second().map(|value| {
            (value * crate::time::SECONDS_PER_YEAR as f64
                / crate::units::METERS_PER_ASTRONOMICAL_UNIT) as f32
        });
        Self::new(
            body.mass.solar_masses() as f32,
            position_au,
            velocity_au_per_year,
        )
    }

    /// Converts this local state back to the existing SI gravity-body type.
    pub fn to_gravity_body(self) -> Result<GravityBody, OrbitalError> {
        Ok(GravityBody {
            mass: Mass::from_solar_masses(f64::from(self.mass_solar))?,
            position: Position::from_meters(
                f64::from(self.position_au[0]) * crate::units::METERS_PER_ASTRONOMICAL_UNIT,
                f64::from(self.position_au[1]) * crate::units::METERS_PER_ASTRONOMICAL_UNIT,
                f64::from(self.position_au[2]) * crate::units::METERS_PER_ASTRONOMICAL_UNIT,
            )?,
            velocity: Velocity::from_meters_per_second(
                f64::from(self.velocity_au_per_year[0])
                    * crate::units::METERS_PER_ASTRONOMICAL_UNIT
                    / crate::time::SECONDS_PER_YEAR as f64,
                f64::from(self.velocity_au_per_year[1])
                    * crate::units::METERS_PER_ASTRONOMICAL_UNIT
                    / crate::time::SECONDS_PER_YEAR as f64,
                f64::from(self.velocity_au_per_year[2])
                    * crate::units::METERS_PER_ASTRONOMICAL_UNIT
                    / crate::time::SECONDS_PER_YEAR as f64,
            )?,
        })
    }

    pub const fn mass_solar(self) -> f32 {
        self.mass_solar
    }

    pub const fn position_au(self) -> [f32; 3] {
        self.position_au
    }

    pub const fn velocity_au_per_year(self) -> [f32; 3] {
        self.velocity_au_per_year
    }
}

/// Advances a local `f32` N-body system by one leapfrog step.
pub fn leapfrog_step_f32_local(
    bodies: &mut [LocalF32GravityBody],
    step_years: f32,
) -> Result<(), OrbitalError> {
    if !step_years.is_finite() || step_years <= 0.0 {
        return Err(OrbitalError::InvalidStep);
    }
    let initial_accelerations = accelerations_f32_local(bodies)?;
    for (body, acceleration) in bodies.iter_mut().zip(&initial_accelerations) {
        let half_velocity = std::array::from_fn(|axis| {
            body.velocity_au_per_year[axis] + 0.5_f32 * step_years * acceleration[axis]
        });
        body.position_au =
            std::array::from_fn(|axis| body.position_au[axis] + step_years * half_velocity[axis]);
        body.velocity_au_per_year = half_velocity;
    }
    let final_accelerations = accelerations_f32_local(bodies)?;
    for (body, acceleration) in bodies.iter_mut().zip(&final_accelerations) {
        body.velocity_au_per_year = std::array::from_fn(|axis| {
            body.velocity_au_per_year[axis] + 0.5_f32 * step_years * acceleration[axis]
        });
        if body
            .position_au
            .into_iter()
            .chain(body.velocity_au_per_year)
            .any(|value| !value.is_finite())
        {
            return Err(OrbitalError::NonFiniteState);
        }
    }
    Ok(())
}

fn accelerations_f32_local(bodies: &[LocalF32GravityBody]) -> Result<Vec<[f32; 3]>, OrbitalError> {
    let mut values = vec![[0.0_f32; 3]; bodies.len()];
    for first in 0..bodies.len() {
        for second in first + 1..bodies.len() {
            let delta: [f32; 3] = std::array::from_fn(|axis| {
                bodies[second].position_au[axis] - bodies[first].position_au[axis]
            });
            let distance_squared = delta.iter().map(|value| value * value).sum::<f32>();
            if !distance_squared.is_finite() {
                return Err(OrbitalError::NonFiniteState);
            }
            if distance_squared == 0.0 {
                return Err(OrbitalError::CoincidentBodies);
            }
            let inverse_distance_cubed = 1.0_f32 / (distance_squared * distance_squared.sqrt());
            for axis in 0..3 {
                values[first][axis] += GRAVITATIONAL_CONSTANT_AU3_PER_SOLAR_MASS_YEAR2
                    * bodies[second].mass_solar
                    * delta[axis]
                    * inverse_distance_cubed;
                values[second][axis] -= GRAVITATIONAL_CONSTANT_AU3_PER_SOLAR_MASS_YEAR2
                    * bodies[first].mass_solar
                    * delta[axis]
                    * inverse_distance_cubed;
            }
        }
    }
    Ok(values)
}

fn accelerations(bodies: &[GravityBody]) -> Result<Vec<[f64; 3]>, OrbitalError> {
    let mut values = vec![[0.0; 3]; bodies.len()];
    for first in 0..bodies.len() {
        for second in first + 1..bodies.len() {
            let first_position = bodies[first].position.meters();
            let second_position = bodies[second].position.meters();
            let delta = [
                second_position[0] - first_position[0],
                second_position[1] - first_position[1],
                second_position[2] - first_position[2],
            ];
            let distance_squared = dot(delta, delta);
            if distance_squared == 0.0 {
                return Err(OrbitalError::CoincidentBodies);
            }
            let inverse_distance_cubed = 1.0 / (distance_squared * distance_squared.sqrt());
            for axis in 0..3 {
                values[first][axis] += GRAVITATIONAL_CONSTANT
                    * bodies[second].mass.kilograms()
                    * delta[axis]
                    * inverse_distance_cubed;
                values[second][axis] -= GRAVITATIONAL_CONSTANT
                    * bodies[first].mass.kilograms()
                    * delta[axis]
                    * inverse_distance_cubed;
            }
        }
    }
    Ok(values)
}

fn dot(first: [f64; 3], second: [f64; 3]) -> f64 {
    first[0] * second[0] + first[1] * second[1] + first[2] * second[2]
}

#[derive(Debug)]
pub enum OrbitalError {
    InvalidElements(String),
    InvalidPrimaryMass,
    InvalidF32Body,
    NonFiniteState,
    InvalidStep,
    CoincidentBodies,
    KeplerDidNotConverge,
    Units(UnitError),
}

impl fmt::Display for OrbitalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidElements(message) => write!(formatter, "invalid orbit: {message}"),
            Self::InvalidPrimaryMass => formatter.write_str("primary mass must be positive"),
            Self::InvalidF32Body => {
                formatter.write_str("f32 gravity-body coordinates must be finite")
            }
            Self::NonFiniteState => formatter.write_str("orbital state became non-finite"),
            Self::InvalidStep => {
                formatter.write_str("integration step must be positive and finite")
            }
            Self::CoincidentBodies => {
                formatter.write_str("gravity bodies occupy the same position")
            }
            Self::KeplerDidNotConverge => formatter.write_str("Kepler solver did not converge"),
            Self::Units(error) => error.fmt(formatter),
        }
    }
}

impl Error for OrbitalError {}

impl From<UnitError> for OrbitalError {
    fn from(error: UnitError) -> Self {
        Self::Units(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::SECONDS_PER_YEAR;
    use crate::units::{KILOGRAMS_PER_EARTH_MASS, KILOGRAMS_PER_SOLAR_MASS};

    #[test]
    fn local_f32_state_translation_restores_the_host_frame_in_si_units() {
        let au = crate::units::METERS_PER_ASTRONOMICAL_UNIT;
        let seconds_per_year = SECONDS_PER_YEAR as f64;
        let origin = Position::from_meters(10.0 * au, -20.0 * au, 30.0 * au).unwrap();
        let origin_velocity = Velocity::from_meters_per_second(
            1.0 * au / seconds_per_year,
            -2.0 * au / seconds_per_year,
            0.5 * au / seconds_per_year,
        )
        .unwrap();
        let local = LocalF32OrbitState {
            position_au: [0.25, -0.5, 1.0],
            velocity_au_per_year: [0.75, 1.25, -0.25],
        };

        let (position, velocity) = local.translated_to_si(origin, origin_velocity).unwrap();
        let position_au = position.meters().map(|meters| meters / au);
        let velocity_au_per_year = velocity
            .meters_per_second()
            .map(|meters_per_second| meters_per_second * seconds_per_year / au);
        for (actual, expected) in position_au.into_iter().zip([10.25, -20.5, 31.0]) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
        for (actual, expected) in velocity_au_per_year.into_iter().zip([1.75, -0.75, 0.25]) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn circular_kepler_orbit_returns_near_its_start_after_one_year() {
        let elements = OrbitalElements::new(
            Length::from_astronomical_units(1.0).unwrap(),
            0.0167,
            Angle::from_degrees(0.0).unwrap(),
            Angle::from_degrees(0.0).unwrap(),
            Angle::from_degrees(0.0).unwrap(),
            Angle::from_degrees(0.0).unwrap(),
            SimDuration::ZERO,
        )
        .unwrap();
        let origin = Position::default();
        let velocity = Velocity::default();
        let (start, _) = propagate_kepler(
            elements,
            Mass::from_solar_masses(1.0).unwrap(),
            SimDuration::ZERO,
            origin,
            velocity,
        )
        .unwrap();
        let (end, _) = propagate_kepler(
            elements,
            Mass::from_solar_masses(1.0).unwrap(),
            SimDuration::from_seconds(SECONDS_PER_YEAR),
            origin,
            velocity,
        )
        .unwrap();
        let start = start.meters();
        let end = end.meters();
        let error = ((start[0] - end[0]).powi(2) + (start[1] - end[1]).powi(2)).sqrt();
        assert!(error / elements.semi_major_axis().meters() < 0.01);
    }

    #[test]
    fn leapfrog_conserves_two_body_energy_and_angular_momentum() {
        let solar_mass = Mass::from_kilograms(KILOGRAMS_PER_SOLAR_MASS).unwrap();
        let earth_mass = Mass::from_kilograms(KILOGRAMS_PER_EARTH_MASS).unwrap();
        let radius = Length::from_astronomical_units(1.0).unwrap().meters();
        let speed = (GRAVITATIONAL_CONSTANT * solar_mass.kilograms() / radius).sqrt();
        let mut bodies = [
            GravityBody {
                mass: solar_mass,
                position: Position::default(),
                velocity: Velocity::default(),
            },
            GravityBody {
                mass: earth_mass,
                position: Position::from_meters(radius, 0.0, 0.0).unwrap(),
                velocity: Velocity::from_meters_per_second(0.0, speed, 0.0).unwrap(),
            },
        ];
        let initial_energy = total_energy(&bodies);
        let initial_angular_momentum = total_angular_momentum(&bodies);
        for _ in 0..365 {
            leapfrog_step(&mut bodies, 86_400.0).unwrap();
        }
        let position = bodies[1].position.meters();
        let final_radius = dot(position, position).sqrt();
        assert!((final_radius - radius).abs() / radius < 0.001);
        let energy_error = ((total_energy(&bodies) - initial_energy) / initial_energy).abs();
        let angular_momentum_error = ((total_angular_momentum(&bodies) - initial_angular_momentum)
            / initial_angular_momentum)
            .abs();
        assert!(energy_error < 1e-6, "relative energy error: {energy_error}");
        assert!(
            angular_momentum_error < 1e-12,
            "relative angular momentum error: {angular_momentum_error}"
        );
    }

    #[test]
    fn eccentric_kepler_orbit_preserves_invariants_over_a_billion_years() {
        let mass = Mass::from_solar_masses(1.0).unwrap();
        let axis = Length::from_astronomical_units(4.0).unwrap();
        let elements = OrbitalElements::new(
            axis,
            0.65,
            Angle::from_degrees(25.0).unwrap(),
            Angle::from_degrees(40.0).unwrap(),
            Angle::from_degrees(70.0).unwrap(),
            Angle::from_degrees(13.0).unwrap(),
            SimDuration::ZERO,
        )
        .unwrap();
        let mu = GRAVITATIONAL_CONSTANT * mass.kilograms();
        let expected_energy = -mu / (2.0 * axis.meters());
        let expected_h_squared = mu * axis.meters() * (1.0 - elements.eccentricity().powi(2));
        for years in [0, 1, 100, 1_000_000, 100_000_000, 1_000_000_000] {
            let (position, velocity) = propagate_kepler(
                elements,
                mass,
                SimDuration::from_years(years).unwrap(),
                Position::default(),
                Velocity::default(),
            )
            .unwrap();
            let r = position.meters();
            let v = velocity.meters_per_second();
            let radius = dot(r, r).sqrt();
            let energy = 0.5 * dot(v, v) - mu / radius;
            let h = [
                r[1] * v[2] - r[2] * v[1],
                r[2] * v[0] - r[0] * v[2],
                r[0] * v[1] - r[1] * v[0],
            ];
            assert!(((energy - expected_energy) / expected_energy).abs() < 1e-11);
            assert!(((dot(h, h) - expected_h_squared) / expected_h_squared).abs() < 1e-11);
            assert!(radius >= axis.meters() * (1.0 - elements.eccentricity()) * (1.0 - 1e-12));
            assert!(radius <= axis.meters() * (1.0 + elements.eccentricity()) * (1.0 + 1e-12));
        }
    }

    #[test]
    fn local_f32_kepler_matches_f64_over_representative_orbits_and_times() {
        let astronomical_unit = crate::units::METERS_PER_ASTRONOMICAL_UNIT;
        for mass_solar in [0.08, 1.0, 300.0] {
            let mass = Mass::from_solar_masses(mass_solar).unwrap();
            for axis_au in [0.1, 1.0, 100.0] {
                for eccentricity in [0.0, 0.65, 0.9] {
                    let elements = OrbitalElements::new(
                        Length::from_astronomical_units(axis_au).unwrap(),
                        eccentricity,
                        Angle::from_degrees(25.0).unwrap(),
                        Angle::from_degrees(40.0).unwrap(),
                        Angle::from_degrees(70.0).unwrap(),
                        Angle::from_degrees(13.0).unwrap(),
                        SimDuration::from_years(12_000).unwrap(),
                    )
                    .unwrap();
                    for years in [0, 1, 1_000_000, 1_000_000_000, 13_700_000_000] {
                        let elapsed = SimDuration::from_years(years).unwrap();
                        let (position_64, velocity_64) = propagate_kepler(
                            elements,
                            mass,
                            elapsed,
                            Position::default(),
                            Velocity::default(),
                        )
                        .unwrap();
                        let state_32 = propagate_kepler_f32_local(elements, mass, elapsed).unwrap();
                        let position_reference =
                            position_64.meters().map(|v| v / astronomical_unit);
                        let velocity_reference = velocity_64
                            .meters_per_second()
                            .map(|v| v * crate::time::SECONDS_PER_YEAR as f64 / astronomical_unit);
                        let position_error = (0..3)
                            .map(|axis| {
                                (f64::from(state_32.position_au[axis]) - position_reference[axis])
                                    .powi(2)
                            })
                            .sum::<f64>()
                            .sqrt()
                            / axis_au;
                        let velocity_error = (0..3)
                            .map(|axis| {
                                (f64::from(state_32.velocity_au_per_year[axis])
                                    - velocity_reference[axis])
                                    .powi(2)
                            })
                            .sum::<f64>()
                            .sqrt()
                            / (std::f64::consts::TAU * (mass_solar / axis_au).sqrt());
                        assert!(
                            position_error < 3.0e-5,
                            "position error {position_error:e}, mass={mass_solar}, axis={axis_au}, e={eccentricity}, years={years}"
                        );
                        assert!(
                            velocity_error < 3.0e-5,
                            "velocity error {velocity_error:e}, mass={mass_solar}, axis={axis_au}, e={eccentricity}, years={years}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn local_f32_batch_matches_independent_single_orbit_calls() {
        let elements = OrbitalElements::new(
            Length::from_astronomical_units(3.0).unwrap(),
            0.25,
            Angle::from_degrees(10.0).unwrap(),
            Angle::from_degrees(20.0).unwrap(),
            Angle::from_degrees(30.0).unwrap(),
            Angle::from_degrees(40.0).unwrap(),
            SimDuration::ZERO,
        )
        .unwrap();
        let mass = Mass::from_solar_masses(2.0).unwrap();
        let requests = [
            (elements, mass, SimDuration::ZERO),
            (elements, mass, SimDuration::from_years(1_000_000).unwrap()),
        ];
        let batch = propagate_kepler_f32_batch_local(&requests).unwrap();
        let independent: Vec<_> = requests
            .iter()
            .map(|(elements, mass, elapsed)| {
                propagate_kepler_f32_local(*elements, *mass, *elapsed).unwrap()
            })
            .collect();
        assert_eq!(batch, independent);
    }

    #[test]
    fn local_f32_leapfrog_keeps_orbital_invariants_bounded_for_one_thousand_years() {
        let earth_mass = Mass::from_kilograms(KILOGRAMS_PER_EARTH_MASS)
            .unwrap()
            .solar_masses() as f32;
        let circular_speed = GRAVITATIONAL_CONSTANT_AU3_PER_SOLAR_MASS_YEAR2.sqrt();
        let mut bodies = [
            LocalF32GravityBody::new(1.0, [0.0; 3], [0.0; 3]).unwrap(),
            LocalF32GravityBody::new(earth_mass, [1.0, 0.0, 0.0], [0.0, circular_speed, 0.0])
                .unwrap(),
        ];
        let initial_energy = local_f32_total_energy(&bodies);
        let initial_angular_momentum = local_f32_total_angular_momentum(&bodies);
        let mut minimum_radius = f32::INFINITY;
        let mut maximum_radius = 0.0_f32;
        for _ in 0..128_000 {
            leapfrog_step_f32_local(&mut bodies, 1.0 / 128.0).unwrap();
            let first = bodies[0].position_au();
            let second = bodies[1].position_au();
            let radius = (0..3)
                .map(|axis| (second[axis] - first[axis]).powi(2))
                .sum::<f32>()
                .sqrt();
            minimum_radius = minimum_radius.min(radius);
            maximum_radius = maximum_radius.max(radius);
        }
        let energy_error =
            ((local_f32_total_energy(&bodies) - initial_energy) / initial_energy).abs();
        let angular_momentum_error = ((local_f32_total_angular_momentum(&bodies)
            - initial_angular_momentum)
            / initial_angular_momentum)
            .abs();
        assert!(
            energy_error < 2.0e-3,
            "relative energy error: {energy_error}"
        );
        assert!(
            angular_momentum_error < 2.0e-4,
            "relative angular-momentum error: {angular_momentum_error}"
        );
        assert!(minimum_radius > 0.99, "minimum radius: {minimum_radius}");
        assert!(maximum_radius < 1.01, "maximum radius: {maximum_radius}");
    }

    #[test]
    fn local_f32_leapfrog_tracks_f64_for_a_three_body_system() {
        let au = crate::units::METERS_PER_ASTRONOMICAL_UNIT;
        let solar_mass = Mass::from_solar_masses(1.0).unwrap();
        let earth_mass = Mass::from_solar_masses(3.003_489_6e-6).unwrap();
        let jupiter_mass = Mass::from_solar_masses(9.545_942_8e-4).unwrap();
        let earth_speed = (GRAVITATIONAL_CONSTANT * solar_mass.kilograms() / au).sqrt();
        let jupiter_speed = (GRAVITATIONAL_CONSTANT * solar_mass.kilograms() / (5.2 * au)).sqrt();
        let mut f64_bodies = [
            GravityBody {
                mass: solar_mass,
                position: Position::default(),
                velocity: Velocity::default(),
            },
            GravityBody {
                mass: earth_mass,
                position: Position::from_meters(au, 0.0, 0.0).unwrap(),
                velocity: Velocity::from_meters_per_second(0.0, earth_speed, 0.0).unwrap(),
            },
            GravityBody {
                mass: jupiter_mass,
                position: Position::from_meters(5.2 * au, 0.0, 0.0).unwrap(),
                velocity: Velocity::from_meters_per_second(0.0, 0.0, jupiter_speed).unwrap(),
            },
        ];
        let mut f32_bodies: Vec<_> = f64_bodies
            .iter()
            .copied()
            .map(LocalF32GravityBody::from_gravity_body)
            .collect::<Result<_, _>>()
            .unwrap();
        let step_years = 1.0_f32 / 128.0;
        let step_seconds = f64::from(step_years) * SECONDS_PER_YEAR as f64;
        for _ in 0..(100 * 128) {
            leapfrog_step(&mut f64_bodies, step_seconds).unwrap();
            leapfrog_step_f32_local(&mut f32_bodies, step_years).unwrap();
        }

        let mut max_position_error_au: f64 = 0.0;
        let mut max_velocity_error_au_per_year: f64 = 0.0;
        for (f64_body, f32_body) in f64_bodies.iter().zip(f32_bodies) {
            let f64_position = f64_body.position.meters().map(|meters| meters / au);
            let f64_velocity = f64_body
                .velocity
                .meters_per_second()
                .map(|speed| speed * SECONDS_PER_YEAR as f64 / au);
            let f32_position = f32_body.position_au().map(f64::from);
            let f32_velocity = f32_body.velocity_au_per_year().map(f64::from);
            max_position_error_au = max_position_error_au.max(
                (0..3)
                    .map(|axis| (f64_position[axis] - f32_position[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt(),
            );
            max_velocity_error_au_per_year = max_velocity_error_au_per_year.max(
                (0..3)
                    .map(|axis| (f64_velocity[axis] - f32_velocity[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
        assert!(
            max_position_error_au < 2.0e-3,
            "maximum position error: {max_position_error_au} AU"
        );
        assert!(
            max_velocity_error_au_per_year < 1.1e-2,
            "maximum velocity error: {max_velocity_error_au_per_year} AU/year"
        );
    }

    fn local_f32_total_energy(bodies: &[LocalF32GravityBody]) -> f32 {
        let kinetic = bodies
            .iter()
            .map(|body| {
                let velocity = body.velocity_au_per_year();
                0.5_f32
                    * body.mass_solar()
                    * velocity.iter().map(|value| value * value).sum::<f32>()
            })
            .sum::<f32>();
        let first = bodies[0].position_au();
        let second = bodies[1].position_au();
        let radius = (0..3)
            .map(|axis| (second[axis] - first[axis]).powi(2))
            .sum::<f32>()
            .sqrt();
        kinetic
            - GRAVITATIONAL_CONSTANT_AU3_PER_SOLAR_MASS_YEAR2
                * bodies[0].mass_solar()
                * bodies[1].mass_solar()
                / radius
    }

    fn local_f32_total_angular_momentum(bodies: &[LocalF32GravityBody]) -> f32 {
        let mut total = [0.0_f32; 3];
        for body in bodies {
            let [x, y, z] = body.position_au();
            let [vx, vy, vz] = body.velocity_au_per_year();
            total[0] += body.mass_solar() * (y * vz - z * vy);
            total[1] += body.mass_solar() * (z * vx - x * vz);
            total[2] += body.mass_solar() * (x * vy - y * vx);
        }
        total.iter().map(|value| value * value).sum::<f32>().sqrt()
    }

    #[test]
    fn leapfrog_energy_error_stays_bounded_for_a_thousand_years() {
        let solar_mass = Mass::from_kilograms(KILOGRAMS_PER_SOLAR_MASS).unwrap();
        let earth_mass = Mass::from_kilograms(KILOGRAMS_PER_EARTH_MASS).unwrap();
        let radius = Length::from_astronomical_units(1.0).unwrap().meters();
        let speed = (GRAVITATIONAL_CONSTANT * solar_mass.kilograms() / radius).sqrt();
        let mut bodies = [
            GravityBody {
                mass: solar_mass,
                position: Position::default(),
                velocity: Velocity::default(),
            },
            GravityBody {
                mass: earth_mass,
                position: Position::from_meters(radius, 0.0, 0.0).unwrap(),
                velocity: Velocity::from_meters_per_second(0.0, speed, 0.0).unwrap(),
            },
        ];
        let initial_energy = total_energy(&bodies);
        let initial_momentum = total_angular_momentum(&bodies);
        let mut worst_energy_error: f64 = 0.0;
        for step in 0..36_525 {
            leapfrog_step(&mut bodies, 10.0 * 86_400.0).unwrap();
            if step % 365 == 0 {
                worst_energy_error = worst_energy_error
                    .max(((total_energy(&bodies) - initial_energy) / initial_energy).abs());
            }
        }
        let momentum_error =
            ((total_angular_momentum(&bodies) - initial_momentum) / initial_momentum).abs();
        // With ten-day steps, the symplectic scheme has bounded energy error
        // rather than a monotonic drift to zero.
        assert!(
            worst_energy_error < 3e-4,
            "worst relative energy error: {worst_energy_error}"
        );
        assert!(
            momentum_error < 1e-9,
            "relative angular momentum error: {momentum_error}"
        );
    }

    fn total_energy(bodies: &[GravityBody; 2]) -> f64 {
        let kinetic: f64 = bodies
            .iter()
            .map(|body| {
                0.5 * body.mass.kilograms()
                    * dot(
                        body.velocity.meters_per_second(),
                        body.velocity.meters_per_second(),
                    )
            })
            .sum();
        let first = bodies[0].position.meters();
        let second = bodies[1].position.meters();
        let separation = dot(
            [
                second[0] - first[0],
                second[1] - first[1],
                second[2] - first[2],
            ],
            [
                second[0] - first[0],
                second[1] - first[1],
                second[2] - first[2],
            ],
        )
        .sqrt();
        kinetic
            - GRAVITATIONAL_CONSTANT * bodies[0].mass.kilograms() * bodies[1].mass.kilograms()
                / separation
    }

    fn total_angular_momentum(bodies: &[GravityBody; 2]) -> f64 {
        bodies
            .iter()
            .map(|body| {
                let [x, y, _] = body.position.meters();
                let [vx, vy, _] = body.velocity.meters_per_second();
                body.mass.kilograms() * (x * vy - y * vx)
            })
            .sum()
    }
}
