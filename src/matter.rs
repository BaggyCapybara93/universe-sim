//! Inspectable mass inventory for a materialized region.
//!
//! Aggregate belt/cloud/disk masses describe populations that include sampled
//! individual bodies, so they are reported separately from the tracked total.
//! Stellar and disk-derived metal masses use inherited birth composition as a proxy;
//! stellar interiors, binary-accreted chemistry, and planetary elemental
//! abundances are not resolved by this model.

use crate::objects::{ObjectRegistry, ProtoplanetaryDisk};
use crate::time::SimDuration;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MatterInventory {
    pub gas_solar_masses: f64,
    pub stellar_solar_masses: f64,
    pub protoplanetary_disk_solar_masses: f64,
    pub dispersed_disk_solar_masses: f64,
    pub planet_solar_masses: f64,
    pub moon_solar_masses: f64,
    pub asteroid_solar_masses: f64,
    pub comet_solar_masses: f64,
    /// Descriptive aggregate populations; may overlap sampled individual bodies.
    pub aggregate_solar_masses: f64,
    pub gas_metal_solar_masses: f64,
    pub stellar_birth_metal_proxy_solar_masses: f64,
    pub disk_birth_metal_proxy_solar_masses: f64,
    pub disk_products_metal_proxy_solar_masses: f64,
}

impl MatterInventory {
    /// All individually represented mass and retained and dispersed disk material, excluding
    /// descriptive aggregate populations to avoid double counting.
    pub fn tracked_solar_masses(self) -> f64 {
        self.gas_solar_masses
            + self.stellar_solar_masses
            + self.protoplanetary_disk_solar_masses
            + self.dispersed_disk_solar_masses
            + self.planet_solar_masses
            + self.moon_solar_masses
            + self.asteroid_solar_masses
            + self.comet_solar_masses
    }

    /// Metals in gas plus the birth-composition proxy for stars and disk material.
    pub fn tracked_metal_proxy_solar_masses(self) -> f64 {
        self.gas_metal_solar_masses
            + self.stellar_birth_metal_proxy_solar_masses
            + self.disk_birth_metal_proxy_solar_masses
            + self.disk_products_metal_proxy_solar_masses
    }

    pub(crate) fn accumulate(&mut self, region: Self) {
        self.gas_solar_masses += region.gas_solar_masses;
        self.stellar_solar_masses += region.stellar_solar_masses;
        self.protoplanetary_disk_solar_masses += region.protoplanetary_disk_solar_masses;
        self.dispersed_disk_solar_masses += region.dispersed_disk_solar_masses;
        self.planet_solar_masses += region.planet_solar_masses;
        self.moon_solar_masses += region.moon_solar_masses;
        self.asteroid_solar_masses += region.asteroid_solar_masses;
        self.comet_solar_masses += region.comet_solar_masses;
        self.aggregate_solar_masses += region.aggregate_solar_masses;
        self.gas_metal_solar_masses += region.gas_metal_solar_masses;
        self.stellar_birth_metal_proxy_solar_masses +=
            region.stellar_birth_metal_proxy_solar_masses;
        self.disk_birth_metal_proxy_solar_masses += region.disk_birth_metal_proxy_solar_masses;
        self.disk_products_metal_proxy_solar_masses +=
            region.disk_products_metal_proxy_solar_masses;
    }
}

/// Transfers and boundary balances for protoplanetary disks in materialized regions.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DiskMatterWindow {
    pub opening_solar_masses: f64,
    pub funded_solar_masses: f64,
    pub transferred_to_planets_solar_masses: f64,
    pub transferred_to_moons_solar_masses: f64,
    pub dispersed_solar_masses: f64,
    pub closing_solar_masses: f64,
    /// Disk mass without recorded transfers, as of the end of the window.
    pub unrecorded_solar_masses: f64,
}

impl DiskMatterWindow {
    pub(crate) fn record(
        &mut self,
        disk: &ProtoplanetaryDisk,
        before: Option<SimDuration>,
        end: SimDuration,
    ) {
        let started = disk.accounting_started_at();
        if started > end {
            return;
        }
        let accretion = disk.accretion_time();
        let dispersal = disk.dispersal_time();
        let planets = disk.mass_transferred_to_planets().solar_masses();
        let moons = disk.mass_transferred_to_moons().solar_masses();
        let dispersed = disk.dispersed_mass().solar_masses();
        let remaining = disk.remaining_mass().solar_masses();
        let unrecorded = disk.unrecorded_mass().solar_masses();
        let in_window = |time| time <= end && before.is_none_or(|opening| time > opening);
        let balance_at = |time| {
            remaining
                + if accretion.is_some_and(|at| at > time) {
                    planets + moons
                } else {
                    0.0
                }
                + if dispersal > time { dispersed } else { 0.0 }
        };
        if let Some(opening) = before.filter(|opening| *opening >= started) {
            self.opening_solar_masses += balance_at(opening);
        }
        if in_window(started) {
            self.funded_solar_masses += disk.initial_mass().solar_masses() - unrecorded;
        }
        if accretion.is_some_and(in_window) {
            self.transferred_to_planets_solar_masses += planets;
            self.transferred_to_moons_solar_masses += moons;
        }
        if in_window(dispersal) {
            self.dispersed_solar_masses += dispersed;
        }
        self.closing_solar_masses += balance_at(end);
        self.unrecorded_solar_masses += unrecorded;
    }
}

impl ObjectRegistry {
    pub fn matter_inventory(&self) -> MatterInventory {
        let star_metal = self
            .stars()
            .map(|star| star.mass().solar_masses() * star.birth_composition().metallicity())
            .sum();
        let mut active_disk_mass = 0.0;
        let mut dispersed_disk_mass = 0.0;
        let mut disk_metal = 0.0;
        let mut disk_products_metal = 0.0;
        for disk in self.protoplanetary_disks() {
            let remaining = disk.remaining_mass().solar_masses();
            let dispersed = disk.dispersed_mass().solar_masses();
            let planets = disk.mass_transferred_to_planets().solar_masses();
            let moons = disk.mass_transferred_to_moons().solar_masses();
            active_disk_mass += remaining;
            dispersed_disk_mass += dispersed;
            disk_metal += remaining * disk.birth_metallicity();
            disk_products_metal += (dispersed + planets + moons) * disk.birth_metallicity();
        }
        MatterInventory {
            gas_solar_masses: self.gas_reservoir_solar_masses(),
            stellar_solar_masses: self.stars().map(|star| star.mass().solar_masses()).sum(),
            protoplanetary_disk_solar_masses: active_disk_mass,
            dispersed_disk_solar_masses: dispersed_disk_mass,
            planet_solar_masses: self.planets().map(|body| body.mass().solar_masses()).sum(),
            moon_solar_masses: self.moons().map(|body| body.mass().solar_masses()).sum(),
            asteroid_solar_masses: self
                .asteroids()
                .map(|body| body.mass().solar_masses())
                .sum(),
            comet_solar_masses: self.comets().map(|body| body.mass().solar_masses()).sum(),
            aggregate_solar_masses: self
                .asteroid_belts()
                .map(|body| body.total_mass().solar_masses())
                .sum::<f64>()
                + self
                    .comet_clouds()
                    .map(|body| body.total_mass().solar_masses())
                    .sum::<f64>()
                + self
                    .debris_disks()
                    .map(|body| body.total_mass().solar_masses())
                    .sum::<f64>(),
            gas_metal_solar_masses: self.gas_reservoir_solar_masses()
                * self.gas_composition().metallicity(),
            stellar_birth_metal_proxy_solar_masses: star_metal,
            disk_birth_metal_proxy_solar_masses: disk_metal,
            disk_products_metal_proxy_solar_masses: disk_products_metal,
        }
    }
}
