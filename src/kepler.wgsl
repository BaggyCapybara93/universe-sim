struct OrbitInput {
    orbital: vec4<f32>,
    phase: vec4<f32>,
};

struct OrbitOutput {
    position: vec4<f32>,
    velocity: vec4<f32>,
};

@group(0) @binding(0)
var<storage, read> inputs: array<OrbitInput>;

@group(0) @binding(1)
var<storage, read_write> outputs: array<OrbitOutput>;

const TAU: f32 = 6.283185307179586;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= arrayLength(&inputs)) {
        return;
    }

    let input = inputs[index];
    let a = input.orbital.x;
    let eccentricity = input.orbital.y;
    let inclination = input.orbital.z;
    let node = input.orbital.w;
    let periapsis = input.phase.x;
    let mean_anomaly = input.phase.y;
    let mean_motion = input.phase.z;

    var eccentric_anomaly = mean_anomaly;
    if (eccentricity >= 0.8) {
        eccentric_anomaly = 3.141592653589793;
    }
    for (var iteration = 0u; iteration < 24u; iteration += 1u) {
        let residual = eccentric_anomaly - eccentricity * sin(eccentric_anomaly) - mean_anomaly;
        let derivative = 1.0 - eccentricity * cos(eccentric_anomaly);
        let correction = residual / derivative;
        eccentric_anomaly -= correction;
        if (abs(correction) < 2.0e-6 || abs(residual) < 2.0e-6) {
            break;
        }
    }

    let sin_e = sin(eccentric_anomaly);
    let cos_e = cos(eccentric_anomaly);
    let one_minus_e_cos = 1.0 - eccentricity * cos_e;
    let sqrt_one_minus_e2 = sqrt(1.0 - eccentricity * eccentricity);
    let plane_x = a * (cos_e - eccentricity);
    let plane_y = a * sqrt_one_minus_e2 * sin_e;
    let velocity_scale = mean_motion * a / one_minus_e_cos;
    let plane_vx = -velocity_scale * sin_e;
    let plane_vy = velocity_scale * sqrt_one_minus_e2 * cos_e;

    let sin_node = sin(node);
    let cos_node = cos(node);
    let sin_inclination = sin(inclination);
    let cos_inclination = cos(inclination);
    let sin_periapsis = sin(periapsis);
    let cos_periapsis = cos(periapsis);

    outputs[index].position = vec4<f32>(
        (cos_node * cos_periapsis - sin_node * sin_periapsis * cos_inclination) * plane_x
            + (-cos_node * sin_periapsis - sin_node * cos_periapsis * cos_inclination) * plane_y,
        (sin_node * cos_periapsis + cos_node * sin_periapsis * cos_inclination) * plane_x
            + (-sin_node * sin_periapsis + cos_node * cos_periapsis * cos_inclination) * plane_y,
        sin_periapsis * sin_inclination * plane_x + cos_periapsis * sin_inclination * plane_y,
        0.0,
    );
    outputs[index].velocity = vec4<f32>(
        (cos_node * cos_periapsis - sin_node * sin_periapsis * cos_inclination) * plane_vx
            + (-cos_node * sin_periapsis - sin_node * cos_periapsis * cos_inclination) * plane_vy,
        (sin_node * cos_periapsis + cos_node * sin_periapsis * cos_inclination) * plane_vx
            + (-sin_node * sin_periapsis + cos_node * cos_periapsis * cos_inclination) * plane_vy,
        sin_periapsis * sin_inclination * plane_vx + cos_periapsis * sin_inclination * plane_vy,
        0.0,
    );
}
