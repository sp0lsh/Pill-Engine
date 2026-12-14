//! The server room the tree grows in: rows of dark racks seen only by their status LEDs, as in
//! "Racks line" (Tristan Schmurr, CC BY 2.0, https://www.flickr.com/photos/58411470@N00/8475764430).
//! The LEDs are the dormant peers: each handshake pulls one off its rack onto the tree.

use pill_engine::{define_component, game::*};

use crate::network::{far_scale, hash01, y_onto};

/// Floor height: the tree's lowest peers sit just above it.
pub(crate) const FLOOR_Y: f32 = -0.6;
/// Rack height, about 40% of the tree's: the tree stands above the LED skyline.
pub(crate) const RACK_HEIGHT: f32 = 3.6;
pub(crate) const RACK_WIDTH: f32 = 0.6;
const RACK_DEPTH: f32 = 1.1;
pub(crate) const RACK_GAP: f32 = 0.035;
/// Rack fronts on either side of the aisle, clear of the tree's base (radius ≈ 2.5 m).
pub(crate) const AISLE_HALF_WIDTH: f32 = 3.4;
/// The side rows run from the edge of the camera's widest shot to the back row.
pub(crate) const SIDE_ROW_Z: (f32, f32) = (-12.0, 4.4);
/// The back row faces the camera behind the tree.
pub(crate) const BACK_ROW_Z: f32 = 5.0;
pub(crate) const BACK_ROW_X: f32 = 8.0;
/// LED spacing within a cluster, and how far LEDs stand off the rack front.
const LED_PITCH: f32 = 0.034;
const LED_STANDOFF: f32 = 0.012;

pub(crate) struct Rack {
    pub center: Vector3f,
    pub size: Vector3f,
}

pub(crate) struct Slot {
    pub position: Vector3f,
    /// Euler rotation laying the LED pill along the rack front.
    pub rotation: Vector3f,
    pub green: bool,
    /// 0..1, the LED's blink rate, duty and phase.
    pub seed: f32,
}

/// The light a rack's LEDs cast, as one point light per half rack: colours the rack front and
/// draws the LEDs' streaks on the glossy floor, as in the reference.
pub(crate) struct Glow {
    pub position: Vector3f,
    pub color: [f32; 3],
    pub slots: Vec<usize>,
}

pub(crate) struct Room {
    pub racks: Vec<Rack>,
    pub slots: Vec<Slot>,
    pub glows: Vec<Glow>,
}

// A rack glow: dims as its LEDs go out, from `fade_from` to `fade_to`, down to the share `kept`.
define_component!(RackLight {
    intensity: f32,
    kept: f32,
    fade_from: f32,
    fade_to: f32,
});

// A status LED: blinks by scale (its material is fixed), and goes dark at `off_at`.
define_component!(RackLed {
    scale: f32,
    // Steady LEDs have rate 0
    rate: f32,
    duty: f32,
    phase: f32,
    off_at: f32,
});

/// Lays out the racks and every LED slot on their fronts, deterministically.
pub(crate) fn room() -> Room {
    let mut racks = Vec::new();
    let mut slots: Vec<Slot> = Vec::new();
    let mut glows = Vec::new();
    let pitch = RACK_WIDTH + RACK_GAP;

    // Side rows: fronts face into the aisle (±x), LEDs lie along z
    for side in [-1.0f32, 1.0] {
        let front_x = side * AISLE_HALF_WIDTH;
        let along_z = y_onto(Vector3f::Z);
        let mut z = SIDE_ROW_Z.0;
        while z + RACK_WIDTH <= SIDE_ROW_Z.1 {
            let center_z = z + RACK_WIDTH * 0.5;
            racks.push(Rack {
                center: Vector3f::new(front_x + side * RACK_DEPTH * 0.5, FLOOR_Y + RACK_HEIGHT * 0.5, center_z),
                size: Vector3f::new(RACK_DEPTH, RACK_HEIGHT, RACK_WIDTH),
            });
            let rack_seed = hash01(center_z * 3.17 + side * 41.0);
            let first = slots.len();
            for (across, height, green, seed) in rack_front(rack_seed) {
                slots.push(Slot {
                    position: Vector3f::new(
                        front_x - side * LED_STANDOFF,
                        FLOOR_Y + height,
                        center_z + across,
                    ),
                    rotation: along_z,
                    green,
                    seed,
                });
            }
            glow(&slots, first, Vector3f::new(-side, 0.0, 0.0), &mut glows);
            z += pitch;
        }
    }

    // Back row: fronts face the camera (−z), LEDs lie along x
    let along_x = y_onto(Vector3f::X);
    let mut x = -BACK_ROW_X;
    while x + RACK_WIDTH <= BACK_ROW_X {
        let center_x = x + RACK_WIDTH * 0.5;
        racks.push(Rack {
            center: Vector3f::new(center_x, FLOOR_Y + RACK_HEIGHT * 0.5, BACK_ROW_Z + RACK_DEPTH * 0.5),
            size: Vector3f::new(RACK_WIDTH, RACK_HEIGHT, RACK_DEPTH),
        });
        let rack_seed = hash01(center_x * 5.71 + 97.0);
        let first = slots.len();
        for (across, height, green, seed) in rack_front(rack_seed) {
            slots.push(Slot {
                position: Vector3f::new(center_x + across, FLOOR_Y + height, BACK_ROW_Z - LED_STANDOFF),
                rotation: along_x,
                green,
                seed,
            });
        }
        glow(&slots, first, -Vector3f::Z, &mut glows);
        x += pitch;
    }

    Room { racks, slots, glows }
}

/// Defguard green (#00c8a0) and blue (#4976ff), linear.
const GREEN: [f32; 3] = [0.0, 0.578, 0.352];
const BLUE: [f32; 3] = [0.067, 0.184, 1.0];
/// Where the glow sits relative to the rack front: just behind it, so it lights the floor and
/// leaves no hot spot on the front (the LEDs' own halos are bloom).
const GLOW_STANDOFF: f32 = -0.01;

/// Splits the LEDs `slots[first..]` of one rack into a lower and an upper glow, each coloured by
/// its share of green and blue LEDs.
fn glow(slots: &[Slot], first: usize, facing: Vector3f, glows: &mut Vec<Glow>) {
    let split = FLOOR_Y + RACK_HEIGHT * 0.45;
    for upper in [false, true] {
        let members: Vec<usize> = (first..slots.len())
            .filter(|&i| (slots[i].position.y > split) == upper)
            .collect();
        if members.is_empty() {
            continue;
        }
        let count = members.len() as f32;
        let center = members.iter().map(|&i| slots[i].position).sum::<Vector3f>() / count;
        let greens = members.iter().filter(|&&i| slots[i].green).count() as f32 / count;
        let mixed: [f32; 3] = std::array::from_fn(|c| GREEN[c] * greens + BLUE[c] * (1.0 - greens));
        let peak = mixed.iter().copied().fold(0.0, f32::max);
        glows.push(Glow {
            position: center + facing * GLOW_STANDOFF,
            color: mixed.map(|c| c / peak),
            slots: members,
        });
    }
}

/// LEDs on one rack front as (offset across the front, height, green, seed): servers of a few
/// heights stacked up the rack, most with a short bar of LEDs at one side, some with a second.
fn rack_front(rack_seed: f32) -> Vec<(f32, f32, bool, f32)> {
    const UNIT: f32 = 0.08;
    let mut leds = Vec::new();
    let mut height = 0.12 + 0.2 * rack_seed;
    let mut server = 0.0f32;
    // Some racks are half empty: their upper servers are blank panels
    let filled_to = RACK_HEIGHT * (0.55 + 0.45 * hash01(rack_seed * 13.3 + 2.0));
    while height < filled_to - UNIT {
        server += 1.0;
        let h = |k: f32| hash01(rack_seed * 71.3 + server * 7.77 + k);
        let units = 1.0 + (h(1.0) * 4.0).floor();
        let mid = height + units * UNIT * 0.5;
        if h(2.0) < 0.65 {
            let green = h(3.0) < 0.62;
            let count = 2 + (h(4.0) * 5.0) as usize;
            // Bars start near one edge of the front, like drive bays or port LEDs
            let start = -RACK_WIDTH * 0.5 + 0.05 + h(5.0) * (RACK_WIDTH - 0.1 - count as f32 * LED_PITCH).max(0.0);
            for i in 0..count {
                leds.push((start + i as f32 * LED_PITCH, mid, green, h(10.0 + i as f32)));
            }
            if h(6.0) < 0.3 {
                // A lone status LED at the other edge, the other colour
                let across = RACK_WIDTH * 0.5 - 0.05 - h(7.0) * 0.05;
                leds.push((across, mid + (h(8.0) - 0.5) * UNIT * 0.5, !green, h(9.0)));
            }
        }
        height += units * UNIT + 0.01;
    }
    leds
}

pub(crate) fn rack_leds_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    let camera = crate::game::camera_position(engine)?;
    for (_, transform, led) in engine.iterate_two_components_mut::<TransformComponent, RackLed>()? {
        let far = far_scale((transform.position - camera).length());
        let lit = if led.rate == 0.0 {
            1.0
        } else if ((time * led.rate + led.phase).fract()) < led.duty {
            1.0
        } else {
            0.0
        };
        // Goes out with a short shrink, so a departing LED reads as leaving, not vanishing
        let out = 1.0 - ((time - led.off_at) / 0.12).clamp(0.0, 1.0);
        transform.set_scale(Vector3f::splat(led.scale * far * lit * out));
    }
    Ok(())
}

pub(crate) fn rack_lights_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    for (_, light, glow) in engine.iterate_two_components_mut::<LightComponent, RackLight>()? {
        let span = (glow.fade_to - glow.fade_from).max(1e-3);
        let left = 1.0 - ((time - glow.fade_from) / span).clamp(0.0, 1.0);
        light.intensity = glow.intensity * (glow.kept + (1.0 - glow.kept) * left);
    }
    Ok(())
}
