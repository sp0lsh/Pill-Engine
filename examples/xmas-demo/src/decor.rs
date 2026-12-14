//! The room's Christmas: fairy
//! lights draped along the rack tops, switching on in a wave out from the tree as the room warms,
//! and gifts dropping under the tree as the star's reply reaches its base.

use pill_engine::{define_component, game::*};

use crate::game::{camera_position, twinkle};
use crate::network::{clock, ease_out_at, far_scale, hash01, pulse_at, smooth_at, STAR_AT, STAR_HEIGHT};
use crate::racks::{
    AISLE_HALF_WIDTH, BACK_ROW_X, BACK_ROW_Z, FLOOR_Y, RACK_GAP, RACK_HEIGHT, RACK_WIDTH, SIDE_ROW_Z,
};

/// The room warms from the gateway to the lockup: grade and garlands.
pub(crate) const WARM_FROM: f32 = 13.0;
pub(crate) const WARM_SPAN: f32 = STAR_AT + 1.0 - WARM_FROM;

/// The ceiling, high enough over the star for its light to spread.
pub(crate) const CEILING_Y: f32 = STAR_HEIGHT + 1.6;

/// A swag hangs between hooks this many racks apart, sagging this far (m).
const HOOK_EVERY: f32 = 2.0;
const SAG: f32 = 0.25;
/// The side rows' garlands stop short of the camera: nearer, their bulbs blur into streaks.
const GARLAND_NEAR_Z: f32 = -9.0;
const BULB_SPACING: f32 = 0.12;
/// Hooks sit this far below the rack tops and in front of the fronts (m).
const HOOK_DROP: f32 = 0.06;
const HOOK_OUT: f32 = 0.05;
/// A swag's light sits this far into the aisle from its low point, and this far below it (m): out
/// and down enough to light the rack front from top to bottom, and the floor.
const LIGHT_OUT: f32 = 0.6;
const LIGHT_DROP: f32 = 1.2;
/// The switch-on wave's speed out from the tree along the strings (m/s), and a bulb's fade-in.
const WAVE_SPEED: f32 = 5.0;
const BULB_FADE: f32 = 0.6;
/// How much a bulb swells when it twinkles.
const BULB_TWINKLE: f32 = 0.25;
/// A bulb's smallest size per metre of distance: about two pixels on a 540 px tall canvas, so far
/// bulbs never fall below a pixel and shimmer as the camera moves.
const BULB_MIN_PER_METRE: f32 = 0.0032;

/// Gifts drop one after another, the first as the star's reply reaches the tree's base.
const GIFT_STAGGER: f32 = 0.15;
/// A gift's drop: grows in over `GIFT_GROW` near the top, falls `GIFT_DROP` m under gravity,
/// stretched by up to `GIFT_STRETCH` along the fall, lands squashed by `GIFT_SQUASH` and settles
/// with one rebound over `GIFT_SETTLE`. The bow rides its box and squashes `BOW_DELAY` after it.
const GIFT_DROP: f32 = 0.5;
const GRAVITY: f32 = 9.8;
const GIFT_GROW: f32 = 0.12;
const GIFT_STRETCH: f32 = 0.15;
const GIFT_SQUASH: f32 = 0.15;
const GIFT_SETTLE: f32 = 0.3;
const BOW_DELAY: f32 = 0.08;

// A fairy-light bulb: fades in at `on_at`, then twinkles slowly.
define_component!(Bulb {
    on_at: f32,
    scale: f32,
    phase: f32,
});

// The light at a swag's low point, on with its bulbs.
define_component!(SwagLight {
    on_at: f32,
    intensity: f32,
});

// A gift's part: its box drops from `drop_at`, landing on `base`; the part's centre rests `lift`
// above the box's top, `top` above `base` (0 for the box and its ribbons). A bow squashes and
// stretches `delay` after its box.
define_component!(Present {
    base: Vector3f,
    top: f32,
    lift: f32,
    scale: Vector3f,
    drop_at: f32,
    delay: f32,
});

pub(crate) struct Swag {
    pub bulbs: Vec<(Vector3f, f32)>,
    pub light: Vector3f,
    pub on_at: f32,
}

/// One swag from `from` to `to` on a rack front facing `facing`; `path` is the wave's distance to
/// `from` along the string.
fn swag(from: Vector3f, to: Vector3f, facing: Vector3f, path: f32) -> Swag {
    let length = from.distance(to);
    let count = (length / BULB_SPACING).ceil() as usize;
    let at = |u: f32| from + (to - from) * u - Vector3f::new(0.0, SAG * 4.0 * u * (1.0 - u), 0.0);
    let on_at = |u: f32| WARM_FROM + 0.3 + (path + length * u) / WAVE_SPEED;
    Swag {
        bulbs: (0..count)
            .map(|i| {
                let u = (i as f32 + 0.5) / count as f32;
                (at(u), on_at(u))
            })
            .collect(),
        light: at(0.5) + facing * LIGHT_OUT - Vector3f::new(0.0, LIGHT_DROP, 0.0),
        on_at: on_at(0.5),
    }
}

/// Garlands along the top fronts of both side rows and the back row, the wave starting behind
/// the tree and running out along the side rows towards the camera.
pub(crate) fn garland() -> Vec<Swag> {
    let span = HOOK_EVERY * (RACK_WIDTH + RACK_GAP);
    let hook_y = FLOOR_Y + RACK_HEIGHT - HOOK_DROP;
    let mut swags = Vec::new();
    for side in [-1.0f32, 1.0] {
        let x = side * (AISLE_HALF_WIDTH - HOOK_OUT);
        let mut z = SIDE_ROW_Z.1 - RACK_GAP;
        while z - span >= GARLAND_NEAR_Z {
            let path = AISLE_HALF_WIDTH + (SIDE_ROW_Z.1 - z);
            let (from, to) = (Vector3f::new(x, hook_y, z), Vector3f::new(x, hook_y, z - span));
            swags.push(swag(from, to, Vector3f::new(-side, 0.0, 0.0), path));
            z -= span;
        }
    }
    let z = BACK_ROW_Z - HOOK_OUT;
    for side in [-1.0f32, 1.0] {
        let mut x = 0.0f32;
        while x + span <= BACK_ROW_X {
            swags.push(swag(
                Vector3f::new(side * x, hook_y, z),
                Vector3f::new(side * (x + span), hook_y, z),
                -Vector3f::Z,
                x,
            ));
            x += span;
        }
    }
    swags
}

/// A bulb switching on at `on_at`, its size and twinkle seeded by `seed`.
pub(crate) fn bulb(on_at: f32, seed: f32, scale: f32) -> Bulb {
    Bulb {
        on_at,
        scale: scale * (0.85 + 0.3 * hash01(seed * 3.1 + 1.0)),
        phase: std::f32::consts::TAU * hash01(seed * 7.7 + 2.0),
    }
}

pub(crate) struct GiftPart {
    pub present: Present,
    pub rotation: Vector3f,
    /// A bow loop (pill mesh) rather than a box or ribbon band (cube mesh).
    pub pill: bool,
    /// Wrapping paper rather than ribbon, and red rather than gold.
    pub paper: bool,
    pub red: bool,
}

/// Six gifts on the camera side of the tree's base, each a box, two ribbon bands and a bow of two
/// pills, red with gold ribbon or gold with red.
pub(crate) fn gifts() -> Vec<GiftPart> {
    // (angle from the camera's side, degrees; radius; width, height, depth; red paper)
    #[rustfmt::skip]
    const GIFTS: [(f32, f32, f32, f32, f32, bool); 6] = [
        (-62.0, 2.30, 0.70, 0.55, 0.60, true),
        (-38.0, 2.10, 0.50, 0.45, 0.50, false),
        (-12.0, 2.35, 0.80, 0.50, 0.65, true),
        ( 14.0, 2.05, 0.55, 0.70, 0.55, false),
        ( 37.0, 2.30, 0.60, 0.40, 0.75, true),
        ( 60.0, 2.15, 0.45, 0.55, 0.45, false),
    ];
    const BAND: f32 = 0.14;
    let mut parts = Vec::new();
    for (index, &(angle, radius, width, height, depth, red)) in GIFTS.iter().enumerate() {
        let a = angle.to_radians();
        let base = Vector3f::new(radius * a.sin(), FLOOR_Y, -radius * a.cos());
        let yaw = 360.0 * hash01(index as f32 * 5.3 + 0.4);
        let drop_at = pulse_at(0.0) + GIFT_STAGGER * index as f32;
        let mut part = |scale: Vector3f, top: f32, lift: f32, roll: f32, pill: bool, paper: bool| {
            let delay = if pill { BOW_DELAY } else { 0.0 };
            parts.push(GiftPart {
                present: Present { base, top, lift, scale, drop_at, delay },
                rotation: Vector3f::new(0.0, yaw, roll),
                pill,
                paper,
                red: red == paper,
            })
        };
        part(Vector3f::new(width, height, depth), 0.0, height * 0.5, 0.0, false, true);
        part(Vector3f::new(width + 0.02, height + 0.02, depth * BAND), 0.0, height * 0.5, 0.0, false, false);
        part(Vector3f::new(width * BAND, height + 0.02, depth + 0.02), 0.0, height * 0.5, 0.0, false, false);
        for roll in [-55.0, 55.0] {
            part(Vector3f::splat(0.07), height, 0.07, roll, true, false);
        }
    }
    parts
}

pub(crate) fn garland_system(engine: &mut Engine) -> Result<()> {
    let time = clock(engine)?;
    let camera = camera_position(engine)?;
    for (_, transform, bulb) in engine.iterate_two_components_mut::<TransformComponent, Bulb>()? {
        let on = smooth_at(time, bulb.on_at, BULB_FADE);
        if on <= 0.0 {
            transform.set_scale(Vector3f::ZERO);
            continue;
        }
        let distance = (transform.position - camera).length();
        let size = (bulb.scale * far_scale(distance)).max(BULB_MIN_PER_METRE * distance);
        let swell = 1.0 + BULB_TWINKLE * twinkle(time - bulb.on_at - BULB_FADE, bulb.phase);
        transform.set_scale(Vector3f::splat(size * on * swell));
    }
    for (_, light, swag) in engine.iterate_two_components_mut::<LightComponent, SwagLight>()? {
        light.intensity = swag.intensity * smooth_at(time, swag.on_at, BULB_FADE);
    }
    Ok(())
}

/// A drop `since` seconds in: (size 0..1, height above its resting place, vertical stretch).
/// Falls under gravity, stretching with speed; lands squashed, rebounds once and settles.
fn gift_drop(since: f32) -> (f32, f32, f32) {
    if since < 0.0 {
        return (0.0, GIFT_DROP, 1.0);
    }
    let size = ease_out_at(since, 0.0, GIFT_GROW);
    let fall = (2.0 * GIFT_DROP / GRAVITY).sqrt();
    if since < fall {
        let u = since / fall;
        return (size, GIFT_DROP * (1.0 - u * u), 1.0 + GIFT_STRETCH * u);
    }
    let settle = ((since - fall) / GIFT_SETTLE).min(1.0);
    let rebound = (1.5 * std::f32::consts::PI * settle).cos() * (1.0 - settle);
    (size, 0.0, 1.0 - GIFT_SQUASH * rebound)
}

pub(crate) fn presents_system(engine: &mut Engine) -> Result<()> {
    let time = clock(engine)?;
    for (_, transform, present) in engine.iterate_two_components_mut::<TransformComponent, Present>()? {
        let (size, height, box_stretch) = gift_drop(time - present.drop_at);
        let (_, _, stretch) = gift_drop(time - present.drop_at - present.delay);
        // The bow rides the box's top through its squash, lagging in its own; parts keep volume
        let y = present.top * box_stretch + present.lift * stretch + height;
        let across = 1.0 / stretch.sqrt();
        transform.set_position(present.base + Vector3f::new(0.0, y, 0.0));
        transform.set_scale(present.scale * size * Vector3f::new(across, stretch, across));
    }
    Ok(())
}
