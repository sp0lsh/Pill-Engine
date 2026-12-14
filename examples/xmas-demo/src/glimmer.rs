//! The card's glimmer, in the star's warm white: four-point glints that flash slowly on peers and
//! turn on the star, and a few small motes drifting down around the tree. Everything moves
//! and fades over seconds, never frame to frame.

use pill_engine::{define_component, game::*};

use crate::game::{camera_position, LINK_MESH_HEIGHT};
use crate::network::{clock, far_scale, hash01, smooth_at, y_onto};

/// A glint arm's width per metre of distance: about two pixels wide at any distance.
const GLINT_WIDTH_PER_METRE: f32 = 0.0022;
const GLINT_RISE: f32 = 0.35;
const GLINT_FALL: f32 = 0.6;
/// How far a glint sits in front of its peer, towards the camera.
const GLINT_LIFT: f32 = 0.2;

/// The motes come with the gateway and stay through the lockup.
const MOTES_FROM: f32 = 15.0;
const MOTES_FADE_IN: f32 = 4.0;
const MOTE_FLOOR: f32 = -0.5;
const MOTE_CEILING: f32 = 9.0;
const MOTE_SWAY: f32 = 0.12;
// One arm of a glint on `anchor`: flashes once per `period` from `from`, or stays on once lit
// when `period` is 0 (the star's).
define_component!(Glint {
    anchor: Vector3f,
    from: f32,
    period: f32,
    offset: f32,
    length: f32,
    // The arm's angle in the view plane and its turn, in degrees and degrees per second
    angle: f32,
    spin: f32,
});

// A mote drifting down from `origin`, swaying slowly.
define_component!(Mote {
    origin: Vector3f,
    fall: f32,
    sway: f32,
    phase: f32,
    size: f32,
});

/// The two arms of a glint on a peer, flashing every 6–10 s once the peer has landed.
pub(crate) fn peer_glint(anchor: Vector3f, landed_at: f32, seed: f32) -> [Glint; 2] {
    let h = |k: f32| hash01(seed * 57.3 + k);
    let period = 6.0 + 4.0 * h(1.0);
    let spin = (5.0 + 10.0 * h(3.0)) * if h(4.0) < 0.5 { -1.0 } else { 1.0 };
    let arm = |angle: f32| Glint {
        anchor,
        from: landed_at + 1.0,
        period,
        offset: period * h(2.0),
        length: 0.3 + 0.1 * h(5.0),
        angle: angle + 90.0 * h(6.0),
        spin,
    };
    [arm(0.0), arm(90.0)]
}

/// The star's glint: two long arms and two short diagonal ones, on from `from`, turning slowly.
pub(crate) fn star_glint(anchor: Vector3f, from: f32) -> [Glint; 4] {
    let arm = |angle: f32, length: f32| Glint {
        anchor,
        from,
        period: 0.0,
        offset: 0.0,
        length,
        angle,
        spin: 6.0,
    };
    [arm(0.0, 1.1), arm(90.0, 1.1), arm(45.0, 0.5), arm(135.0, 0.5)]
}

/// Motes around the tree, at its depth: in focus, never between the camera and the tree.
pub(crate) fn motes(count: usize) -> Vec<Mote> {
    (0..count)
        .map(|index| {
            let h = |k: f32| hash01(index as f32 * 12.9898 + k * 78.233);
            Mote {
                origin: Vector3f::new(
                    -3.0 + 6.0 * h(1.0),
                    MOTE_FLOOR + (MOTE_CEILING - MOTE_FLOOR) * h(2.0),
                    -4.0 + 8.0 * h(3.0),
                ),
                fall: 0.04 + 0.03 * h(4.0),
                sway: 0.06 + 0.04 * h(5.0),
                phase: std::f32::consts::TAU * h(6.0),
                size: 0.045 + 0.008 * h(7.0),
            }
        })
        .collect()
}

/// A glint's brightness at `time`: a quick rise and a slower fall once per period, or on for
/// good with a slow breath.
fn glint_envelope(glint: &Glint, time: f32) -> f32 {
    if time < glint.from {
        return 0.0;
    }
    if glint.period == 0.0 {
        return smooth_at(time, glint.from, 0.8) * (1.0 + 0.12 * (0.8 * time).sin());
    }
    let local = (time - glint.from + glint.offset).rem_euclid(glint.period);
    smooth_at(local, 0.0, GLINT_RISE) * (1.0 - smooth_at(local, GLINT_RISE, GLINT_FALL))
}

pub(crate) fn glints_system(engine: &mut Engine) -> Result<()> {
    let time = clock(engine)?;
    let camera = camera_position(engine)?;
    for (_, transform, glint) in engine.iterate_two_components_mut::<TransformComponent, Glint>()? {
        let envelope = glint_envelope(glint, time);
        if envelope <= 0.0 {
            transform.set_scale(Vector3f::ZERO);
            continue;
        }
        // Lies in the view plane, so it always reads as a cross
        let to_anchor = glint.anchor - camera;
        let distance = to_anchor.length();
        let view = to_anchor.normalize_or_zero();
        let right = Vector3f::Y.cross(view).normalize_or_zero();
        let up = view.cross(right);
        let angle = (glint.angle + glint.spin * time).to_radians();
        let width = GLINT_WIDTH_PER_METRE * distance;
        transform.set_position(glint.anchor - view * GLINT_LIFT);
        transform.set_rotation(y_onto(right * angle.cos() + up * angle.sin()));
        transform.set_scale(Vector3f::new(
            width,
            glint.length * envelope / LINK_MESH_HEIGHT,
            width,
        ));
    }
    Ok(())
}

pub(crate) fn motes_system(engine: &mut Engine) -> Result<()> {
    let time = clock(engine)?;
    let camera = camera_position(engine)?;
    let appear = smooth_at(time, MOTES_FROM, MOTES_FADE_IN);
    for (_, transform, mote) in engine.iterate_two_components_mut::<TransformComponent, Mote>()? {
        if appear <= 0.0 {
            transform.set_scale(Vector3f::ZERO);
            continue;
        }
        let span = MOTE_CEILING - MOTE_FLOOR;
        let height = (mote.origin.y - MOTE_FLOOR - mote.fall * time).rem_euclid(span);
        // Fades out into the floor and back in at the top, so the wrap never pops
        let edge = smooth_at(height, 0.0, 0.4) * (1.0 - smooth_at(height, span - 0.6, 0.6));
        let swing = std::f32::consts::TAU * mote.sway * time + mote.phase;
        let position = Vector3f::new(
            mote.origin.x + MOTE_SWAY * swing.sin(),
            MOTE_FLOOR + height,
            mote.origin.z + MOTE_SWAY * (0.8 * swing).cos(),
        );
        let far = far_scale((position - camera).length());
        let breath = 1.0 + 0.12 * (std::f32::consts::TAU * 0.15 * time + mote.phase).sin();
        let size = mote.size * far * appear * edge * breath;
        transform.set_position(position);
        // The link mesh is twice as long as wide: squashed to about round
        transform.set_scale(Vector3f::new(size, size * 0.6, size));
    }
    Ok(())
}
