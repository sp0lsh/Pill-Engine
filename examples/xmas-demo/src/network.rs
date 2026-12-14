//! The network the card grows: peers in a cone, coming online roughly bottom to top, each linking
//! to the nearest peer already online, so the links form a spanning tree. Laid out once; the
//! systems replay it against the clock.

use pill_engine::{define_component, game::*};

pub(crate) const PEER_COUNT: usize = 150;
/// When the first peer comes online (s).
pub(crate) const START: f32 = 5.4;
/// Time from the first peer to the last. Peers join at `START + GROWTH · √(rank / count)`: the
/// first handshakes come one at a time, then the network speeds up.
pub(crate) const GROWTH: f32 = 10.0;
/// How long a handshake takes to travel its link.
pub(crate) const HANDSHAKE: f32 = 0.4;
/// When the top peer comes online, after the last handshake lands.
pub(crate) const STAR_AT: f32 = START + GROWTH + 1.0;

/// Peers online at `time` (the inverse of the join schedule).
pub(crate) fn online_count(time: f32) -> usize {
    if time < START {
        return 0;
    }
    let fraction = ((time - START) / GROWTH).min(1.0);
    ((fraction * fraction * PEER_COUNT as f32).floor() as usize + 1).min(PEER_COUNT)
}

pub(crate) const TREE_HEIGHT: f32 = 9.0;
/// Approximate base radius, for the growth order.
const TREE_RADIUS: f32 = 2.5;
pub(crate) const STAR_HEIGHT: f32 = TREE_HEIGHT + 0.6;

pub(crate) struct Peer {
    pub position: Vector3f,
    /// The peer it shook hands with; `None` for the first.
    pub parent: Option<Vector3f>,
    pub online_at: f32,
    /// 0..1, varies the peer's size, pose, material and twinkle phase.
    pub jitter: f32,
}

// A peer pill: wakes on its rack, flies to its place on the tree and lands as its handshake does.
define_component!(PeerNode {
    // Its LED slot on a rack, and its place on the tree
    dock: Vector3f,
    target: Vector3f,
    // The LED's orientation on the rack front
    dock_rotation: Vector3f,
    // Lights up on the rack at `leave_at - wake`, leaves at `leave_at`, lands at `online_at`
    wake: f32,
    leave_at: f32,
    online_at: f32,
    scale: f32,
    spin: f32,
    rotation: Vector3f,
    // How far it stretches past its size when it lands (squash and stretch)
    overshoot: f32,
    // When the star's reply pulse passes it
    pulse_at: f32,
    // Idle breathing offset (radians)
    phase: f32,
    // How much it swells when it twinkles: fairy lights do, baubles don't
    twinkle: f32,
});

// A light that comes on with the peers around it.
define_component!(PeerLight {
    online_at: f32,
    intensity: f32,
    phase: f32,
});

// A link rod: grows from `from` towards `to` while the handshake travels.
define_component!(Link {
    from: Vector3f,
    to: Vector3f,
    online_at: f32,
    // Travel time: the length at a constant handshake speed
    duration: f32,
    pulse_at: f32,
});

// A packet: a small light travelling a link on a low arc, outbound with the handshake or back
// down with the star's reply.
define_component!(Packet {
    from: Vector3f,
    to: Vector3f,
    online_at: f32,
    duration: f32,
});

/// The parent gathers itself this long before its link leaves (anticipation).
pub(crate) const ANTICIPATION: f32 = 0.15;

/// Peers in the order they come online, each with the online peer it links to.
pub(crate) fn grow() -> Vec<Peer> {
    // Measured LED positions on a real tree (see `gift.rs`), z up, scaled to `TREE_HEIGHT`
    let (bottom, top) = crate::gift::Z_RANGE;
    let metres = TREE_HEIGHT / (top - bottom);
    let places: Vec<(Vector3f, f32)> = crate::gift::LEDS
        .iter()
        .enumerate()
        .map(|(index, &[x, y, z])| {
            let position = Vector3f::new(
                x as f32 * metres,
                (z as f32 - bottom) * metres,
                y as f32 * metres,
            );
            (position, hash01(index as f32 * 7.0 + 1.0))
        })
        .collect();

    // Out from the root and up, so each new peer has a near neighbour online and links stay short
    let mut order: Vec<usize> = (0..PEER_COUNT).collect();
    let key = |index: usize| {
        let (position, _) = places[index];
        let across = (position.x * position.x + position.z * position.z).sqrt() / TREE_RADIUS;
        0.75 * position.y / TREE_HEIGHT + 0.25 * across + 0.1 * hash01(index as f32 * 11.135 + 1.0)
    };
    order.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    let mut online: Vec<Vector3f> = Vec::with_capacity(PEER_COUNT);
    order
        .into_iter()
        .enumerate()
        .map(|(rank, index)| {
            let (position, jitter) = places[index];
            let parent = online.iter().copied().min_by(|a, b| {
                a.distance_squared(position)
                    .total_cmp(&b.distance_squared(position))
            });
            online.push(position);
            Peer {
                position,
                parent,
                online_at: START + GROWTH * (rank as f32 / PEER_COUNT as f32).sqrt(),
                jitter,
            }
        })
        .collect()
}

/// Nearest of `peers` to `point`.
pub(crate) fn nearest(peers: &[Peer], point: Vector3f) -> Vector3f {
    peers
        .iter()
        .map(|peer| peer.position)
        .min_by(|a, b| a.distance_squared(point).total_cmp(&b.distance_squared(point)))
        .unwrap_or(point)
}

/// The card's time (s). Natively, `HANDSHAKE_AT=<s>` starts it that far in, to review one beat.
pub(crate) fn clock(engine: &Engine) -> Result<f32> {
    let time = engine.get_global_component::<TimeComponent>()?.time;
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START_AT: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let start_at = START_AT.get_or_init(|| {
            std::env::var("HANDSHAKE_AT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(0.0)
        });
        return Ok(time + start_at);
    }
    #[cfg(target_arch = "wasm32")]
    Ok(time)
}

/// Deterministic hash → [0, 1) (GLSL sin-hash), as in falling_pills_fx.
pub(crate) fn hash01(seed: f32) -> f32 {
    (seed.sin() * 43_758.547).fract().abs()
}

/// Beyond this distance (m) a lit point (LED, bulb, mote) grows with the square root of its
/// distance, so it stays above a pixel instead of shimmering, without looking as big as near ones.
const FULL_SIZE_DISTANCE: f32 = 9.0;

/// Size factor for a lit point `distance` from the camera: 1 up close, √ growth beyond
/// `FULL_SIZE_DISTANCE`.
pub(crate) fn far_scale(distance: f32) -> f32 {
    (distance / FULL_SIZE_DISTANCE).max(1.0).sqrt()
}

/// Handshake travel speed (m/s): a link's duration is its length over this.
const LINK_SPEED: f32 = 2.4;
/// When the star's reply starts down the tree, and how fast it travels (m/s).
const REPLY_AT: f32 = STAR_AT + HANDSHAKE + 0.3;
pub(crate) const REPLY_SPEED: f32 = 6.0;

/// Travel time of a link from `from` to `to`.
pub(crate) fn link_duration(from: Vector3f, to: Vector3f) -> f32 {
    (from.distance(to) / LINK_SPEED).clamp(0.2, 0.9)
}

/// When the reply pulse, travelling down from the star, reaches `height`.
pub(crate) fn pulse_at(height: f32) -> f32 {
    REPLY_AT + (STAR_HEIGHT - height).max(0.0) / REPLY_SPEED
}

/// 1 when the pulse is at `pulse_at`, falling off within about 0.2 s either side.
pub(crate) fn pulse(time: f32, pulse_at: f32) -> f32 {
    let x = (time - pulse_at) / 0.18;
    (-x * x).exp()
}

/// 0 → 1 over `duration` from `start`, eased in and out (smoothstep).
pub(crate) fn smooth_at(time: f32, start: f32, duration: f32) -> f32 {
    let t = ((time - start) / duration).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 → 1 over `duration` from `start`, eased out.
pub(crate) fn ease_out_at(time: f32, start: f32, duration: f32) -> f32 {
    let t = ((time - start) / duration).clamp(0.0, 1.0);
    1.0 - (1.0 - t) * (1.0 - t)
}

/// Euler rotation (degrees, Rx·Ry·Rz) turning +Y, the pill's axis, onto `direction`.
/// With Ry = 0: Rx(a)·Rz(c)·Y = (−sin c, cos c·cos a, cos c·sin a).
pub(crate) fn y_onto(direction: Vector3f) -> Vector3f {
    let d = direction.normalize_or_zero();
    let c = (-d.x).clamp(-1.0, 1.0).asin();
    let a = d.z.atan2(d.y);
    Vector3f::new(a.to_degrees(), 0.0, c.to_degrees())
}
