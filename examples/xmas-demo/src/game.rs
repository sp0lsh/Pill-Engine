//! Handshake: a Christmas card from the Pill team.
//!
//! A dark server room, its racks seen only by their status LEDs. One LED turns red, leaves its
//! rack and lands in the aisle; from there each handshake pulls another LED off a rack onto a
//! growing tree, and the racks go dark as the tree fills. As it fills the room warms and garlands
//! light up along the rack tops; when the last one lands, the peer at the top comes online, its
//! reply runs back down every link and gifts appear under the tree.

use pill_engine::{define_component, game::*};

use crate::card_text;
use crate::decor::{
    bulb, garland, garland_system, gifts, presents_system, Bulb, Present, SwagLight, CEILING_Y,
    WARM_FROM, WARM_SPAN,
};
use crate::glimmer::{glints_system, motes, motes_system, peer_glint, star_glint, Glint, Mote};
use crate::mesh::make_pill_mesh_bytes;
use crate::network::{
    ease_out_at, grow, hash01, link_duration, nearest, pulse, pulse_at, smooth_at, y_onto, Link,
    Packet, PeerLight, PeerNode, ANTICIPATION, GROWTH, HANDSHAKE, REPLY_SPEED, START,
    STAR_AT, STAR_HEIGHT, TREE_HEIGHT,
};
use crate::racks::{
    rack_leds_system, rack_lights_system, room, RackLed, RackLight, BACK_ROW_Z, FLOOR_Y,
};

/// The room's darkness, #04050a in linear RGB.
const NIGHT: [f32; 3] = [0.0012, 0.0015, 0.0030];

const PEER_SCALE: f32 = 0.09;
const STAR_SCALE: f32 = 0.16;
const PACKET_SCALE: f32 = 0.05;
/// Rack LED: the link mesh (1 × 2) at this scale.
const LED_SCALE: f32 = 0.014;
/// A peer on its rack, before it leaves: about an LED's size.
const DOCKED_SCALE: f32 = 0.012;
/// Link rod: the pill mesh at this radius scale, stretched along its length.
const LINK_THICKNESS: f32 = 0.04;
/// Height of the link mesh (radius 0.5), so a rod of length L scales Y by L / LINK_MESH_HEIGHT.
pub(crate) const LINK_MESH_HEIGHT: f32 = 2.0;
/// Beyond this distance (m) links widen with distance so they stay about two pixels wide; nearer,
/// they keep their true width, so the back of the tree reads thinner than the front.
const LINK_TRUE_WIDTH_DISTANCE: f32 = 25.0;

const STAR_LIGHT_INTENSITY: f32 = 22.0;
/// The tree's light and the garlands': fairy-light amber.
const WARM_LIGHT: [f32; 3] = [1.0, 0.6, 0.33];
/// A garland bulb: the link mesh at this scale, and its swag's light.
const BULB_SCALE: f32 = 0.025;
const SWAG_LIGHT_INTENSITY: f32 = 2.0;
const SWAG_LIGHT_RANGE: f32 = 6.0;
/// One peer in this many is a bauble, red or gold, this much bigger than a light.
const BAUBLE_SHARE: f32 = 0.25;
const BAUBLE_SCALE: f32 = 1.4;
const GRADE_MIX: f32 = 0.6;
/// Every this many peers, one gets a glint.
const GLINT_EVERY: usize = 5;
const MOTE_COUNT: usize = 60;

/// The seed's flight from its rack to the base of the aisle, and how long it glows red first.
const SEED_FLIGHT: f32 = 1.4;
const SEED_WAKE: f32 = 0.7;
/// Every other peer's flight speed (m/s) and limits, and its glow on the rack before it leaves.
const FLIGHT_SPEED: f32 = 5.0;
const FLIGHT_LIMITS: (f32, f32) = (0.55, 1.1);
const WAKE: f32 = 0.2;
/// The seed's LED: on the back row, in the opening shot, about a metre above the floor.
const SEED_DOCK_NEAR: Vector3f = Vector3f::new(0.3, FLOOR_Y + 1.1, BACK_ROW_Z);
/// Share of the non-peer LEDs still blinking when the tree is done.
const LEDS_KEPT: f32 = 0.2;
/// Warm lights inside the tree, bottom to top: the tree lights the room as the racks go dark.
const TREE_LIGHTS: usize = 6;
const TREE_LIGHT_INTENSITY: f32 = 6.0;
/// A rack glow's light, and how far it reaches.
const GLOW_INTENSITY: f32 = 0.35;
const GLOW_RANGE: f32 = 3.0;

// The camera's one continuous shot; it starts by finding the seed on its rack.
define_component!(CameraPath { seed_dock: Vector3f });

pub struct Game {}

impl PillGame for Game {
    fn start(&self, engine: &mut Engine) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        engine.toggle_system("audio_system", UpdatePhase::PostGame, false)?;

        let scene = engine.create_scene("handshake")?;
        engine.set_active_scene(scene)?;
        engine.register_component::<TransformComponent>(scene)?;
        engine.register_component::<MeshRenderingComponent>(scene)?;
        engine.register_component::<CameraComponent>(scene)?;
        engine.register_component::<LightComponent>(scene)?;
        engine.register_component::<PeerNode>(scene)?;
        engine.register_component::<PeerLight>(scene)?;
        engine.register_component::<Link>(scene)?;
        engine.register_component::<Packet>(scene)?;
        engine.register_component::<RackLed>(scene)?;
        engine.register_component::<RackLight>(scene)?;
        engine.register_component::<CameraPath>(scene)?;
        engine.register_component::<Glint>(scene)?;
        engine.register_component::<Mote>(scene)?;
        engine.register_component::<Bulb>(scene)?;
        engine.register_component::<SwagLight>(scene)?;
        engine.register_component::<Present>(scene)?;
        engine.add_system("handshake_camera", camera_system)?;
        engine.add_system("handshake_peers", peers_system)?;
        engine.add_system("handshake_links", links_system)?;
        engine.add_system("handshake_packets", packets_system)?;
        engine.add_system("handshake_lights", lights_system)?;
        engine.add_system("handshake_rack_leds", rack_leds_system)?;
        engine.add_system("handshake_rack_lights", rack_lights_system)?;
        engine.add_system("handshake_glints", glints_system)?;
        engine.add_system("handshake_motes", motes_system)?;
        engine.add_system("handshake_garland", garland_system)?;
        engine.add_system("handshake_presents", presents_system)?;
        engine.add_system("handshake_text", card_text::clock_system)?;

        setup_render_state(engine)?;
        card_text::register(engine)?;

        // --- Resources ---
        let pill_mesh = engine.add_resource(Mesh::from_cooked_mesh_bytes(
            "pill",
            &make_pill_mesh_bytes(12, 24, 4.0, 0.0),
        )?)?;
        let link_mesh = engine.add_resource(Mesh::from_cooked_mesh_bytes(
            "link",
            &make_pill_mesh_bytes(4, 10, LINK_MESH_HEIGHT, 0.0),
        )?)?;
        let cube_mesh = engine.add_resource(Mesh::cube("cube", 1.0))?;

        // Fairy-light amber: peers and garland bulbs
        let peer_material = engine.add_resource(
            Material::new("peer")
                .albedo(Color::new(1.0, 0.75, 0.5))
                .emissive(Color::new(1.5, 0.83, 0.33))
                .roughness(0.3)
                .clearcoat(0.6, 0.05),
        )?;
        // Pill red (#DA1D1F, core #ff5a4d), linear: the sender
        let seed_material = engine.add_resource(
            Material::new("seed")
                .albedo(Color::new(0.70, 0.012, 0.014))
                .emissive(Color::new(2.6, 0.11, 0.07))
                .roughness(0.3)
                .clearcoat(0.6, 0.05),
        )?;
        let star_material = engine.add_resource(
            Material::new("star")
                .albedo(Color::new(1.0, 0.95, 0.85))
                .emissive(Color::new(3.0, 2.5, 1.8)),
        )?;
        // Defguard's `--c-blue` (#4976ff), linear
        let link_material = engine.add_resource(
            Material::new("link")
                .albedo(Color::new(0.01, 0.02, 0.08))
                .emissive(Color::new(0.08, 0.2, 1.1))
                .roughness(0.2),
        )?;
        // Defguard's `--c-green` (#00c8a0), linear: the handshake packets
        let packet_material = engine.add_resource(
            Material::new("packet")
                .albedo(Color::new(0.0, 0.58, 0.35))
                .emissive(Color::new(0.0, 3.5, 2.1)),
        )?;
        // Polished dark floor: the glows draw streaks on it, half-mirrored by SSR
        let floor_material = engine.add_resource(
            Material::new("floor")
                .albedo(Color::new(0.004, 0.0045, 0.005))
                .roughness(0.3),
        )?;
        let rack_material = engine.add_resource(
            Material::new("rack")
                .albedo(Color::new(0.052, 0.057, 0.068))
                .roughness(0.7),
        )?;
        // The dormant LEDs: Defguard green and blue, dimmer than an online peer
        let led_green = engine.add_resource(
            Material::new("led_green")
                .albedo(Color::new(0.0, 0.3, 0.18))
                .emissive(Color::new(0.0, 2.0, 1.2)),
        )?;
        let led_blue = engine.add_resource(
            Material::new("led_blue")
                .albedo(Color::new(0.03, 0.08, 0.4))
                .emissive(Color::new(0.24, 0.6, 3.4)),
        )?;

        // The star's warm white: glints and motes
        let glint_material = engine.add_resource(
            Material::new("glint")
                .albedo(Color::new(1.0, 0.86, 0.66))
                .emissive(Color::new(3.0, 2.58, 1.98)),
        )?;
        let mote_material = engine.add_resource(
            Material::new("mote")
                .albedo(Color::new(0.3, 0.26, 0.2))
                .emissive(Color::new(1.8, 1.55, 1.19)),
        )?;

        // A pale ceiling: the star and the garlands light it
        let ceiling_material = engine.add_resource(
            Material::new("ceiling")
                .albedo(Color::splat(0.35))
                .roughness(0.8),
        )?;

        // Baubles and wrapping: glossy red and gold, a little self-lit so they read against the dark
        let bauble_red = engine.add_resource(
            Material::new("bauble_red")
                .albedo(Color::new(0.55, 0.012, 0.016))
                .emissive(Color::new(0.5, 0.01, 0.012))
                .roughness(0.2)
                .clearcoat(1.0, 0.04),
        )?;
        let bauble_gold = engine.add_resource(
            Material::new("bauble_gold")
                .albedo(Color::new(1.0, 0.7, 0.28))
                .emissive(Color::new(0.45, 0.28, 0.08))
                .metallic(0.85)
                .roughness(0.25),
        )?;
        let gift_red = engine.add_resource(
            Material::new("gift_red")
                .albedo(Color::new(0.42, 0.015, 0.02))
                .roughness(0.55),
        )?;
        let gift_gold = engine.add_resource(
            Material::new("gift_gold")
                .albedo(Color::new(0.8, 0.52, 0.18))
                .metallic(0.4)
                .roughness(0.4),
        )?;

        // --- The room ---
        let room = room();
        for rack in &room.racks {
            engine
                .build_entity(scene)
                .with_component(
                    TransformComponent::builder()
                        .position(rack.center)
                        .scale(rack.size)
                        .build(),
                )
                .with_component(
                    MeshRenderingComponent::builder()
                        .mesh(&cube_mesh)
                        .material(&rack_material)
                        .build(),
                )
                .build();
        }
        engine
            .build_entity(scene)
            .with_component(
                TransformComponent::builder()
                    .position(Vector3f::new(0.0, FLOOR_Y - 0.01, 0.0))
                    .scale(Vector3f::new(120.0, 0.02, 120.0))
                    .build(),
            )
            .with_component(
                MeshRenderingComponent::builder()
                    .mesh(&cube_mesh)
                    .material(&floor_material)
                    .build(),
            )
            .build();

        engine
            .build_entity(scene)
            .with_component(
                TransformComponent::builder()
                    .position(Vector3f::new(0.0, CEILING_Y + 0.05, 0.0))
                    .scale(Vector3f::new(40.0, 0.1, 40.0))
                    .build(),
            )
            .with_component(
                MeshRenderingComponent::builder()
                    .mesh(&cube_mesh)
                    .material(&ceiling_material)
                    .build(),
            )
            .build();

        // --- Garlands along the rack tops, each swag with its own light ---
        for (index, swag) in garland().iter().enumerate() {
            for (k, &(position, on_at)) in swag.bulbs.iter().enumerate() {
                engine
                    .build_entity(scene)
                    .with_component(
                        TransformComponent::builder()
                            .position(position)
                            .scale(Vector3f::ZERO)
                            .build(),
                    )
                    .with_component(
                        MeshRenderingComponent::builder()
                            .mesh(&link_mesh)
                            .material(&peer_material)
                            .build(),
                    )
                    .with_component(bulb(on_at, index as f32 * 31.0 + k as f32, BULB_SCALE))
                    .build();
            }
            engine
                .build_entity(scene)
                .with_component(TransformComponent::builder().position(swag.light).build())
                .with_component(
                    LightComponent::builder()
                        .color(WARM_LIGHT)
                        .intensity(0.0)
                        .range(SWAG_LIGHT_RANGE)
                        .build(),
                )
                .with_component(SwagLight {
                    on_at: swag.on_at,
                    intensity: SWAG_LIGHT_INTENSITY,
                })
                .build();
        }

        // --- Gifts under the tree ---
        for part in gifts() {
            let material = match (part.paper, part.red) {
                (true, true) => &gift_red,
                (true, false) => &gift_gold,
                (false, true) => &bauble_red,
                (false, false) => &bauble_gold,
            };
            engine
                .build_entity(scene)
                .with_component(
                    TransformComponent::builder()
                        .position(part.present.base)
                        .rotation(part.rotation)
                        .scale(Vector3f::ZERO)
                        .build(),
                )
                .with_component(
                    MeshRenderingComponent::builder()
                        .mesh(if part.pill { &pill_mesh } else { &cube_mesh })
                        .material(material)
                        .build(),
                )
                .with_component(part.present)
                .build();
        }

        // --- Peers: each takes the nearest free LED on a rack, in the order they come online ---
        let peers = grow();
        let mut taken = vec![false; room.slots.len()];
        // When each slot's LED goes dark: when its peer leaves, or on the racks' dimming schedule
        let mut off_at: Vec<f32> = room
            .slots
            .iter()
            .map(|slot| {
                if slot.seed < LEDS_KEPT {
                    f32::INFINITY
                } else {
                    // At the pace peers come online, so the racks go dark as the tree fills
                    START + GROWTH * hash01(slot.seed * 917.3 + 3.0).sqrt()
                }
            })
            .collect();
        let mut seed_dock = Vector3f::ZERO;
        for (index, peer) in peers.iter().enumerate() {
            let is_seed = peer.parent.is_none();
            let near = if is_seed { SEED_DOCK_NEAR } else { peer.position };
            let slot_index = (0..room.slots.len())
                .filter(|&i| !taken[i])
                .min_by(|&a, &b| {
                    room.slots[a]
                        .position
                        .distance_squared(near)
                        .total_cmp(&room.slots[b].position.distance_squared(near))
                })
                .expect("more LED slots than peers");
            taken[slot_index] = true;
            let slot = &room.slots[slot_index];

            // Lands as its handshake arrives
            let online_at = peer.online_at
                + peer
                    .parent
                    .map_or(0.0, |parent| link_duration(parent, peer.position) * 0.85);
            let (flight, wake) = if is_seed {
                seed_dock = slot.position;
                (SEED_FLIGHT, SEED_WAKE)
            } else {
                let distance = slot.position.distance(peer.position);
                ((distance / FLIGHT_SPEED).clamp(FLIGHT_LIMITS.0, FLIGHT_LIMITS.1), WAKE)
            };
            let leave_at = online_at - flight;
            off_at[slot_index] = leave_at - wake;

            let bauble = !is_seed && hash01(peer.jitter * 211.3 + 4.0) < BAUBLE_SHARE;
            let material = if is_seed {
                &seed_material
            } else if !bauble {
                &peer_material
            } else if hash01(peer.jitter * 61.7 + 9.0) < 0.5 {
                &bauble_red
            } else {
                &bauble_gold
            };
            let size = (0.8 + 0.4 * peer.jitter) * if bauble { BAUBLE_SCALE } else { 1.0 };
            // Mostly upright, so the capsule outline stays readable at this distance
            let rotation = Vector3f::new(
                (hash01(peer.jitter * 91.7) - 0.5) * 50.0,
                hash01(peer.jitter * 37.1) * 360.0,
                (hash01(peer.jitter * 53.9) - 0.5) * 50.0,
            );
            engine
                .build_entity(scene)
                .with_component(
                    TransformComponent::builder()
                        .position(slot.position)
                        .rotation(slot.rotation)
                        .scale(Vector3f::ZERO)
                        .build(),
                )
                .with_component(
                    MeshRenderingComponent::builder()
                        .mesh(&pill_mesh)
                        .material(material)
                        .build(),
                )
                .with_component(PeerNode {
                    dock: slot.position,
                    target: peer.position,
                    dock_rotation: slot.rotation,
                    wake,
                    leave_at,
                    online_at,
                    scale: PEER_SCALE * size,
                    spin: 0.0,
                    rotation,
                    overshoot: 0.35,
                    pulse_at: pulse_at(peer.position.y),
                    phase: peer.jitter * std::f32::consts::TAU,
                    twinkle: if bauble { 0.0 } else { TWINKLE },
                })
                .build();
            if let Some(parent) = peer.parent {
                spawn_link(engine, scene, &link_mesh, &link_material, &pill_mesh, &packet_material, parent, peer.position, peer.online_at);
            }
            if index % GLINT_EVERY == 2 {
                spawn_glint(engine, scene, &link_mesh, &glint_material, peer_glint(peer.position, online_at, peer.jitter));
            }
        }

        for mote in motes(MOTE_COUNT) {
            engine
                .build_entity(scene)
                .with_component(TransformComponent::builder().scale(Vector3f::ZERO).build())
                .with_component(
                    MeshRenderingComponent::builder()
                        .mesh(&link_mesh)
                        .material(&mote_material)
                        .build(),
                )
                .with_component(mote)
                .build();
        }

        // --- Each rack's glow, dimming as its LEDs go out ---
        for glow in &room.glows {
            let mut times: Vec<f32> = glow.slots.iter().map(|&i| off_at[i]).collect();
            times.sort_by(f32::total_cmp);
            let lit = times.iter().filter(|t| t.is_finite()).count();
            engine
                .build_entity(scene)
                .with_component(TransformComponent::builder().position(glow.position).build())
                .with_component(
                    LightComponent::builder()
                        .color(glow.color)
                        .intensity(GLOW_INTENSITY)
                        .range(GLOW_RANGE)
                        .build(),
                )
                .with_component(RackLight {
                    intensity: GLOW_INTENSITY,
                    kept: 1.0 - lit as f32 / times.len() as f32,
                    fade_from: times[0],
                    fade_to: times[lit.max(1) - 1],
                })
                .build();
        }

        // --- The rack LEDs that are not peers, and the docks' own LEDs until their peer wakes ---
        for (index, slot) in room.slots.iter().enumerate() {
            let h = |k: f32| hash01(slot.seed * 131.7 + k);
            // Most LEDs are steady; a third blink slowly, each at its own rate
            let (rate, duty) = if h(1.0) < 0.34 {
                (0.3 + 1.3 * h(2.0), 0.35 + 0.5 * h(3.0))
            } else {
                (0.0, 1.0)
            };
            engine
                .build_entity(scene)
                .with_component(
                    TransformComponent::builder()
                        .position(slot.position)
                        .rotation(slot.rotation)
                        .scale(Vector3f::ZERO)
                        .build(),
                )
                .with_component(
                    MeshRenderingComponent::builder()
                        .mesh(&link_mesh)
                        .material(if slot.green { &led_green } else { &led_blue })
                        .build(),
                )
                .with_component(RackLed {
                    scale: LED_SCALE * (0.85 + 0.3 * h(4.0)),
                    rate,
                    duty,
                    phase: h(5.0),
                    off_at: off_at[index],
                })
                .build();
        }

        // Warm light from inside the tree, each on when the peers around it are online
        for index in 0..TREE_LIGHTS {
            let height = (index as f32 + 0.5) / TREE_LIGHTS as f32 * TREE_HEIGHT * 0.8;
            let at = peers
                .iter()
                .filter(|peer| peer.position.y <= height)
                .map(|peer| peer.online_at)
                .fold(START, f32::max);
            engine
                .build_entity(scene)
                .with_component(
                    TransformComponent::builder()
                        .position(Vector3f::new(0.0, height, 0.0))
                        .build(),
                )
                .with_component(
                    LightComponent::builder()
                        .color(WARM_LIGHT)
                        .intensity(0.0)
                        .range(9.0)
                        .build(),
                )
                .with_component(PeerLight {
                    online_at: at,
                    intensity: TREE_LIGHT_INTENSITY,
                    phase: index as f32 * 1.7,
                })
                .build();
        }

        // The top peer, its handshake and the light it casts the tree's shadows with
        let star = Vector3f::new(0.0, STAR_HEIGHT, 0.0);
        let below = nearest(&peers, Vector3f::new(0.0, TREE_HEIGHT, 0.0));
        spawn_link(engine, scene, &link_mesh, &link_material, &pill_mesh, &packet_material, below, star, STAR_AT);
        let star_online = STAR_AT + link_duration(below, star) * 0.85;
        spawn_glint(engine, scene, &link_mesh, &glint_material, star_glint(star, star_online));
        engine
            .build_entity(scene)
            .with_component(
                TransformComponent::builder()
                    .position(star)
                    .scale(Vector3f::ZERO)
                    .build(),
            )
            .with_component(
                MeshRenderingComponent::builder()
                    .mesh(&pill_mesh)
                    .material(&star_material)
                    .build(),
            )
            .with_component(PeerNode {
                // Grows in place: it never was an LED
                dock: star,
                target: star,
                dock_rotation: Vector3f::ZERO,
                wake: 0.0,
                leave_at: star_online,
                online_at: star_online,
                scale: STAR_SCALE,
                spin: 18.0,
                rotation: Vector3f::ZERO,
                // The climax: a bigger landing than any peer
                overshoot: 0.8,
                pulse_at: -1.0,
                phase: 0.0,
                twinkle: 0.0,
            })
            .build();
        engine
            .build_entity(scene)
            .with_component(
                TransformComponent::builder()
                    .position(star + Vector3f::new(0.0, 0.4, 0.0))
                    .build(),
            )
            .with_component(
                LightComponent::builder()
                    .color(WARM_LIGHT)
                    .intensity(0.0)
                    .range(22.0)
                    .cast_shadows(true)
                    .build(),
            )
            .with_component(PeerLight {
                online_at: STAR_AT + HANDSHAKE,
                intensity: STAR_LIGHT_INTENSITY,
                phase: 0.0,
            })
            .build();

        engine
            .build_entity(scene)
            .with_component(TransformComponent::default())
            .with_component(
                CameraComponent::builder()
                    .enabled(true)
                    .fov(50.0)
                    .range(0.05..120.0)
                    .build(),
            )
            .with_component(CameraPath { seed_dock })
            .build();

        Ok(())
    }
}

fn spawn_glint<const ARMS: usize>(
    engine: &mut Engine,
    scene: SceneHandle,
    mesh: &MeshHandle,
    material: &MaterialHandle,
    arms: [Glint; ARMS],
) {
    for arm in arms {
        engine
            .build_entity(scene)
            .with_component(TransformComponent::builder().scale(Vector3f::ZERO).build())
            .with_component(
                MeshRenderingComponent::builder()
                    .mesh(mesh)
                    .material(material)
                    .build(),
            )
            .with_component(arm)
            .build();
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_link(
    engine: &mut Engine,
    scene: SceneHandle,
    mesh: &MeshHandle,
    material: &MaterialHandle,
    packet_mesh: &MeshHandle,
    packet_material: &MaterialHandle,
    from: Vector3f,
    to: Vector3f,
    online_at: f32,
) {
    let duration = link_duration(from, to);
    engine
        .build_entity(scene)
        .with_component(
            TransformComponent::builder()
                .position(from)
                .rotation(y_onto(to - from))
                .scale(Vector3f::ZERO)
                .build(),
        )
        .with_component(
            MeshRenderingComponent::builder()
                .mesh(mesh)
                .material(material)
                .build(),
        )
        .with_component(Link {
            from,
            to,
            online_at,
            duration,
            pulse_at: pulse_at((from.y + to.y) * 0.5),
        })
        .build();
    // Out with the handshake, and back down when the star's reply passes the link's upper end
    let reply_from_height = from.y.max(to.y);
    let (upper, lower) = if to.y >= from.y { (to, from) } else { (from, to) };
    for (start, end, at, travel) in [
        (from, to, online_at, duration),
        (
            upper,
            lower,
            pulse_at(reply_from_height),
            (from.distance(to) / REPLY_SPEED).max(0.12),
        ),
    ] {
        engine
            .build_entity(scene)
            .with_component(
                TransformComponent::builder()
                    .position(start)
                    .scale(Vector3f::ZERO)
                    .build(),
            )
            .with_component(
                MeshRenderingComponent::builder()
                    .mesh(packet_mesh)
                    .material(packet_material)
                    .build(),
            )
            .with_component(Packet {
                from: start,
                to: end,
                online_at: at,
                duration: travel,
            })
            .build();
    }
}

/// Upward bulge of a flight, as a fraction of its length.
const FLIGHT_LIFT: f32 = 0.18;

fn peers_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    for (_, transform, peer) in engine.iterate_two_components_mut::<TransformComponent, PeerNode>()? {
        let flies = peer.online_at > peer.leave_at;
        let chord = peer.target - peer.dock;
        let lift = FLIGHT_LIFT * chord.length();
        if flies && time < peer.online_at {
            if time < peer.leave_at - peer.wake {
                transform.set_scale(Vector3f::ZERO);
                continue;
            }
            if time < peer.leave_at {
                // Awake on its rack: it swells a little before it lets go (anticipation)
                let wake = smooth_at(time, peer.leave_at - peer.wake, peer.wake);
                transform.set_position(peer.dock);
                transform.set_rotation(peer.dock_rotation);
                transform.set_scale(Vector3f::splat(DOCKED_SCALE * (1.0 + 0.7 * wake)));
                continue;
            }
            // In flight: an eased arc, stretched along its velocity, growing to its size
            let t = (time - peer.leave_at) / (peer.online_at - peer.leave_at);
            let eased = smooth_at(t, 0.0, 1.0);
            let height = lift * 4.0 * eased * (1.0 - eased);
            let climb = lift * 4.0 * (1.0 - 2.0 * eased);
            transform.set_position(peer.dock + chord * eased + Vector3f::new(0.0, height, 0.0));
            transform.set_rotation(y_onto(chord + Vector3f::new(0.0, climb, 0.0)));
            let size = DOCKED_SCALE * 1.7 + (peer.scale - DOCKED_SCALE * 1.7) * eased;
            let stretch = 0.5 * (std::f32::consts::PI * t).sin() + peer.overshoot * t * t;
            transform.set_scale(Vector3f::new(
                size * (1.0 - 0.45 * stretch.min(1.5)),
                size * (1.0 + stretch),
                size * (1.0 - 0.45 * stretch.min(1.5)),
            ));
            continue;
        }

        // On the tree. A flyer arrives full size; the star grows in place
        let grown = if flies { 1.0 } else { ease_out_at(time, peer.online_at, 0.25) };
        // Lands stretched along its length, then settles back: squash and stretch
        let stretch = peer.overshoot * (1.0 - smooth_at(time, peer.online_at + 0.2, 0.45)) * grown;
        // Breathes once settled; swells as the star's reply passes
        let breath = 1.0
            + 0.04 * smooth_at(time, peer.online_at + 0.6, 1.0) * (1.3 * time + peer.phase).sin();
        let swell = 1.0 + 0.45 * pulse(time, peer.pulse_at);
        let twinkle = if flies { 1.0 + peer.twinkle * twinkle(time - peer.online_at - 1.0, peer.phase) } else { 1.0 };
        let size = peer.scale * grown * breath * swell * twinkle;
        transform.set_position(peer.target);
        transform.set_scale(Vector3f::new(
            size * (1.0 - 0.45 * stretch),
            size * (1.0 + stretch),
            size * (1.0 - 0.45 * stretch),
        ));
        // Turns from its arrival heading to its resting pose as it settles
        let rest = peer.rotation + Vector3f::new(0.0, peer.spin * time, 0.0);
        let rotation = if flies {
            let arrival = y_onto(chord - Vector3f::new(0.0, lift * 4.0, 0.0));
            arrival + (rest - arrival) * smooth_at(time, peer.online_at, 0.35)
        } else {
            rest
        };
        transform.set_rotation(rotation);
    }
    Ok(())
}

/// How much a peer swells when it twinkles.
const TWINKLE: f32 = 0.35;

/// A fairy light's twinkle, `since` seconds after the peer settled: a 1 s swell once every 4–9 s,
/// period and phase its own.
pub(crate) fn twinkle(since: f32, phase: f32) -> f32 {
    if since < 0.0 {
        return 0.0;
    }
    let period = 4.0 + 5.0 * hash01(phase * 13.1 + 0.7);
    let local = (since + period * hash01(phase * 7.3 + 0.2)).rem_euclid(period);
    if local < 1.0 {
        (std::f32::consts::PI * local).sin().powi(2)
    } else {
        0.0
    }
}

fn links_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    let camera = camera_position(engine)?;
    for (_, transform, link) in engine.iterate_two_components_mut::<TransformComponent, Link>()? {
        // Anticipation: a bead gathers at the parent before the link leaves
        let gather = smooth_at(time, link.online_at - ANTICIPATION, ANTICIPATION)
            * (1.0 - smooth_at(time, link.online_at, ANTICIPATION));
        // Eased in and out over a duration set by the link's length: constant handshake speed
        let travelled = smooth_at(time, link.online_at, link.duration);
        let chord = link.to - link.from;
        let length = chord.length() * travelled;
        let distance = (link.from + chord * 0.5 - camera).length();
        let base = LINK_THICKNESS * (distance / LINK_TRUE_WIDTH_DISTANCE).max(1.0);
        let thickness = base * (1.0 + 1.2 * pulse(time, link.pulse_at)) + base * 2.5 * gather;
        let shown = travelled > 0.0 || gather > 0.0;
        transform.set_position(link.from + chord.normalize_or_zero() * (length * 0.5));
        transform.set_scale(if shown {
            Vector3f::new(thickness, (length + thickness) / LINK_MESH_HEIGHT, thickness)
        } else {
            Vector3f::ZERO
        });
    }
    Ok(())
}

/// Packets ride their link on a low arc, growing in and shrinking out.
fn packets_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    for (_, transform, packet) in engine.iterate_two_components_mut::<TransformComponent, Packet>()? {
        let t = (time - packet.online_at) / packet.duration;
        if !(0.0..=1.0).contains(&t) {
            transform.set_scale(Vector3f::ZERO);
            continue;
        }
        let eased = smooth_at(t, 0.0, 1.0);
        let chord = packet.to - packet.from;
        let lift = 0.12 * chord.length() * 4.0 * eased * (1.0 - eased);
        transform.set_position(packet.from + chord * eased + Vector3f::new(0.0, lift, 0.0));
        transform.set_rotation(y_onto(chord));
        transform.set_scale(Vector3f::splat(PACKET_SCALE * (std::f32::consts::PI * t).sin()));
    }
    Ok(())
}

pub(crate) fn camera_position(engine: &mut Engine) -> Result<Vector3f> {
    let mut position = Vector3f::ZERO;
    for (_, transform, _) in engine.iterate_two_components_mut::<TransformComponent, CameraPath>()? {
        position = transform.position;
    }
    Ok(position)
}

fn lights_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    for (_, light, peer) in engine.iterate_two_components_mut::<LightComponent, PeerLight>()? {
        let on = ease_out_at(time, peer.online_at, 0.6);
        let breath = 1.0 - 0.08 * (0.5 + 0.5 * (0.9 * time + peer.phase).sin());
        light.intensity = peer.intensity * on * breath;
    }
    Ok(())
}

/// Radius and half-angle (degrees) of the lockup's slow orbit around the tree: the camera stays
/// inside the aisle, and the turn shows the tree's depth by parallax.
const LOCKUP_RADIUS: f32 = 13.5;
const LOCKUP_HALF_ANGLE: f32 = 12.0;

/// One shot: (time, camera position, look-at). Low over the floor facing the back row, as in
/// "Racks line" (racks.rs); back with the seed as it flies to the base of the aisle; then up, back and around
/// until the whole tree stands over the racks, orbiting slowly through the lockup.
fn camera_keys(seed_dock: Vector3f) -> [(f32, Vector3f, Vector3f); 10] {
    let orbit = |degrees: f32, height: f32| {
        let angle = degrees.to_radians();
        Vector3f::new(LOCKUP_RADIUS * angle.sin(), height, -LOCKUP_RADIUS * angle.cos())
    };
    let wall = Vector3f::new(0.0, 0.2, BACK_ROW_Z);
    let base = Vector3f::new(0.0, 0.2, 0.0);
    [
        (0.0, Vector3f::new(0.35, -0.1, 0.3), wall),
        (3.0, Vector3f::new(0.3, -0.1, 0.9), (wall + seed_dock) * 0.5),
        (4.0, Vector3f::new(0.3, -0.1, 0.6), seed_dock),
        (5.4, Vector3f::new(0.5, -0.1, -3.4), base),
        (6.6, Vector3f::new(0.6, 0.15, -4.6), Vector3f::new(0.0, 0.4, 0.0)),
        (8.5, Vector3f::new(0.8, 0.8, -5.6), Vector3f::new(0.0, 1.2, 0.0)),
        (13.0, Vector3f::new(2.6, 2.0, -9.7), Vector3f::new(0.0, 3.0, 0.0)),
        (STAR_AT + 1.0, orbit(LOCKUP_HALF_ANGLE, 2.0), Vector3f::new(0.0, 4.2, 0.0)),
        ((STAR_AT + 1.0 + 24.0) * 0.5, orbit(0.0, 2.05), Vector3f::new(0.0, 4.25, 0.0)),
        (24.0, orbit(-LOCKUP_HALF_ANGLE, 2.1), Vector3f::new(0.0, 4.3, 0.0)),
    ]
}

/// Cubic Hermite through `keys` at `time`, tangents from the neighbouring keys (time-scaled), so
/// the camera never stops at a key, except the last: it eases into that one and holds.
fn spline(keys: &[(f32, Vector3f)], time: f32) -> Vector3f {
    let last = keys.len() - 1;
    if time <= keys[0].0 {
        return keys[0].1;
    }
    if time >= keys[last].0 {
        return keys[last].1;
    }
    let i = keys.iter().rposition(|key| key.0 <= time).unwrap_or(0).min(last - 1);
    let (t0, p0) = keys[i];
    let (t1, p1) = keys[i + 1];
    let tangent = |k: usize| {
        if k == last {
            return Vector3f::ZERO;
        }
        let (a, b) = (k.saturating_sub(1), k + 1);
        (keys[b].1 - keys[a].1) / (keys[b].0 - keys[a].0).max(1e-3)
    };
    let dt = t1 - t0;
    let s = (time - t0) / dt;
    let (s2, s3) = (s * s, s * s * s);
    p0 * (2.0 * s3 - 3.0 * s2 + 1.0)
        + tangent(i) * (dt * (s3 - 2.0 * s2 + s))
        + p1 * (-2.0 * s3 + 3.0 * s2)
        + tangent(i + 1) * (dt * (s3 - s2))
}

/// The look over time: sharp like "Racks line" while the room and the spread are the subject;
/// from the gateway a shallower focus on the tree's near side (its back softens). The room warms
/// from the gateway to the lockup; with the garlands lit, the glow eases off so the room stays
/// crisp.
fn grade(render_state: &mut RenderStateComponent, time: f32, focus: f32) {
    render_state.lens.grade_mix = GRADE_MIX * smooth_at(time, WARM_FROM, WARM_SPAN);
    let lockup = smooth_at(time, STAR_AT - 1.0, 3.0);
    let dof = &mut render_state.depth_of_field;
    dof.focus_distance = focus - 0.8 * lockup;
    dof.focus_scale = 2.0 + 12.0 * lockup;
    dof.near_blur = 0.1 * lockup;
    render_state.bloom.strength = 0.18 - 0.04 * lockup;
}

fn camera_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    let mut focus = 10.0;
    for (_, transform, path) in engine.iterate_two_components_mut::<TransformComponent, CameraPath>()? {
        let keys = camera_keys(path.seed_dock);
        let positions: Vec<(f32, Vector3f)> = keys.iter().map(|k| (k.0, k.1)).collect();
        let targets: Vec<(f32, Vector3f)> = keys.iter().map(|k| (k.0, k.2)).collect();
        let position = spline(&positions, time);
        let look_at = spline(&targets, time);
        transform.set_position(position);
        transform.look_at(look_at);
        focus = (look_at - position).length();
    }
    grade(engine.get_global_component_mut::<RenderStateComponent>()?, time, focus);
    Ok(())
}

/// falling_pills_fx's post chain, set for a dark room lit only by its LEDs and the star.
fn setup_render_state(engine: &mut Engine) -> Result<()> {
    let render_state = engine.get_global_component_mut::<RenderStateComponent>()?;
    render_state.pass_chain = PassChain::PostFx;
    // No environment: reflections that miss stay dark instead of the engine's grey default
    render_state.environment = None;
    render_state.ibl_intensity = 0.0;
    render_state.background = None;
    render_state.background_color = NIGHT;
    render_state.fog_color = NIGHT;
    render_state.fog_density = 0.045;
    // The room is unlit: the LEDs and the star are its light
    render_state.lights = [
        // A faint fill from behind the camera, so the racks show as shapes against the dark
        DirectionalLight {
            direction: [0.2, -0.45, 0.87],
            color: [0.6, 0.72, 1.0],
            intensity: 0.12,
        },
        DirectionalLight {
            direction: [0.0, -1.0, 0.0],
            color: [0.0; 3],
            intensity: 0.0,
        },
        DirectionalLight {
            direction: [0.0, 1.0, 0.0],
            color: [0.0; 3],
            intensity: 0.0,
        },
    ];
    render_state.ssr.enabled = true;
    render_state.ssr.thickness = 0.15;
    render_state.ssr.edge_fade = 0.08;
    // Half-strength on the floor: the glows' highlights draw the streaks, the mirror image stays faint
    render_state.ssr.roughness_fade = (0.15, 0.45);
    render_state.tonemap = Tonemap::lottes();
    render_state.motion_blur = 0.0;
    render_state.bloom = Bloom {
        strength: 0.18,
        radius: 0.006,
    };
    render_state.depth_of_field = DepthOfField {
        focus_distance: 10.0,
        // "Racks line" is sharp: only the nearest LEDs and the far wall soften
        focus_scale: 2.0,
        near_blur: 0.0,
        near_cut: 0.6,
        anamorphic_squeeze: 1.0,
    };
    render_state.lens = Lens {
        chromatic_aberration: 0.0015,
        vignette: 0.75,
        grain_strength: 0.004,
        // Warm grade, mixed in by `grade()` as the room warms. The ramp starts at 0 so black stays
        // black
        grade_gamma: [0.8, 1.2, 1.8],
        grade_edge0: 0.0,
        grade_edge1: 1.0,
        grade_mix: 0.0,
        ..Lens::default()
    };
    Ok(())
}
