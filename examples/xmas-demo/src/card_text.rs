//! The card's words: a `wg show`-style status top left while the network grows, then the greeting.
//! egui callbacks get no `&mut Engine`, so `clock_system` hands them the time through `CLOCK`.

use pill_engine::game::*;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::network::{hash01, online_count, smooth_at, HANDSHAKE, PEER_COUNT, START, STAR_AT};

static CLOCK: AtomicU32 = AtomicU32::new(0);

/// The greeting fades in once the gifts start landing (the reply reaches the tree's base at 18.7 s).
const GREETING_AT: f32 = STAR_AT + HANDSHAKE + 2.7;

/// Enrollment and service start as in Defguard's CLI client docs; URL and token masked.
const ENROLL: &str = "$ dg enroll -u https://•••••••• -t ••••••••";
const START_SERVICE: &str = "$ systemctl start dg";
/// Seconds per typed character.
const TYPE_INTERVAL: f32 = 0.045;

pub(crate) fn clock_system(engine: &mut Engine) -> Result<()> {
    let time = crate::network::clock(engine)?;
    CLOCK.store(time.to_bits(), Ordering::Relaxed);
    Ok(())
}

pub(crate) fn register(engine: &mut Engine) -> Result<()> {
    let egui = engine.get_global_component_mut::<EguiComponent>()?;
    egui.show_engine_windows = false;
    egui.register_ui("handshake.card", |ctx| {
        let time = f32::from_bits(CLOCK.load(Ordering::Relaxed));
        status(ctx, time);
        greeting(ctx, time);
    });
    Ok(())
}

fn status(ctx: &egui::Context, time: f32) {
    let online = online_count(time);
    let star_online = time >= STAR_AT + HANDSHAKE;
    let peers = online + usize::from(star_online);
    let handshake = if star_online { "just now" } else { "(none)" };

    let key = egui::Color32::from_rgb(0x8a, 0x92, 0x9e);
    let value = egui::Color32::from_rgb(0xec, 0xef, 0xf4);
    let row = |ui: &mut egui::Ui, indent: bool, name: &str, text: &str| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            let name = if indent { format!("  {name}: ") } else { format!("{name}: ") };
            ui.add(egui::Label::new(egui::RichText::new(name).monospace().size(12.0).color(key)).extend());
            ui.add(egui::Label::new(egui::RichText::new(text).monospace().size(12.0).color(value)).extend());
        });
    };

    // The commands, typed out before the first peer comes online (`START`)
    let typed = |text: &str, at: f32| -> String {
        let shown = key_times(text).iter().filter(|&&key| at + key <= time).count();
        text.chars().take(shown).collect()
    };
    let enroll_at = 0.8;
    let start_at = enroll_at + key_times(ENROLL).last().copied().unwrap_or(0.0) + 0.6;
    let cursor_on = (time * 2.0).fract() < 0.5;
    let command = |ui: &mut egui::Ui, text: &str, at: f32, typing: bool| {
        let mut line = typed(text, at);
        if typing && cursor_on {
            line.push('_');
        }
        ui.add(egui::Label::new(egui::RichText::new(line).monospace().size(12.0).color(value)).extend());
    };

    egui::Area::new(egui::Id::new("handshake.status"))
        .fixed_pos(egui::pos2(36.0, 30.0))
        .interactable(false)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            command(ui, ENROLL, enroll_at, time < start_at);
            if time >= start_at {
                command(ui, START_SERVICE, start_at, time < START);
            }
            if time < START {
                return;
            }
            ui.add_space(10.0);
            row(ui, false, "interface", "defguard");
            row(ui, true, "peers", &format!("{peers}/{}", PEER_COUNT + 1));
            row(ui, true, "latest handshake", handshake);
        });
}

/// When each character of `text` is typed, from the first keystroke: an uneven human rhythm (±30%
/// per key) with a pause before each flag.
fn key_times(text: &str) -> Vec<f32> {
    let characters: Vec<char> = text.chars().collect();
    let mut clock = 0.0;
    characters
        .iter()
        .enumerate()
        .map(|(index, &character)| {
            let jitter = hash01(index as f32 * 12.9898 + 7.0);
            clock += TYPE_INTERVAL * (0.7 + 0.6 * jitter);
            if character == '-' && index > 0 && characters[index - 1] == ' ' {
                clock += 0.25;
            }
            clock
        })
        .collect()
}

fn greeting(ctx: &egui::Context, time: f32) {
    let alpha = smooth_at(time, GREETING_AT, 2.5);
    if alpha <= 0.0 {
        return;
    }
    let fade = |rgb: [u8; 3], strength: f32| {
        egui::Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], (alpha * strength * 255.0) as u8)
    };
    egui::Area::new(egui::Id::new("handshake.greeting"))
        .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(36.0, -40.0))
        .interactable(false)
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.label(
                    egui::RichText::new("Merry Christmas")
                        .size(30.0)
                        .color(fade([0xec, 0xef, 0xf4], 1.0)),
                );
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new("from pills")
                        .size(13.0)
                        .color(fade([0x8a, 0x92, 0x9e], 0.9)),
                );
            });
        });
    egui::Area::new(egui::Id::new("handshake.source"))
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-28.0, -22.0))
        .interactable(false)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new("open source · examples/xmas-demo")
                    .monospace()
                    .size(10.0)
                    .color(fade([0x8a, 0x92, 0x9e], 0.7)),
            );
        });
}
