mod card_text;
mod decor;
mod gift;
mod glimmer;
mod game;
mod mesh;
mod network;
mod racks;

use pill_engine::game::create_game;

create_game!(crate::game::Game {}, pill_engine::game::PillGame);
