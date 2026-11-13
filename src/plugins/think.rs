use super::pipes::*;
use crate::ml::agent_utils::{Action, GameStateFeatures, RewardPrizes};
use crate::ml::model::FlappyNet;
use crate::ml::multiagent::AMRessource;
use crate::player::LastUpdatedReward;
use crate::player::{
    Bird, BirdJump, Dead, GameSets, HasAction, IndividualScore, PipeBottom, PipeDeath, PipeTop,
    Player, Velocity,
};
use crate::{BeginGame, EndGame, GameMode, GamemodeRessource};
use crate::{ReplacementState, ResetGamemode};
use primes::{PrimeSet, Sieve};

use bevy::camera::primitives::Aabb;
use bevy::prelude::*;
use std::collections::HashMap;
use wasm_bindgen_futures::spawn_local;
pub struct BrainPlugin;
use bevy_egui::{egui, EguiContexts, EguiPlugin, EguiPrimaryContextPass};
use std::cell::Cell;
use std::cell::RefCell;
use std::rc::Rc;

use crate::ml::multiagent::AgentManager;
impl Plugin for BrainPlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            FixedPreUpdate,
            GameSets::AI.run_if(|m: Res<GamemodeRessource>| {
                matches!(m.0, GameMode::Train { .. } | GameMode::Demo { .. })
            }),
        );
        app.configure_sets(
            FixedUpdate,
            GameSets::AI.run_if(|m: Res<GamemodeRessource>| {
                matches!(m.0, GameMode::Train { .. } | GameMode::Demo { .. })
            }),
        );
        app.configure_sets(
            FixedPostUpdate,
            GameSets::AI.run_if(|m: Res<GamemodeRessource>| {
                matches!(m.0, GameMode::Train { .. } | GameMode::Demo { .. })
            }),
        );
        app.configure_sets(
            FixedUpdate,
            GameSets::AI.run_if(|m: Res<GamemodeRessource>| {
                matches!(m.0, GameMode::Train { .. } | GameMode::Demo { .. })
            }),
        );
        app.add_systems(
            FixedPreUpdate,
            (get_action, despawn_deads).chain().in_set(GameSets::AI),
        );
        app.add_systems(FixedFirst, ready_hardware::<ResetGamemode>);

        app.add_systems(
            FixedPostUpdate,
            (
                create_action,
                (run_forwards_and_optims.run_if(
                    no_birds_ml
                        .and_eager(no_switch::<ResetGamemode>)
                        .and_eager(not_setup::<BeginGame>),
                ),)
                    .chain(),
            )
                .chain()
                .in_set(GameSets::AI),
        );

        app.insert_non_send(AMRessource {
            agent_manager: AgentManager::new(),
            replacement: Rc::new(RefCell::new(ReplacementState::Idle)),
        });

        app.add_plugins(EguiPlugin::default())
            .add_systems(EguiPrimaryContextPass, hyper_ui);
    }
}
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub static GAMMA: AtomicU32 = AtomicU32::new(0.85f32.to_bits());
/// Index into the 1-5 per decade table (0 -> 1e-6 ... 6 -> 1e-3)
pub static LR_IDX: AtomicUsize = AtomicUsize::new(6); // 1e-3, your old default

pub fn get_gamma() -> f32 {
    f32::from_bits(GAMMA.load(Ordering::Relaxed))
}
pub fn set_gamma(v: f32) {
    GAMMA.store(v.to_bits(), Ordering::Relaxed);
}

const LR_MAX_IDX: usize = 6;

pub fn lr_from_idx(idx: usize) -> f64 {
    let mantissa = if idx % 2 == 0 { 1 } else { 5 };
    let exp = 5 - idx / 2;
    format!("{mantissa}e-{exp}").parse().unwrap()
}

pub fn get_lr_idx() -> usize {
    LR_IDX.load(Ordering::Relaxed)
}
pub fn set_lr_idx(i: usize) {
    LR_IDX.store(i.min(LR_MAX_IDX), Ordering::Relaxed);
}
pub fn get_lr() -> f64 {
    lr_from_idx(get_lr_idx())
}

fn hyper_ui(mut contexts: EguiContexts) -> Result {
    egui::Window::new("Hyperparameters").show(&contexts.ctx_mut()?.clone(), |ui| {
        let mut g = get_gamma();
        if ui
            .add(
                egui::Slider::new(&mut g, 0.90..=0.99)
                    .step_by(0.01)
                    .fixed_decimals(2)
                    .update_while_editing(false)
                    .text("Gamma: short -> long term goals  "),
            )
            .changed()
        {
            set_gamma(g);
        }

        let mut lr_idx = get_lr_idx();
        if ui
            .add(
                egui::Slider::new(&mut lr_idx, 0..=LR_MAX_IDX)
                    .custom_formatter(|n, _| format!("{:e}", lr_from_idx(n as usize)))
                    .update_while_editing(false)
                    .text("Learning Rate: whisper <- shout the grades "),
            )
            .changed()
        {
            set_lr_idx(lr_idx);
        }
    });
    Ok(())
}
// keep lr_idx in your state, e.g. let mut lr_idx: usize = 4;

fn get_action(
    mut commands: Commands,
    mut birds: Query<(Entity, &Bird, &LastUpdatedReward), Changed<Transform>>,
    mut am_ressource: NonSendMut<AMRessource>,
) {
    let mut all_birds: Vec<_> = birds.iter_mut().collect();
    for (entity, bird, reward) in all_birds.iter_mut() {
        let mut agent = am_ressource.agent_manager.inner[&bird.uid].borrow_mut();

        let Some(action) = agent.consume_action() else {
            return;
        };
        match action {
            Action::DoNothing => {}
            Action::Jump => {
                commands.trigger(BirdJump(*entity));
            }
        }

        agent.record_step(action, reward.0);
        commands.entity(*entity).remove::<LastUpdatedReward>();
    }
}

//Think Bird.  what will you have after 500 years ?
fn create_action(
    mut commands: Commands,
    mut birds: Query<
        (
            Entity,
            &Bird,
            &Transform,
            &Velocity,
            &Aabb,
            Has<Dead>,
            Has<PipeDeath>,
            Ref<IndividualScore>,
            Has<HasAction>,
        ),
        (With<Bird>, Without<Player>, Changed<Transform>),
    >,

    pipe_tops: Query<(&GlobalTransform, &Aabb), With<PipeTop>>,
    pipe_bottoms: Query<(&GlobalTransform, &Aabb), With<PipeBottom>>,
    mut am_ressource: NonSendMut<AMRessource>,
    mut time: ResMut<Time<Virtual>>,
) {
    let mut all_birds: Vec<_> = birds.iter_mut().collect();
    //Za warudo
    if all_birds.is_empty() {
        return;
    }
    time.pause();

    loop {
        let mut acc = 0;
        for (entity, bird, transform, velocity, bird_aabb, dead, pipe_death, score, has_action) in
            all_birds.iter_mut()
        {
            am_ressource.agent_manager.bind_agent(bird.uid, None);
            if !action_ready(bird.uid, &*am_ressource) {
                continue;
            }

            if *has_action {
                acc += 1;
                continue;
            }
            acc += 1;
            commands.entity(*entity).insert(HasAction);

            let calculated_velocity = Vec2::new(PIPE_SPEED, velocity.0).to_angle();
            let bird_x = transform.translation.x;
            let bird_left_edge = bird_x + bird_aabb.half_extents.x;
            let bird_right_edge = bird_x - bird_aabb.half_extents.x; // left edge for filter
            let mut tops_ahead: Vec<_> = pipe_tops
                .iter()
                .filter(|(t, aabb)| t.translation().x + aabb.half_extents.x > bird_right_edge)
                .collect();
            tops_ahead.sort_by(|a, b| {
                a.0.translation()
                    .x
                    .partial_cmp(&b.0.translation().x)
                    .unwrap()
            });
            let mut bots_ahead: Vec<_> = pipe_bottoms
                .iter()
                .filter(|(t, aabb)| t.translation().x + aabb.half_extents.x > bird_right_edge)
                .collect();
            bots_ahead.sort_by(|a, b| {
                a.0.translation()
                    .x
                    .partial_cmp(&b.0.translation().x)
                    .unwrap()
            });

            let nearest_top = extract_pipe(
                tops_ahead.first().map(|x| x),
                PipeKind::PipeTop,
                transform.translation.y,
                bird_left_edge,
            );
            let nearest_bot = extract_pipe(
                bots_ahead.first().map(|x| x),
                PipeKind::PipeBottom,
                transform.translation.y,
                bird_left_edge,
            );

            let state = GameStateFeatures {
                bird_speed: calculated_velocity,
                next_pipe_top_y: nearest_top.edge_y,
                next_pipe_bottom_y: nearest_bot.edge_y,
                remaining_bot_x: nearest_bot.remaining_x,
                remaining_top_x: nearest_top.remaining_x,
            };
            //get an agent , sync it with Bird's pov
            let mut agent = am_ressource.agent_manager.inner[&bird.uid].borrow_mut();

            let mut reward: f32 = 0.0;
            if *pipe_death {
                reward += RewardPrizes::default()
                    .pipe_death
                    .powi(score.0 as i32)
                    .min(-5.);
            }
            if *dead {
                reward += RewardPrizes::default().dying
            }
            let mut sieve = Sieve::new();
            let mut primes: Vec<u64> = sieve.iter().take(10).collect();
            primes.push(1);
            let s = u64::from(score.0);

            if score.is_changed() && !score.is_added() {
                if primes.contains(&s) || s > *primes.last().unwrap() {
                    if agent.prime_score < agent.state.score {
                        agent.prime_score = agent.state.score;
                        //new prime , back it up !
                        agent.prime_backed = false;
                    }
                    if score.0 % 5 == 0 && score.0 % 3 == 0 {
                        agent.save_weights(format!(
                            "flappy_Mk{}-{}.bin",
                            bird.uid, agent.state.score
                        ));
                    }
                }

                reward += RewardPrizes::default().pipe_cleared;
                agent.state.score = score.0;
            }

            let in_zone = {
                let lo = if nearest_bot.exists {
                    state.next_pipe_bottom_y
                } else {
                    -CANVAS_SIZE.y / 2.0 * 0.25
                };
                let hi = if nearest_top.exists {
                    state.next_pipe_top_y
                } else {
                    CANVAS_SIZE.y / 2.0 * 0.25
                };
                (lo..=hi).contains(&transform.translation.y)
            };

            if in_zone {
                reward += RewardPrizes::default().alive;
            }
            agent.set_state(state);
            agent.infer_action();

            commands.entity(*entity).insert(LastUpdatedReward(reward));
        }

        if acc == all_birds.len() {
            for (
                entity,
                bird,
                _transform,
                _velocity,
                _bird_aabb,
                dead,
                pipe_death,
                _score,
                _has_action,
            ) in all_birds.iter_mut()
            {
                commands.entity(*entity).remove::<HasAction>();
                if *pipe_death || *dead {
                    am_ressource.agent_manager.inner[&bird.uid]
                        .borrow_mut()
                        .agent_finish_episode();
                }
            }
            break;
        }
    }
    time.unpause();
}

fn not_setup<E: Message>(mut begin: MessageReader<E>) -> bool {
    if begin.read().count() > 0 {
        return false;
    }
    return true;
}

//this function is end of the line for async works : it hands off major tensor tasks to wgpu worker before resuming them in another micro task loop
pub fn run_forwards_and_optims(
    am_ressource: NonSendMut<AMRessource>,
    gamemode: Res<GamemodeRessource>,
    mut begin: MessageWriter<BeginGame>,
    mut end: MessageWriter<EndGame>,
) {
    match gamemode.0 {
        GameMode::Demo { .. } => {
            end.write(EndGame);
            begin.write(BeginGame);
            return;
        }
        _ => {}
    }

    thread_local! {
        static DONE: Rc<Cell<Option<bool>>> = Rc::new(Cell::new(None));
        // incremented after each successful batch of descent
        static EPOCH: Cell<u32> = const { Cell::new(0) };
    }
    const CULL_EVERY: u32 = 4;
    const TRAIN_EVERY: u32 = 1;

    let done = DONE.with(Rc::clone);
    let done_task = done.clone();

    let replacement = am_ressource.replacement.clone();
    let current_state = am_ressource.replacement.borrow().clone();

    match current_state {
        ReplacementState::Idle => {
            *replacement.borrow_mut() = ReplacementState::Descending;
            EPOCH.with(|e| e.set(e.get() + 1));
            let epoch = EPOCH.with(|e| e.get());
            let train_epoch = epoch > 0 && epoch.is_multiple_of(TRAIN_EVERY);
            let replacement_task = replacement.clone();
            if !train_epoch {
                *replacement_task.borrow_mut() = ReplacementState::Ready;
                return;
            }
            let agents: Vec<_> = am_ressource.agent_manager.inner.values().cloned().collect();

            spawn_local(async move {
                let _n = agents.len() as f32;
                for a in agents.iter() {
                    a.borrow_mut().record_prime();
                    let _loss = a.borrow_mut().update_policy().await;

                    a.borrow_mut().agent_clear_episode();
                }
                let cull_epoch = epoch > 0 && epoch.is_multiple_of(CULL_EVERY);
                if cull_epoch {
                    *replacement_task.borrow_mut() = ReplacementState::Replacing;
                    return;
                }
                *replacement_task.borrow_mut() = ReplacementState::Ready;
            });
        }

        ReplacementState::Descending => {}

        ReplacementState::Replacing => {
            match done_task.get() {
                None => {
                    // worst-half agent key -> snapshot of the best-half agent it copies
                    let mut middle_sources: HashMap<u8, (Option<FlappyNet>, u32)> = HashMap::new();

                    // rank worst -> best (stats are still intact: reset happens below)
                    let mut ranked: Vec<(u8, f32)> = am_ressource
                        .agent_manager
                        .inner
                        .iter()
                        .map(|(k, a)| (*k, a.borrow().stats.total_score))
                        .collect();
                    ranked
                        .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                    // best half (kept), worst half -> clones of the best half
                    let n = ranked.len();
                    let half = n / 2;
                    let top_start = n - half;

                    let keys: Vec<u8> = ranked.iter().map(|(k, _)| *k).collect();
                    let top: Vec<u8> = keys[top_start..].iter().rev().copied().collect(); // best-first
                    let cloned: Vec<u8> = keys[..half].to_vec(); // worst half

                    // worst half <- clones of best half (round-robin)
                    for (i, k) in cloned.iter().enumerate() {
                        let src_key = top[i % top.len()];

                        let src = am_ressource.agent_manager.inner[&src_key]
                            .borrow()
                            .prime
                            .clone();
                        let chal = am_ressource.agent_manager.inner[&src_key]
                            .borrow()
                            .prime_score;

                        middle_sources.insert(*k, (src, chal));
                    }

                    // worst half gets Some(flappynet); the best half gets None
                    for (key, agent) in am_ressource.agent_manager.inner.iter() {
                        let (net, score) = middle_sources.remove(key).unwrap_or((None, 0));
                        agent.borrow_mut().replace_prime(net, score);
                        agent.borrow_mut().reset_score();
                    }

                    done_task.set(Some(true));
                }
                Some(false) => {}
                Some(true) => {
                    let replacement_task = replacement.clone();
                    *replacement_task.borrow_mut() = ReplacementState::Ready;
                    done.set(None);
                }
            }
        }
        ReplacementState::Ready => {
            end.write(EndGame);
            begin.write(BeginGame);
            *replacement.borrow_mut() = ReplacementState::Idle;
        }
    }
}
pub fn no_birds_ml(alive: Query<&Bird>, am_ressource: NonSend<AMRessource>) -> bool {
    if !alive.is_empty() {
        return false;
    }
    let mut no_bird_in_flight = true;

    for (id, _) in am_ressource.agent_manager.inner.iter() {
        // no clone needed now
        if !action_ready(*id, &am_ressource) {
            // or &*am_ressource
            no_bird_in_flight = false;
            break;
        }
    }

    return no_bird_in_flight;
}

pub fn action_ready(id: u8, am_ressource: &AMRessource) -> bool {
    let mut no_actions_in_flight = true;

    match am_ressource.agent_manager.inner[&id].try_borrow() {
        Ok(agent) => {
            let inflight = *agent.action_inflight.borrow();
            if inflight {
                no_actions_in_flight = false;
            }
        }
        Err(_e) => {
            no_actions_in_flight = false;
        }
    }

    return no_actions_in_flight;
}

fn no_switch<E: Message>(mut switch: MessageReader<E>) -> bool {
    if switch.read().count() > 0 {
        return false;
    }
    return true;
}

fn ready_hardware<E: Message>(mut switch: MessageReader<E>, mut commands: Commands) {
    if switch.read().count() == 0 {
        return;
    }

    commands.queue(|world: &mut World| {
        world.remove_non_send::<AMRessource>();
        world.insert_non_send(AMRessource {
            agent_manager: AgentManager::new(),
            replacement: Rc::new(RefCell::new(ReplacementState::Idle)),
        });
    });
}

struct PipeEdgeInfo {
    //conendrum: there might be pipes , but no next pipes : hence exists
    exists: bool,
    edge_y: f32,
    remaining_x: f32,
}

//there's already a generic for this @todo
#[derive(Debug, Clone, Copy)]
enum PipeKind {
    PipeTop,    // gap ceiling = bottom edge of the pipe
    PipeBottom, // gap floor   = top edge of the pipe
}

fn extract_pipe(
    pipe: Option<&(&GlobalTransform, &Aabb)>,
    kind: PipeKind,
    bird_y: f32,
    bird_left_edge: f32,
) -> PipeEdgeInfo {
    match pipe {
        Some((t, aabb)) => {
            let center = t.translation() + Vec3::from(aabb.center);
            let half = Vec3::from(aabb.half_extents) * t.compute_transform().scale;

            let edge_y = match kind {
                PipeKind::PipeTop => center.y - half.y,
                PipeKind::PipeBottom => center.y + half.y,
            };

            PipeEdgeInfo {
                exists: true,
                edge_y: edge_y - bird_y,
                remaining_x: (center.x + half.x) - bird_left_edge,
            }
        }
        None => PipeEdgeInfo {
            exists: false,
            edge_y: match kind {
                PipeKind::PipeTop => CANVAS_SIZE[1] / 2.0, // canvas ceiling
                PipeKind::PipeBottom => -CANVAS_SIZE[1] / 2.0, // canvas floor
            } - bird_y,
            remaining_x: CANVAS_SIZE[0],
        },
    }
}

fn despawn_deads(mut commands: Commands, birds: Query<Entity, Or<(With<Dead>, With<PipeDeath>)>>) {
    for e in birds {
        commands.entity(e).despawn();
    }
}
