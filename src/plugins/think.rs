use super::pipes::*;
use crate::ml::agent_utils::{Action, GameStateFeatures, RewardPrizes};
use crate::ml::model::FlappyNet;
use crate::ml::multiagent::AMRessource;
use crate::player::LastUpdatedReward;
use crate::player::{
    Bird, BirdJump, Dead, GameSets, IndividualScore, PipeBottom, PipeDeath, PipeTop, Velocity,
};
use crate::ResetGamemode;
use crate::{BeginGame, EndGame, GameMode, GamemodeRessource};
use primes::{PrimeSet, Sieve};

use bevy::camera::primitives::Aabb;
use bevy::prelude::*;
use std::collections::HashMap;
pub struct BrainPlugin;
use bevy_egui::{egui, EguiContexts, EguiPlugin, EguiPrimaryContextPass};
use std::cell::Cell;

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
        app.add_systems(FixedFirst, ready_hardware::<ResetGamemode>);

        app.insert_resource(AMRessource {
            agent_manager: AgentManager::new(),
        });

        app.add_plugins(EguiPlugin::default())
            .add_systems(EguiPrimaryContextPass, hyper_ui);
    }
}

pub async fn infer_actions(world: &mut World) {
    //system condition
    if !matches!(
        world.resource::<GamemodeRessource>().0,
        GameMode::Train { .. } | GameMode::Demo { .. }
    ) {
        return;
    }
    let mut pipe_tops = world.query_filtered::<(&GlobalTransform, &Aabb), With<PipeTop>>();
    let mut pipe_bottoms = world.query_filtered::<(&GlobalTransform, &Aabb), With<PipeBottom>>();

    let mut birds = world.query_filtered::<(
        Entity,
        &Bird,
        &Transform,
        &Velocity,
        &Aabb,
        &IndividualScore,
    ), Changed<Transform>>();

    let all_birds: Vec<_> = birds
        .iter(world)
        .map(|(entity, bird, transform, vel, aabb, _score)| {
            (
                entity,
                bird.uid,
                transform.translation,
                vel.0,
                aabb.half_extents,
            )
        })
        .collect();

    if birds.iter(world).next().is_none() {
        return;
    };

    //fn resource<'a, R>(&'a self) -> &'a R ressource lifetime inherited from world : decouple it
    let Some(mut am) = world.remove_resource::<AMRessource>() else {
        web_sys::console::error_1(&format!("am none").into());

        return; // nothing was removed, nothing to restore
    };

    web_sys::console::error_1(&format!("am ownership").into());
    for (entity, uid, translation, vel, half_extents) in all_birds {
        let calculated_velocity = Vec2::new(PIPE_SPEED, vel).to_angle();
        let bird_x = translation.x;
        let bird_left_edge = bird_x + half_extents.x;
        let bird_right_edge = bird_x - half_extents.x; // left edge for filter
        let mut tops_ahead: Vec<_> = pipe_tops
            .iter(world)
            .filter(|(t, aabb)| t.translation().x + aabb.half_extents.x > bird_right_edge)
            .collect();
        tops_ahead.sort_by(|a, b| {
            a.0.translation()
                .x
                .partial_cmp(&b.0.translation().x)
                .unwrap()
        });
        let mut bots_ahead: Vec<_> = pipe_bottoms
            .iter(world)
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
            translation.y,
            bird_left_edge,
        );
        let nearest_bot = extract_pipe(
            bots_ahead.first().map(|x| x),
            PipeKind::PipeBottom,
            translation.y,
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

        let mut reward: f32 = 0.0;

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
            (lo..=hi).contains(&translation.y)
        };

        if in_zone {
            reward += RewardPrizes::default().alive;
        }
        let agent = am.agent_manager.bind_agent(uid);
        agent.set_state(state);
        agent.infer_action().await;
        let action = agent.pending_action.unwrap();
        match action {
            Action::DoNothing => {}
            Action::Jump => {
                web_sys::console::error_1(&format!("jumped ").into());
                world.trigger(BirdJump(entity));
            }
        }
        web_sys::console::error_1(&format!("reward").into());
        world.entity_mut(entity).insert(LastUpdatedReward(reward));
    }
    world.insert_resource(am);
}
pub async fn action_consumption(world: &mut World) {
    let mut birds_ecs = world.query::<(
        Entity,
        &Bird,
        Ref<IndividualScore>,
        &LastUpdatedReward,
        Has<Dead>,
        Has<PipeDeath>,
    )>();
    if birds_ecs.iter(world).next().is_none() {
        return;
    }
    let Some(mut am) = world.remove_resource::<AMRessource>() else {
        return; // nothing was removed, nothing to restore
    };
    let mut birds_ecs = world.query::<(
        Entity,
        &Bird,
        Ref<IndividualScore>,
        &LastUpdatedReward,
        Has<Dead>,
        Has<PipeDeath>,
    )>();

    let birds: Vec<_> = birds_ecs
        .iter(world)
        .map(
            |(entity, bird, score, reward_ecs, out_of_bound, hit_pipe)| {
                (
                    entity,
                    bird.uid,
                    score.0,
                    score.is_changed() && !score.is_added(),
                    reward_ecs.0,
                    out_of_bound,
                    hit_pipe,
                )
            },
        )
        .collect();

    let bird_len = birds.len();

    let mut dead_birds = 0;

    for (entity, uid, score, score_changed, mut reward_ecs, out_of_bound, hit_pipe) in birds {
        if hit_pipe {
            reward_ecs += RewardPrizes::default()
                .pipe_death
                .powi(score as i32)
                .min(-5.);
        };
        if out_of_bound {
            reward_ecs += RewardPrizes::default().dying
        }
        let agent = am.agent_manager.inner.get_mut(&uid).unwrap();
        let action = agent.pending_action.take().unwrap();

        if score_changed {
            let mut sieve = Sieve::new();
            let mut primes: Vec<u64> = sieve.iter().take(10).collect();
            primes.push(1);
            let s = u64::from(score);
            if primes.contains(&s) || s > *primes.last().unwrap() {
                if agent.prime_score < agent.state.score {
                    agent.prime_score = agent.state.score;
                    //new prime , back it up !
                    agent.prime_backed = false;
                }
                if score % 5 == 0 && score % 3 == 0 {
                    agent.save_weights(format!("flappy_Mk{}-{}.bin", uid, agent.state.score));
                }
            }

            reward_ecs += RewardPrizes::default().pipe_cleared;
            agent.record_step(action, reward_ecs);
            agent.state.score = score;
            world.entity_mut(entity).remove::<LastUpdatedReward>();
        }

        if out_of_bound || hit_pipe {
            agent.agent_finish_episode();
            agent.update_policy().await;
            dead_birds += 1;
        }
    }
    if bird_len == dead_birds {
        am = run_forwards_and_optims(world, am).await;
    }

    world.insert_resource(am);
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

fn not_setup<E: Message>(mut begin: MessageReader<E>) -> bool {
    if begin.read().count() > 0 {
        return false;
    }
    return true;
}

pub async fn run_forwards_and_optims(world: &mut World, mut am: AMRessource) -> AMRessource {
    let gamemode = world.resource::<GamemodeRessource>();
    match gamemode.0 {
        GameMode::Demo { .. } => {
            world.write_message(EndGame);
            world.write_message(BeginGame);
            return am;
        }
        _ => {}
    }

    thread_local! {
        static EPOCH: Cell<u32> = const { Cell::new(0) };
    }
    const CULL_EVERY: u32 = 4;

    EPOCH.with(|e| e.set(e.get() + 1));
    let epoch = EPOCH.with(|e| e.get());

    let cull_epoch = epoch > 0 && epoch.is_multiple_of(CULL_EVERY);
    if cull_epoch {
        // worst-half agent key -> snapshot of the best-half agent it copies
        let mut middle_sources: HashMap<u8, (Option<FlappyNet>, u32)> = HashMap::new();

        // rank worst -> best (stats are still intact: reset happens below)
        let mut ranked: Vec<(u8, f32)> = am
            .agent_manager
            .inner
            .iter()
            .map(|(k, a)| (*k, a.stats.total_score))
            .collect();
        ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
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

            let src = am.agent_manager.inner.get(&src_key).unwrap().prime.clone();
            let chal = am.agent_manager.inner.get(&src_key).unwrap().prime_score;

            middle_sources.insert(*k, (src, chal));
        }

        // worst half gets Some(flappynet); the best half gets None
        for (key, agent) in am.agent_manager.inner.iter_mut() {
            let (net, score) = middle_sources.remove(key).unwrap_or((None, 0));
            agent.replace_prime(net, score);
            agent.reset_score();
        }
    }
    world.write_message(EndGame);
    world.write_message(BeginGame);

    return am;
}
pub fn no_birds_ml(alive: Query<&Bird>) -> bool {
    if !alive.is_empty() {
        return false;
    }
    true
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
        world.remove_resource::<AMRessource>();
        world.insert_resource(AMRessource {
            agent_manager: AgentManager::new(),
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
