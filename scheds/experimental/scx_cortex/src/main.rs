// SPDX-License-Identifier: GPL-2.0
//
// Copyright (c) 2026 Arsenova <arsenova@a7snv.com>
//
// This software may be used and distributed according to the terms of the
// GNU General Public License version 2.

mod bpf_skel;
pub use bpf_skel::*;
pub mod bpf_intf;
pub use bpf_intf::*;

mod stats;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use clap::Parser;
use clap::ValueEnum;
use crossbeam::channel::RecvTimeoutError;
use libbpf_rs::MapCore;
use libbpf_rs::OpenObject;
use log::{debug, info, warn};
use scx_stats::prelude::*;
use scx_utils::Cpumask;
use scx_utils::NR_CPU_IDS;
use scx_utils::Topology;
use scx_utils::UserExitInfo;
use scx_utils::build_id;
use scx_utils::compat;
use scx_utils::libbpf_clap_opts::LibbpfOpts;
use scx_utils::scx_ops_attach;
use scx_utils::scx_ops_load;
use scx_utils::scx_ops_open;
use scx_utils::try_set_rlimit_infinity;
use scx_utils::uei_exited;
use scx_utils::uei_report;
use stats::Metrics;

const SCHEDULER_NAME: &str = "scx_cortex";

/// A weight file: this magic, the format version, NN_IN and NN_HID, then the model.
const MODEL_MAGIC: &[u8; 4] = b"CTXW";
const MODEL_VERSION: u32 = 1;

/// How much slower than the fastest CPU a CPU may be and still count as fast, in percent.
const FAST_TOLERANCE_PCT: u64 = 5;

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Mode {
    /// Act on the network's predictions and keep learning.
    Learn,
    /// Act on the network's predictions, stop learning.
    Frozen,
    /// Act on the exponential average; the network learns alongside, for comparison.
    Ewma,
    /// Act on the exponential average and never run the network.
    Off,
}

/// scx_cortex: deadlines from CPU bursts predicted by a neural network that learns online.
///
/// When a task wakes up, a small fixed-point network running in the BPF program predicts how
/// long it will run before it blocks again. The prediction is the task's request in an
/// EEVDF-style virtual deadline, so tasks that run briefly go first, and it also sets the slice
/// and picks the CPU: tasks predicted to run long prefer the fastest CPUs. When the burst ends,
/// its length is the label the network learns from, inside the kernel.
#[derive(Debug, Parser)]
struct Opts {
    /// Exit debug dump buffer length. 0 indicates default.
    #[clap(long, default_value = "0")]
    exit_dump_len: u32,

    /// Longest time slice, in microseconds.
    #[clap(short = 's', long, default_value = "5000")]
    slice_max_us: u64,

    /// Shortest time slice, in microseconds.
    #[clap(short = 'm', long, default_value = "200")]
    slice_min_us: u64,

    /// Most virtual time a waking task may be behind the furthest-ahead running task, in
    /// microseconds: the sleeper credit.
    #[clap(short = 'l', long, default_value = "20000")]
    lag_us: u64,

    /// Do not let a task whose cache is warm on a CPU run there ahead of a CPU hog that ran
    /// elsewhere, due up to a slice earlier.
    #[clap(long)]
    no_affinity: bool,

    /// Tasks predicted to run at least this many microseconds between sleeps prefer the fast
    /// CPUs, on machines with faster and slower CPUs.
    #[clap(long, default_value = "1000")]
    fast_min_us: u64,

    /// The fast CPUs, as a CPU list, instead of the fastest ones by capacity and maximum
    /// frequency; "none" treats all CPUs alike.
    #[clap(long)]
    fast_cpus: Option<String>,

    /// A synchronous wakeup where the waker and the wakee are both predicted to run at most this
    /// many microseconds queues the wakee on the waker's CPU, to run when the waker sleeps. 0
    /// disables.
    #[clap(long, default_value = "100")]
    handoff_us: u64,

    /// A forked task starts owing this many microseconds of nice-0 CPU time, as CFS's
    /// START_DEBIT: more leaves CPU hogs more CPU time next to a fork storm, but makes a tool
    /// that doesn't finish the first time it runs wait longer.
    #[clap(long, default_value = "1000")]
    fork_debit_us: u64,

    /// Do not let a waking task predicted to be much shorter preempt a running one.
    #[clap(long)]
    no_preempt: bool,

    /// What the scheduler acts on and whether the network runs and learns. "learn" turns the
    /// network on.
    #[clap(short = 'M', long, value_enum, default_value = "off")]
    mode: Mode,

    /// Learning rate: 2^-N per sample.
    #[clap(long, default_value = "8")]
    lr_shift: u32,

    /// The network does not learn from a burst it predicted within this factor (the dead zone),
    /// except from 1 in 16 of them. 1 learns from all.
    #[clap(long, default_value = "1.41")]
    dead_zone: f64,

    /// Run the network at every wakeup, also for tasks the exponential average has lately
    /// predicted at least as well.
    #[clap(long)]
    no_skip: bool,

    /// Don't raise the weight of tasks that sleep more than they run, which
    /// lets them run as soon as they wake (they still get no more CPU time
    /// than they use).
    #[clap(long)]
    no_boost: bool,

    /// A CPU learns from at most one burst per this many microseconds. 0 learns from all.
    #[clap(short = 'g', long, default_value = "10")]
    train_gap_us: u64,

    /// Load the network's weights from this file at start, and save them to it every minute
    /// and at exit.
    #[clap(short = 'w', long)]
    weights: Option<PathBuf>,

    /// Enable stats monitoring with the specified interval.
    #[clap(long)]
    stats: Option<f64>,

    /// Run in stats monitoring mode with the specified interval. Scheduler is not launched.
    #[clap(long)]
    monitor: Option<f64>,

    /// Enable verbose output, including libbpf details, sampled bursts and what the network
    /// bases its predictions on.
    #[clap(short = 'v', long, action = clap::ArgAction::SetTrue)]
    verbose: bool,

    /// Print scheduler version and exit.
    #[clap(short = 'V', long, action = clap::ArgAction::SetTrue)]
    version: bool,

    /// Show descriptions for statistics.
    #[clap(long)]
    help_stats: bool,

    #[clap(flatten, next_help_heading = "Libbpf Options")]
    pub libbpf: LibbpfOpts,
}

/// The network's weights as raw bytes, the layout of struct nn_model.
type Model = Vec<u8>;

fn model_bytes(m: &types::nn_model) -> Model {
    let size = std::mem::size_of::<types::nn_model>();
    // SAFETY: nn_model is plain old data; this reads exactly its bytes.
    unsafe { std::slice::from_raw_parts(m as *const _ as *const u8, size) }.to_vec()
}

fn set_model(m: &mut types::nn_model, bytes: &[u8]) -> bool {
    let size = std::mem::size_of::<types::nn_model>();
    if bytes.len() != size {
        return false;
    }
    // SAFETY: nn_model is plain old data of exactly `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), m as *mut _ as *mut u8, size) };
    true
}

fn header() -> Vec<u8> {
    let mut h = MODEL_MAGIC.to_vec();
    for v in [MODEL_VERSION, nn_shape_NN_SHAPE_IN, nn_shape_NN_SHAPE_HID] {
        h.extend_from_slice(&v.to_ne_bytes());
    }
    h
}

fn load_weights(path: &Path) -> Result<Option<Model>> {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let h = header();
    if !data.starts_with(&h) || data.len() != h.len() + std::mem::size_of::<types::nn_model>() {
        warn!(
            "{} is not a weight file of this network, starting from scratch",
            path.display()
        );
        return Ok(None);
    }
    Ok(Some(data[h.len()..].to_vec()))
}

fn save_weights(path: &Path, model: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let mut data = header();
    data.extend_from_slice(model);
    std::fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

const FEATURES: [&str; nn_shape_NN_SHAPE_IN as usize] = [
    "bias",
    "last",
    "prev",
    "ewma",
    "slow",
    "sleep",
    "sleep-dev",
    "weight",
    "sync",
    "waker",
    "wakes",
    "fresh",
];

/// How much each input moves the output: |w0| plus |w2| . |w1| through the hidden layer.
fn importance(m: &types::nn_model) -> String {
    let mut imp = [0f64; nn_shape_NN_SHAPE_IN as usize];
    for (i, v) in imp.iter_mut().enumerate() {
        *v = (m.w0[i] as f64).abs();
        for j in 0..nn_shape_NN_SHAPE_HID as usize {
            *v += (m.w2[j] as f64).abs() * (m.w1[j][i] as f64).abs() / (1 << 24) as f64;
        }
    }
    let total: f64 = imp.iter().sum::<f64>().max(1.0);
    FEATURES
        .iter()
        .zip(imp.iter())
        .map(|(n, v)| format!("{n} {:.1}%", v * 100.0 / total))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The fast CPUs: those within FAST_TOLERANCE_PCT of the fastest by capacity times maximum
/// frequency. None if all are alike.
fn fast_cpus(topo: &Topology, spec: Option<&str>) -> Result<Option<Vec<usize>>> {
    match spec {
        Some("none") => return Ok(None),
        Some(list) => {
            let mask = Cpumask::from_cpulist(list).context("parsing --fast-cpus")?;
            let cpus: Vec<usize> = mask.iter().collect();
            if cpus.is_empty() {
                bail!("--fast-cpus names no CPU");
            }
            return Ok(Some(cpus));
        }
        None => {}
    }
    let perf: BTreeMap<usize, u64> = topo
        .all_cpus
        .iter()
        .map(|(&id, cpu)| (id, cpu.cpu_capacity as u64 * cpu.max_freq.max(1) as u64))
        .collect();
    let top = perf.values().copied().max().unwrap_or(0);
    let fast: Vec<usize> = perf
        .iter()
        .filter(|&(_, &p)| p * 100 >= top * (100 - FAST_TOLERANCE_PCT))
        .map(|(&id, _)| id)
        .collect();
    Ok((fast.len() < perf.len()).then_some(fast))
}

/// The z (Q16) of an error factor: log2(factor) / 4.
fn factor_z(f: f64) -> i32 {
    (f.max(1.0).log2() / 4.0 * 65536.0) as i32
}

struct Scheduler<'a> {
    skel: BpfSkel<'a>,
    struct_ops: Option<libbpf_rs::Link>,
    stats_server: StatsServer<(), Metrics>,
    weights: Option<PathBuf>,
    verbose: bool,
    started: Instant,
    sample_seq: u64,
}

impl<'a> Scheduler<'a> {
    fn init(
        opts: &'a Opts,
        open_object: &'a mut MaybeUninit<OpenObject>,
        model: Option<&Model>,
    ) -> Result<Self> {
        try_set_rlimit_infinity();

        let topo = Topology::new().context("reading the CPU topology")?;
        let nr_cpus = *NR_CPU_IDS;
        if nr_cpus > consts_MAX_CPUS as usize {
            bail!(
                "{} CPUs, at most {} are supported",
                nr_cpus,
                consts_MAX_CPUS
            );
        }

        info!(
            "{} {} {}",
            SCHEDULER_NAME,
            build_id::full_version(env!("CARGO_PKG_VERSION")),
            if topo.smt_enabled {
                "SMT on"
            } else {
                "SMT off"
            }
        );

        let mut skel_builder = BpfSkelBuilder::default();
        skel_builder.obj_builder.debug(opts.verbose);
        let open_opts = opts.libbpf.clone().into_bpf_open_opts();
        let mut skel = scx_ops_open!(skel_builder, open_object, cortex_ops, open_opts)?;

        skel.struct_ops.cortex_ops_mut().exit_dump_len = opts.exit_dump_len;
        skel.struct_ops.cortex_ops_mut().flags =
            *compat::SCX_OPS_ENQ_LAST | *compat::SCX_OPS_ENQ_EXITING;

        // LLC ids from the topology, renumbered from 0.
        let mut llc_ids: BTreeMap<usize, u32> = BTreeMap::new();
        for cpu in topo.all_cpus.values() {
            let next = llc_ids.len() as u32;
            llc_ids.entry(cpu.llc_id).or_insert(next);
        }
        if llc_ids.len() > consts_MAX_LLCS as usize {
            bail!(
                "{} LLCs, at most {} are supported",
                llc_ids.len(),
                consts_MAX_LLCS
            );
        }
        let fast = fast_cpus(&topo, opts.fast_cpus.as_deref())?;

        let rodata = skel.maps.rodata_data.as_mut().unwrap();
        rodata.slice_max_ns = opts.slice_max_us * 1000;
        rodata.slice_min_ns = opts.slice_min_us.min(opts.slice_max_us) * 1000;
        rodata.lag_ns = opts.lag_us * 1000;
        rodata.no_affinity = opts.no_affinity;
        rodata.fast_min_ns = opts.fast_min_us * 1000;
        rodata.handoff_ns = opts.handoff_us * 1000;
        rodata.fork_debit_ns = opts.fork_debit_us * 1000;
        rodata.train_gap_ns = opts.train_gap_us * 1000;
        rodata.train_margin = factor_z(opts.dead_zone);
        rodata.lr_shift = opts.lr_shift.clamp(1, 24);
        rodata.mode = match opts.mode {
            Mode::Learn => cortex_mode_MODE_LEARN,
            Mode::Frozen => cortex_mode_MODE_FROZEN,
            Mode::Ewma => cortex_mode_MODE_EWMA,
            Mode::Off => cortex_mode_MODE_OFF,
        };
        rodata.no_preempt = opts.no_preempt;
        rodata.skip_easy = !opts.no_skip;
        rodata.boost = !opts.no_boost;
        rodata.nr_llcs = llc_ids.len() as u32;
        for (&id, cpu) in topo.all_cpus.iter() {
            rodata.cpu_llc[id] = llc_ids[&cpu.llc_id];
        }
        if let Some(fast) = &fast {
            rodata.have_fast = true;
            for &cpu in fast {
                if cpu < consts_MAX_CPUS as usize {
                    rodata.cpu_fast[cpu] = 1;
                }
            }
        }
        info!(
            "{} LLC queue(s), fast CPUs: {}",
            llc_ids.len(),
            match &fast {
                Some(f) => format!("{f:?}"),
                None => "all alike".into(),
            }
        );

        if let Some(bytes) = model {
            let bss = skel.maps.bss_data.as_mut().unwrap();
            if set_model(&mut bss.model, bytes) {
                info!("starting from the learned weights");
            }
        }

        let mut skel = scx_ops_load!(skel, cortex_ops, uei)?;
        let struct_ops = Some(scx_ops_attach!(skel, cortex_ops)?);
        let stats_server = StatsServer::new(stats::server_data()).launch()?;

        info!("{} attached", SCHEDULER_NAME);

        Ok(Self {
            skel,
            struct_ops,
            stats_server,
            weights: opts.weights.clone(),
            verbose: opts.verbose,
            started: Instant::now(),
            sample_seq: 0,
        })
    }

    fn model(&self) -> Model {
        model_bytes(&self.skel.maps.bss_data.as_ref().unwrap().model)
    }

    fn get_metrics(&self) -> Metrics {
        let mut m = Metrics {
            elapsed_ms: self.started.elapsed().as_millis() as u64,
            ..Default::default()
        };
        let key = 0_u32.to_ne_bytes();
        if let Ok(Some(values)) = self
            .skel
            .maps
            .stats
            .lookup_percpu(&key, libbpf_rs::MapFlags::ANY)
        {
            for value in values {
                if value.len() < std::mem::size_of::<cortex_stats>() {
                    continue;
                }
                // SAFETY: the value holds a struct cortex_stats.
                let s: cortex_stats =
                    unsafe { std::ptr::read_unaligned(value.as_ptr() as *const cortex_stats) };
                m.nr_burst += s.nr_burst;
                m.nr_infer += s.nr_infer;
                m.nr_learn += s.nr_learn;
                m.nr_easy += s.nr_easy;
                m.nr_busy += s.nr_busy;
                m.nr_update += s.nr_update;
                m.nr_pick_nn += s.nr_pick_nn;
                m.err_nn += s.err_nn;
                m.err_ewma += s.err_ewma;
                m.err_pick += s.err_pick;
                m.nr_direct += s.nr_direct;
                m.nr_fast += s.nr_fast;
                m.nr_queued += s.nr_queued;
                m.nr_affine += s.nr_affine;
                m.nr_steal += s.nr_steal;
                m.nr_preempt += s.nr_preempt;
                m.nr_keep += s.nr_keep;
                m.nr_promote += s.nr_promote;
                m.nr_chunk += s.nr_chunk;
                m.nr_kthread += s.nr_kthread;
                m.nr_handoff += s.nr_handoff;
            }
        }
        m
    }

    /// Print the bursts sampled since the last call.
    fn print_samples(&mut self) {
        let bss = self.skel.maps.bss_data.as_ref().unwrap();
        let mut latest: Vec<&types::cortex_sample> = bss
            .samples
            .iter()
            .filter(|s| s.seq > self.sample_seq)
            .collect();
        latest.sort_by_key(|s| s.seq);
        for s in latest.iter().rev().take(4).rev() {
            let comm: String = s
                .comm
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as u8 as char)
                .collect();
            info!(
                "  {}[{}] actual {:.1}us nn {:.1}us{} ewma {:.1}us{}",
                comm,
                s.pid,
                s.actual_ns as f64 / 1e3,
                s.nn_ns as f64 / 1e3,
                if s.used_nn != 0 { "*" } else { "" },
                s.ewma_ns as f64 / 1e3,
                if s.used_nn != 0 { "" } else { "*" },
            );
        }
        if let Some(s) = latest.last() {
            self.sample_seq = s.seq;
        }
    }

    fn save(&self) {
        if let Some(path) = &self.weights
            && let Err(e) = save_weights(path, &self.model())
        {
            warn!("saving the weights: {e:#}");
        }
    }

    fn exited(&mut self) -> bool {
        uei_exited!(&self.skel, uei)
    }

    fn run(&mut self, shutdown: Arc<AtomicBool>) -> Result<UserExitInfo> {
        let (res_ch, req_ch) = self.stats_server.channels();
        let mut last_save = Instant::now();
        let mut last_info = Instant::now();
        while !shutdown.load(Ordering::Relaxed) && !self.exited() {
            match req_ch.recv_timeout(Duration::from_secs(1)) {
                Ok(()) => res_ch.send(self.get_metrics())?,
                Err(RecvTimeoutError::Timeout) => {}
                Err(e) => Err(e)?,
            }
            if self.verbose {
                self.print_samples();
                if last_info.elapsed() >= Duration::from_secs(30) {
                    info!(
                        "importance: {}",
                        importance(&self.skel.maps.bss_data.as_ref().unwrap().model)
                    );
                    last_info = Instant::now();
                }
            }
            if last_save.elapsed() >= Duration::from_secs(60) {
                self.save();
                last_save = Instant::now();
            }
        }

        let _ = self.struct_ops.take();
        self.save();
        uei_report!(&self.skel, uei)
    }
}

impl Drop for Scheduler<'_> {
    fn drop(&mut self) {
        info!("Unregister {SCHEDULER_NAME} scheduler");
    }
}

fn main() -> Result<()> {
    let opts = Opts::parse();

    if opts.version {
        println!(
            "{} {}",
            SCHEDULER_NAME,
            build_id::full_version(env!("CARGO_PKG_VERSION"))
        );
        return Ok(());
    }

    if opts.help_stats {
        stats::server_data().describe_meta(&mut std::io::stdout(), None)?;
        return Ok(());
    }

    let loglevel = simplelog::LevelFilter::Info;
    let mut lcfg = simplelog::ConfigBuilder::new();
    lcfg.set_time_offset_to_local()
        .expect("Failed to set local time offset")
        .set_time_level(simplelog::LevelFilter::Error)
        .set_location_level(simplelog::LevelFilter::Off)
        .set_target_level(simplelog::LevelFilter::Off)
        .set_thread_level(simplelog::LevelFilter::Off);
    simplelog::TermLogger::init(
        loglevel,
        lcfg.build(),
        simplelog::TerminalMode::Stderr,
        simplelog::ColorChoice::Auto,
    )?;

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_clone = shutdown.clone();
    ctrlc::set_handler(move || {
        shutdown_clone.store(true, Ordering::Relaxed);
    })
    .context("Error setting Ctrl-C handler")?;

    if let Some(intv) = opts.monitor.or(opts.stats) {
        let shutdown_copy = shutdown.clone();
        let jh = std::thread::spawn(move || {
            match stats::monitor(Duration::from_secs_f64(intv), shutdown_copy) {
                Ok(_) => debug!("stats monitor thread finished successfully"),
                Err(e) => warn!("stats monitor thread finished because of an error {e}"),
            }
        });
        if opts.monitor.is_some() {
            let _ = jh.join();
            return Ok(());
        }
    }

    // The weights survive a restart (CPU hotplug unloads the scheduler) in memory, and a
    // restart of the loader through --weights.
    let mut model = match &opts.weights {
        Some(path) => load_weights(path)?,
        None => None,
    };
    let mut open_object = MaybeUninit::uninit();
    loop {
        let mut sched = Scheduler::init(&opts, &mut open_object, model.as_ref())?;
        let uei = sched.run(shutdown.clone())?;
        model = Some(sched.model());
        if !uei.should_restart() {
            break;
        }
    }

    Ok(())
}
