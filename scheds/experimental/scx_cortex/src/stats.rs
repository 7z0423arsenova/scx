// SPDX-License-Identifier: GPL-2.0
//
// Copyright (c) 2026 Arsenova <arsenova@a7snv.com>
//
// This software may be used and distributed according to the terms of the
// GNU General Public License version 2.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Result;
use scx_stats::prelude::*;
use scx_stats_derive::Stats;
use scx_stats_derive::stat_doc;
use serde::Deserialize;
use serde::Serialize;

#[stat_doc]
#[derive(Clone, Debug, Default, Serialize, Deserialize, Stats)]
#[stat(top)]
pub struct Metrics {
    #[stat(desc = "Milliseconds covered by these counts")]
    pub elapsed_ms: u64,
    #[stat(desc = "Bursts that ended with a prediction to score")]
    pub nr_burst: u64,
    #[stat(desc = "Bursts the network was run for")]
    pub nr_infer: u64,
    #[stat(desc = "Bursts the network learned from")]
    pub nr_learn: u64,
    #[stat(desc = "Bursts not learned from: the error was inside the dead zone")]
    pub nr_easy: u64,
    #[stat(desc = "Bursts not learned from: the CPU had learned too recently")]
    pub nr_busy: u64,
    #[stat(desc = "Batched weight updates")]
    pub nr_update: u64,
    #[stat(desc = "Predictions acted on that came from the network")]
    pub nr_pick_nn: u64,
    #[stat(desc = "Sum of the network's |log2 error| / 4, Q16")]
    pub err_nn: u64,
    #[stat(desc = "Sum of the exponential average's |log2 error| / 4, Q16")]
    pub err_ewma: u64,
    #[stat(desc = "Sum of the |log2 error| / 4 of the predictions acted on, Q16")]
    pub err_pick: u64,
    #[stat(desc = "Wakeups sent straight to an idle CPU")]
    pub nr_direct: u64,
    #[stat(desc = "Wakeups sent to an idle fast CPU because they run long")]
    pub nr_fast: u64,
    #[stat(desc = "Tasks queued on an LLC queue")]
    pub nr_queued: u64,
    #[stat(desc = "Dispatches that took a cache-warm task over the head of the queue")]
    pub nr_affine: u64,
    #[stat(desc = "Dispatches from another LLC's queue")]
    pub nr_steal: u64,
    #[stat(desc = "Wakeup preemptions")]
    pub nr_preempt: u64,
    #[stat(desc = "Slices refilled because no queued task was due")]
    pub nr_keep: u64,
    #[stat(desc = "Long-running tasks moved up to an idle fast CPU")]
    pub nr_promote: u64,
    #[stat(desc = "Bursts cut at the 33.5ms cap")]
    pub nr_chunk: u64,
    #[stat(desc = "Per-CPU kthread wakeups run next")]
    pub nr_kthread: u64,
    #[stat(desc = "Synchronous wakeups queued on the waker's CPU")]
    pub nr_handoff: u64,
}

/// The mean error factor of a sum of |z| errors over @n bursts: z is log2(ns) / 4.
fn factor(sum: u64, n: u64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let z = sum as f64 / n as f64 / 65536.0;
    (4.0 * z).exp2()
}

fn rate(n: u64, ms: u64) -> String {
    let r = n as f64 * 1000.0 / ms.max(1) as f64;
    if r >= 1e6 {
        format!("{:.1}M", r / 1e6)
    } else if r >= 1e3 {
        format!("{:.1}k", r / 1e3)
    } else {
        format!("{r:.0}")
    }
}

fn pct(n: u64, d: u64) -> f64 {
    if d == 0 {
        0.0
    } else {
        n as f64 * 100.0 / d as f64
    }
}

impl Metrics {
    fn format<W: Write>(&self, w: &mut W) -> Result<()> {
        let ms = self.elapsed_ms;
        let nn = factor(self.err_nn, self.nr_infer);
        let ewma = factor(self.err_ewma, self.nr_burst);
        let used = factor(self.err_pick, self.nr_burst);
        let wakeups = self.nr_direct + self.nr_queued + self.nr_handoff;
        writeln!(
            w,
            "bursts {}/s infer {:.0}% learn {:.0}% easy {:.0}% | err nn x{:.2} ewma x{:.2} used x{:.2} ({:+.0}%) nn-picked {:.0}% upd {}/s",
            rate(self.nr_burst, ms),
            pct(self.nr_infer, self.nr_burst),
            pct(self.nr_learn, self.nr_burst),
            pct(self.nr_easy, self.nr_burst),
            nn,
            ewma,
            used,
            (used.log2() / ewma.log2().max(1e-9) - 1.0) * 100.0,
            pct(self.nr_pick_nn, self.nr_burst),
            rate(self.nr_update, ms),
        )?;
        writeln!(
            w,
            "  direct {:.0}% handoff {:.0}% fast {}/s queued {}/s affine {}/s steal {}/s preempt {}/s keep {}/s promote {}/s chunk {}/s kthread {}/s",
            pct(self.nr_direct, wakeups),
            pct(self.nr_handoff, wakeups),
            rate(self.nr_fast, ms),
            rate(self.nr_queued, ms),
            rate(self.nr_affine, ms),
            rate(self.nr_steal, ms),
            rate(self.nr_preempt, ms),
            rate(self.nr_keep, ms),
            rate(self.nr_promote, ms),
            rate(self.nr_chunk, ms),
            rate(self.nr_kthread, ms),
        )?;
        Ok(())
    }

    pub fn delta(&self, rhs: &Self) -> Self {
        Self {
            elapsed_ms: self.elapsed_ms - rhs.elapsed_ms,
            nr_burst: self.nr_burst - rhs.nr_burst,
            nr_infer: self.nr_infer - rhs.nr_infer,
            nr_learn: self.nr_learn - rhs.nr_learn,
            nr_easy: self.nr_easy - rhs.nr_easy,
            nr_busy: self.nr_busy - rhs.nr_busy,
            nr_update: self.nr_update - rhs.nr_update,
            nr_pick_nn: self.nr_pick_nn - rhs.nr_pick_nn,
            err_nn: self.err_nn - rhs.err_nn,
            err_ewma: self.err_ewma - rhs.err_ewma,
            err_pick: self.err_pick - rhs.err_pick,
            nr_direct: self.nr_direct - rhs.nr_direct,
            nr_fast: self.nr_fast - rhs.nr_fast,
            nr_queued: self.nr_queued - rhs.nr_queued,
            nr_affine: self.nr_affine - rhs.nr_affine,
            nr_steal: self.nr_steal - rhs.nr_steal,
            nr_preempt: self.nr_preempt - rhs.nr_preempt,
            nr_keep: self.nr_keep - rhs.nr_keep,
            nr_promote: self.nr_promote - rhs.nr_promote,
            nr_chunk: self.nr_chunk - rhs.nr_chunk,
            nr_kthread: self.nr_kthread - rhs.nr_kthread,
            nr_handoff: self.nr_handoff - rhs.nr_handoff,
        }
    }
}

pub fn server_data() -> StatsServerData<(), Metrics> {
    let open: Box<dyn StatsOpener<(), Metrics>> = Box::new(move |(req_ch, res_ch)| {
        req_ch.send(())?;
        let mut prev = res_ch.recv()?;

        let read: Box<dyn StatsReader<(), Metrics>> = Box::new(move |_args, (req_ch, res_ch)| {
            req_ch.send(())?;
            let cur = res_ch.recv()?;
            let delta = cur.delta(&prev);
            prev = cur;
            delta.to_json()
        });

        Ok(read)
    });

    StatsServerData::new()
        .add_meta(Metrics::meta())
        .add_ops("top", StatsOps { open, close: None })
}

pub fn monitor(intv: Duration, shutdown: Arc<AtomicBool>) -> Result<()> {
    scx_utils::monitor_stats::<Metrics>(
        &[],
        intv,
        || shutdown.load(Ordering::Relaxed),
        |metrics| metrics.format(&mut std::io::stdout()),
    )
}
