/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Copyright (c) 2026 Arsenova <arsenova@a7snv.com>
 *
 * scx_cortex: a scheduler that predicts how long each task will run, with a
 * small neural network that learns online inside the BPF program.
 *
 * When a task wakes up, the network (nn.h) predicts its next CPU burst, the
 * time it will run before it blocks again, from its burst history, how long
 * it slept, who woke it, how often it wakes others and its weight. The
 * prediction is the request size of an EEVDF-style virtual deadline:
 *
 *   req      = max(predicted burst, CPU time used so far in this burst)
 *   deadline = vruntime + req / weight
 *   slice    = clamp(2 * req, slice_min, slice_max)
 *
 * Short tasks get early deadlines and run first; CPU hogs wait, and vruntime
 * keeps long-run shares fair. A burst that outlives its prediction only gets
 * a later deadline and a longer slice, so a wrong prediction costs at most
 * what the burst has already shown, and claiming to be short doesn't pay.
 *
 * The clock is EEVDF's: each LLC keeps the weighted average vruntime V of
 * its runnable tasks, only a task with vruntime <= V (an eligible one) may
 * take a CPU from another, and a task keeps its lag V - vruntime, bounded,
 * across a sleep. In a
 * model of these rules on one CPU, whatever the network predicts, no task's
 * lag leaves a bound set by the slice and the sleeper lag, for any choice
 * among the eligible tasks: a wrong prediction can reorder tasks but not
 * starve one. The code departs from the model where it places a task without
 * the queue (per-CPU kthreads, and handoffs and sync wakeups while no one
 * waits or to an eligible task), where no queued task is eligible (it then
 * runs the one with the least vruntime), and in sharing one V among an LLC's
 * CPUs.
 *
 * When the burst ends, its length is the training label. The network is
 * trained only on the bursts it got wrong by more than a margin (a dead zone,
 * as in set-membership adaptive filters and perceptron branch predictors),
 * which keeps the learning cost off the bursts it already predicts, and at
 * most once per train_gap_ns on each CPU. Gradients are summed per CPU and
 * applied to the shared weights every NN_BATCH samples without a lock. A task
 * the exponential average already predicts within the dead zone, and no worse
 * than the network, skips the network at most of its wakeups.
 *
 * The prediction also places the task:
 *
 *  - A synchronous wakeup between two tasks both predicted to be brief, the
 *    two ends of a request and its response, is queued on the waker's CPU,
 *    which the waker is about to leave.
 *  - Otherwise a waking task goes to an idle CPU when there is one. On a
 *    machine with faster and slower CPUs, a task predicted to run long
 *    prefers an idle fast CPU, and one that keeps running on a slow CPU
 *    moves up to a fast one that goes idle. Short tasks take any idle CPU.
 *  - Otherwise it is queued on its LLC's queue in deadline order. A CPU that
 *    runs out of work takes the earliest deadline, or, when that is a CPU
 *    hog that ran elsewhere, a task due within a slice of it that ran here,
 *    so CPU hogs stop bouncing between CPUs at every slice.
 *  - A waking task predicted to be much shorter than the longest-running
 *    task of its LLC preempts it when no CPU is idle.
 *
 * The network is off by default (MODE_OFF): the exponential average alone
 * gives the same latencies, and so does a perfect prediction, see README.md.
 *
 * On CPU hotplug the kernel unloads the scheduler and the loader reloads it,
 * keeping the learned weights.
 */
#include <scx/common.bpf.h>
#include "intf.h"
#include "nn.h"

char _license[] SEC("license") = "GPL";

#ifndef PF_KTHREAD
#define PF_EXITING		0x00000004
#define PF_KTHREAD		0x00200000
#endif

#define PEEK_MAX		8	/* queued tasks a dispatch looks at */
#define PREEMPT_SCAN		16	/* CPUs a wakeup looks at to preempt */
#define NICE0_WEIGHT		100	/* p->scx.weight at nice 0 */

enum {
	PRED_NONE,
	PRED_EWMA,		/* only the exponential average was computed */
	PRED_NN,		/* the network ran too */
};

const volatile u64 slice_max_ns = 5000ULL * 1000;
const volatile u64 slice_min_ns = 200ULL * 1000;
const volatile u64 lag_ns = 20000ULL * 1000;
const volatile u64 fast_min_ns = 1000ULL * 1000;
const volatile u64 handoff_ns = 100ULL * 1000;
/*
 * The CPU time a forked task owes when it starts: CFS's START_DEBIT. With
 * none, a task that forks children that exit right away keeps V where it is:
 * what each child ran leaves with it, and a CPU hog queued behind them is
 * never owed more. The debit puts a child's deadline behind those of hogs
 * that have waited. Only a debit as long as a hog's request would put every
 * child behind one of them, and that costs tools forked now and then too much
 * latency. With less, what holds a storm back is that the task that forks
 * pays for its own time.
 */
const volatile u64 fork_debit_ns;
const volatile u64 train_gap_ns = 10ULL * 1000;
const volatile s32 train_margin = NN_ONE / 8;
const volatile u32 lr_shift = 8;
const volatile u32 mode = MODE_LEARN;
const volatile u32 nr_llcs = 1;
const volatile bool have_fast;
const volatile bool no_preempt;
const volatile bool no_affinity;
const volatile bool skip_easy = true;
const volatile bool boost = true;
const volatile u32 cpu_llc[MAX_CPUS];
const volatile u8 cpu_fast[MAX_CPUS];

struct nn_model model;

struct cortex_sample samples[NR_SAMPLES];
u64 sample_seq;

/*
 * The runnable tasks of an LLC, as fair.c keeps a runqueue's: the sum of
 * w * (v - base) and the sum of w, so that V = base + wv / w. Every join,
 * leave and charge adds exact amounts under the lock, so nothing drifts;
 * base follows V to keep the products small.
 */
struct pack {
	struct bpf_spin_lock lock;
	u64 base;
	s64 wv;
	u64 w;
	u64 nr;		/* tasks in it */
	u64 dem;	/* sum of their boost_share(), in 1/1024 of a CPU */
};

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, MAX_LLCS);
	__type(key, u32);
	__type(value, struct pack);
} packs SEC(".maps");

private(CORTEX) struct bpf_cpumask __kptr *fast_cpumask;

UEI_DEFINE(uei);

struct task_ctx {
	struct nn_hist hist;
	struct nn_cache c;	/* inputs and activations of the last prediction */
	u64 vruntime;
	u64 run_at;		/* when it last started running */
	u64 sleep_at;		/* when it last blocked */
	u64 woke_at;		/* when it last woke another task */
	u64 burst_ns;		/* CPU time since it woke (or since the last cut) */
	u64 pred_ns;		/* predicted length of the current burst */
	s32 promote;		/* fast CPU to move to + 1, or 0 */
	s64 lag;		/* V - vruntime it left its pack with */
	u64 left_ref;		/* V of that pack when it left */
	u32 left_pack;		/* LLC of that pack + 1, or 0 */
	u32 forked;		/* created by fork() after we attached */
	u32 fresh;		/* forked and not run yet */
	u64 credit;		/* CPU time left of what it was charged at fork */
	u32 prepaid;		/* that charge still stands: it has not slept yet */
	s32 forker;		/* pid of the task that forked it */
	u64 bill;		/* CPU time it left unpaid when it died */
	bool billed;		/* took on such a debt when it last went to sleep */
	u64 owed;		/* CPU time its dead children left unpaid */
	u32 due;		/* woke owing nothing and not run yet */
	u32 pack;		/* LLC of the pack it is in + 1, or 0 */
	u32 pw;			/* weight it joined the pack with */
	u32 dem;		/* boost_share() it joined the pack with */
	s64 pend;		/* w * dv not yet added to its pack */
	u64 run_now;		/* CPU time since it woke */
	u64 run_avg;		/* average CPU time between sleeps */
	u64 slp_avg;		/* average sleep */
	u8 need_pred;		/* predict before it is queued again */
	u8 has_pred;		/* c holds a prediction waiting for its label: PRED_* */
};

struct {
	__uint(type, BPF_MAP_TYPE_TASK_STORAGE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__type(key, int);
	__type(value, struct task_ctx);
} task_ctxs SEC(".maps");

/* per-CPU learning state, so the hot path never writes shared lines */
struct learn_ctx {
	struct nn_grad grad;	/* gradient sum since the last weight update */
	u64 train_at;		/* when this CPU last learned from a burst */
};

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct learn_ctx);
} learn_ctxs SEC(".maps");

/* what each CPU runs, read by other CPUs for wakeup preemption */
struct cpu_run {
	u64 deadline;
	u64 req;		/* 0 while none of our tasks runs */
	u64 since;		/* bpf_ktime_get_ns(): other CPUs compare it */
	u64 handoff_at;		/* first handoff since this CPU last dispatched */
};

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct cpu_run);
} cpu_runs SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct cortex_stats);
} stats SEC(".maps");

static struct task_ctx *tctx_get(const struct task_struct *p)
{
	return bpf_task_storage_get(&task_ctxs, (struct task_struct *)p, 0, 0);
}

static struct cortex_stats *stats_get(void)
{
	u32 zero = 0;

	return bpf_map_lookup_elem(&stats, &zero);
}

#define STAT_INC(field)						\
	do {							\
		struct cortex_stats *__s = stats_get();		\
		if (__s)					\
			__s->field++;				\
	} while (0)

static struct cpu_run *cpu_run_get(void)
{
	u32 zero = 0;

	return bpf_map_lookup_elem(&cpu_runs, &zero);
}

/*
 * The mask keeps the index provably in range for the verifier, whatever
 * registers the compiler uses for the check and the access; the barrier keeps
 * the compiler from dropping the mask as redundant.
 */
static u32 llc_of(s32 cpu)
{
	u32 i = cpu;

	if (i >= MAX_CPUS)
		return 0;
	barrier_var(i);
	return cpu_llc[i & (MAX_CPUS - 1)];
}

/*
 * Each LLC has two queues: its own, id @llc, ordered by deadline, and a wait
 * queue for the tasks that were not eligible when queued, ordered by
 * vruntime. Kept in one queue, enough ineligible tasks due early filled the
 * first PEEK_MAX entries, and the eligible ones behind them never ran.
 */
#define WAITQ(llc)		((u64)MAX_LLCS + (llc))

static u64 nr_waiting(u32 llc)
{
	return scx_bpf_dsq_nr_queued(llc) + scx_bpf_dsq_nr_queued(WAITQ(llc));
}

static bool is_fast(s32 cpu)
{
	u32 i = cpu;

	if (i >= MAX_CPUS)
		return false;
	barrier_var(i);
	return cpu_fast[i & (MAX_CPUS - 1)];
}

static u64 task_req(const struct task_ctx *t)
{
	return t->pred_ns > t->burst_ns ? t->pred_ns : t->burst_ns;
}

static u64 task_slice(const struct task_ctx *t)
{
	u64 slice = task_req(t) * 2;

	if (slice < slice_min_ns)
		slice = slice_min_ns;
	/* charged at fork: let it use that in one go (see let_finish()) */
	if (slice < t->credit)
		slice = t->credit;
	if (slice > slice_max_ns)
		slice = slice_max_ns;
	return slice;
}

/*
 * The request is not capped at a slice: the lag bound only needs tasks to be
 * eligible when picked and to run at most a slice at a time, whatever order
 * the eligible ones go in, so the deadline is free to put the shortest first.
 */
static u64 task_deadline(const struct task_struct *p, const struct task_ctx *t)
{
	u64 req = task_req(t);

	/*
	 * Until it has used its fork debit, a new task asks for the rest of it
	 * at most: it has no history of its own yet, and a tool taken for a CPU
	 * hog waited 30 ms behind the others to run for 0.3.
	 */
	if (t->credit && req > t->credit)
		req = t->credit;
	/* a new task asks for half: fair.c's PLACE_DEADLINE_INITIAL */
	if (t->fresh)
		req /= 2;
	if (t->pack && t->pw)
		return t->vruntime + req * NICE0_WEIGHT / t->pw;
	return t->vruntime + scale_by_task_weight_inverse(p, req);
}

/* Tasks that want the fast CPUs: those that run long between sleeps. */
static bool wants_fast(const struct task_struct *p, const struct task_ctx *t)
{
	return have_fast && p->nr_cpus_allowed > 1 && task_req(t) >= fast_min_ns;
}

static u64 slept_ns(const struct task_ctx *t, u64 now)
{
	return time_before(t->sleep_at, now) ? now - t->sleep_at : 0;
}

/* The gap z of @t waking others, counting the time since it last did. */
static s32 wake_gap(const struct task_ctx *t, u64 now)
{
	s32 since = t->woke_at ? nn_gap_z(now - t->woke_at) : NN_Z_MAX;

	return since > t->hist.wake_gap ? since : t->hist.wake_gap;
}

/*
 * The network's forward and backward passes are global functions, so the
 * verifier checks each of them once instead of at every call site, where
 * their branches would multiply with those of the caller.
 */
__noinline int cortex_nn_predict(struct nn_hist *hs, struct nn_cache *c,
				 struct nn_wakeup *w, int skip)
{
	if (!hs || !c || !w)
		return 0;
	nn_features(c->x, hs, w);
	if (skip)
		return c->pick = c->x[F_EWMA];
	nn_forward(&model, c);
	if (mode == MODE_EWMA)
		return c->pick = c->x[F_EWMA];
	return nn_pick(hs, c);
}

/*
 * Add the gradient for @target to @g; apply the batch when full. A new model
 * learns at 4x the rate for its first 4096 updates and at 2x for the next
 * 12288, a step size schedule that gets it past the textbook predictor in its
 * first seconds and then lets it settle.
 */
__noinline int cortex_nn_learn(struct nn_cache *c, struct nn_grad *g,
			       int target)
{
	u32 age = model.age, shift = lr_shift;

	if (!c || !g)
		return 0;
	nn_backward(&model, g, c, target);
	if (g->n < NN_BATCH)
		return 0;
	if (age < 4096)
		shift = shift > 2 ? shift - 2 : 1;
	else if (age < 16384)
		shift = shift > 1 ? shift - 1 : 1;
	nn_apply(&model, g, shift);
	if (age < 16384)
		model.age = age + 1;
	return 1;
}

/*
 * Skip the network for a task the exponential average has lately predicted at
 * least as well: the tournament would act on the average anyway. 1 in 8 of its
 * wakeups still run the network, so its track record for the task stays
 * current and the task switches back once the network does better.
 */
static bool skip_network(const struct nn_hist *hs)
{
	if (mode == MODE_OFF)
		return true;
	return mode != MODE_EWMA && skip_easy && hs->nr >= 4 &&
	       hs->err_ewma <= hs->err_nn && (bpf_get_prandom_u32() & 7);
}

static void predict(struct task_struct *p, struct task_ctx *t,
		    struct nn_wakeup *w)
{
	bool skip = skip_network(&t->hist);
	s32 z = cortex_nn_predict(&t->hist, &t->c, w, skip);

	t->pred_ns = nn_unz(z);
	t->has_pred = skip ? PRED_EWMA : PRED_NN;
	t->need_pred = 0;
}

/* Predict for a task that is queued without a wakeup we could look at. */
static void predict_plain(struct task_struct *p, struct task_ctx *t, u64 now,
			  u64 sleep_ns)
{
	struct nn_wakeup w = {
		.sleep_ns = sleep_ns,
		.weight = p->scx.weight,
		.wake_gap = wake_gap(t, now),
	};

	predict(p, t, &w);
}

static void record_sample(struct task_struct *p, struct task_ctx *t, u64 burst)
{
	u64 seq = __sync_fetch_and_add(&sample_seq, 1);
	struct cortex_sample *e = &samples[seq & (NR_SAMPLES - 1)];

	e->nn_ns = nn_unz(nn_out(&t->c));
	e->ewma_ns = nn_unz(t->c.x[F_EWMA]);
	e->actual_ns = burst;
	e->pid = p->pid;
	e->used_nn = t->c.pick == nn_out(&t->c);
	bpf_probe_read_kernel_str(e->comm, sizeof(e->comm), p->comm);
	barrier();
	WRITE_ONCE(e->seq, seq + 1);
}

/*
 * Learn from one labelled prediction: only from one the network got wrong by
 * more than train_margin (and from 1 in 16 of the others, so it keeps
 * calibrated), and within this CPU's training budget.
 */
static void learn(struct task_ctx *t, s32 target, u64 now,
		  struct cortex_stats *s)
{
	struct learn_ctx *lc;
	u32 zero = 0;

	if (mode == MODE_FROZEN)
		return;
	if (nn_abs(nn_out(&t->c) - target) <= train_margin &&
	    (bpf_get_prandom_u32() & 15)) {
		s->nr_easy++;
		return;
	}
	lc = bpf_map_lookup_elem(&learn_ctxs, &zero);
	if (!lc)
		return;
	if (now - lc->train_at < train_gap_ns) {
		s->nr_busy++;
		return;
	}
	lc->train_at = now;
	s->nr_learn++;

	if (cortex_nn_learn(&t->c, &lc->grad, target))
		s->nr_update++;
}

/*
 * A burst of @burst ns ended or was cut: score the prediction made for it,
 * learn from the error, and push the burst into the task's history.
 */
static void finish_burst(struct task_struct *p, struct task_ctx *t, u64 burst,
			 u64 now)
{
	struct cortex_stats *s = stats_get();
	s32 target = nn_z(burst);

	if (t->has_pred == PRED_EWMA && s) {
		s32 ee = nn_abs(t->c.x[F_EWMA] - target);

		s->nr_burst++;
		s->err_ewma += ee;
		s->err_pick += ee;
		t->hist.err_ewma += (ee - t->hist.err_ewma) >> 3;
	} else if (t->has_pred == PRED_NN && s) {
		s->nr_burst++;
		s->nr_infer++;
		s->err_nn += nn_abs(nn_out(&t->c) - target);
		s->err_ewma += nn_abs(t->c.x[F_EWMA] - target);
		s->err_pick += nn_abs(t->c.pick - target);
		if (t->c.pick == nn_out(&t->c))
			s->nr_pick_nn++;
		if (!(s->nr_infer & (SAMPLE_EVERY - 1)))
			record_sample(p, t, burst);
		nn_track(&t->hist, &t->c, target);
		learn(t, target, now, s);
	}
	t->has_pred = 0;
	nn_hist_push(&t->hist, target);
}

/* CPUs in each LLC, counted at init */
static u32 llc_cpus[MAX_LLCS];

#define BOOST_MAX		16

/*
 * The weight a task joins with. A task that sleeps more than it runs (at
 * most half its time on a CPU) gets the weight that gives it four times the
 * CPU time it uses, up to a whole CPU, against the weight @others already in
 * its LLC's @c CPUs: share c * w / (others + w) >= s = min(1, 4d) of its duty
 * cycle d, so w = s * others / (c - s), up to BOOST_MAX times its own. With less to spare, what
 * a burst leaves it owing is not always paid off by the time it wakes, and
 * then it waits for a slice to end instead of preempting. It runs as soon as it wakes, as a latency-sensitive task should, yet
 * can't take more than it uses: once it runs more than it sleeps, it gets
 * its own weight back (see account()). The lag bound holds with these
 * weights as with any.
 */
/*
 * The CPU time a boost is to give a task that runs @run between sleeps of
 * @slp, min(1, 4d) of a CPU in 1/1024; 0 for one that gets no boost.
 */
static __always_inline u32 boost_share(u64 run, u64 slp)
{
	if (!boost || !slp || 2 * run > run + slp)
		return 0;
	return 4 * run < run + slp ? 4096 * run / (run + slp) : 1024;
}

static __always_inline u32 boost_weight(u32 w, u64 run, u64 slp, u64 others,
					u32 c)
{
	u64 den, want, share;

	if (!boost || !w || !c || !slp || !others || 2 * run > run + slp)
		return w;
	/* share s = min(1, 4d) of a CPU: a thread can't use more than one */
	share = 4 * run < run + slp ? 4 * run : run + slp;
	den = (run + slp) * c;
	if (den <= share)
		return w;
	want = share * others / (den - share);
	if (want <= w)
		return w;
	return want > (u64)w * BOOST_MAX ? w * BOOST_MAX : (u32)want;
}

/*
 * The most weight a task can use among @others on @c CPUs, once they are
 * more than @c tasks (with fewer, each can have a CPU of its own): the
 * weight that gives it a whole CPU, others / (c - 1). With more, its share of the
 * pack's time is more than it can run, V moves at its pace rather than the
 * others', and they all fall behind V and stop being eligible: one nice -20
 * hog among eight nice 0 ones on 8 CPUs had nice 19 hogs get as much as
 * nice 0 ones. (Proportional-share schedulers on many CPUs readjust such
 * infeasible weights the same way.)
 */
static __always_inline u32 feasible_weight(u32 w, u64 others, u64 nr, u32 c)
{
	u64 cap;

	if (c < 2 || !others || nr <= c)
		return w;
	cap = others / (c - 1);
	if (!cap)
		cap = 1;
	return w > cap ? (u32)cap : w;
}

static __always_inline u32 eff_weight(u32 w, u64 run, u64 slp, u64 others,
				      u64 nr, u32 c)
{
	return feasible_weight(boost_weight(w, run, slp, others, c), others,
			       nr, c);
}

/*
 * Should a task of weight @own, in a pack of @nr tasks and weight @tot with
 * @pw, join again for another weight? At once when it has more than
 * feasible_weight() allows: its lag would grow for as long as that lasts, and
 * the others' fall. A task held below its own weight can wait until it may
 * have twice as much.
 */
static __always_inline bool reweigh(u32 pw, u32 own, u64 tot, u64 nr, u32 c)
{
	u64 cap = tot > pw && c > 1 ? (tot - pw) / (c - 1) : 0;

	if (!cap)
		return false;
	if (nr > c && pw > cap)
		return true;
	return pw < own && (nr <= c || cap >= 2 * (u64)pw);
}

static struct pack *pack_of(u32 llc)
{
	return bpf_map_lookup_elem(&packs, &llc);
}

/* @v / @d, truncated toward zero; 0 for @d == 0 */
static __always_inline s64 sdiv(s64 v, u64 d)
{
	if (!d)
		return 0;
	return v < 0 ? -(s64)((u64)-v / d) : (s64)((u64)v / d);
}

/* keep a vruntime distance small enough to multiply by a sum of weights */
#define VDIST_MAX		(1LL << 36)

static __always_inline s64 vclamp(s64 v, s64 lim)
{
	return v < -lim ? -lim : v > lim ? lim : v;
}

/* the largest lag a task of weight @w keeps across a sleep, in vruntime */
static s64 lag_limit(u32 w)
{
	return (s64)(lag_ns * NICE0_WEIGHT / (w ? w : 1));
}

/*
 * V of @k, rounded down, so that a task placed at V with no lag is eligible;
 * call with its lock held, or accept a racy value
 */
static __always_inline u64 pack_v(const struct pack *k)
{
	s64 q = sdiv(k->wv, k->w);

	if (k->wv < 0 && q * (s64)k->w != k->wv)
		q--;
	return k->base + q;
}

/* move base to V when V has drifted far from it; lock held */
static __always_inline void pack_rebase(struct pack *k)
{
	s64 d = sdiv(k->wv, k->w);

	if (d > VDIST_MAX / 16 || d < -VDIST_MAX / 16) {
		k->base += d;
		k->wv -= d * (s64)k->w;
	}
}

/*
 * A task that went to sleep owing CPU time (negative lag) pays it off while
 * it sleeps, as if it had stayed queued, not eligible, until it was even:
 * fair.c's DELAY_DEQUEUE and DELAY_ZERO. That comes to this: it is even once V
 * has passed the vruntime it left with, and until then it is put back there.
 * (left_ref is V with the task still in, and taking it out moved V back; the
 * lag is at the weight of the others, as pack_join() scales it up for the
 * task's own.) The debt never turns into credit.
 */
static __always_inline s64 debt_left(const struct task_ctx *t, u32 llc, u64 v, u64 sum, u32 w)
{
	s64 moved;

	if (t->lag >= 0 || t->left_pack != llc + 1)
		return t->lag;
	moved = (s64)(v - t->left_ref);
	if (moved <= 0)
		return t->lag;
	moved += t->lag;
	return moved >= 0 ? 0 : sdiv(moved * (s64)sum, sum + w);
}

/*
 * @t of weight @w joins the pack of @llc with the lag it left with, less the
 * debt it paid while asleep: its vruntime is placed so that it has that lag
 * once V has moved toward it, as place_entity() does. The first member sets
 * V. Says whether it owes at most @grace of CPU time.
 */
static bool pack_join(struct task_ctx *t, u32 llc, u32 w, u64 grace)
{
	struct pack *k = pack_of(llc);
	s64 lag;
	u64 v;
	u32 c, dem;
	u64 run, slp = t->slp_avg;
	bool pass;

	if (!k)
		return false;
	if (!w)
		w = 1;
	c = llc_cpus[llc & (MAX_LLCS - 1)];
	run = t->run_now > t->run_avg ? t->run_now : t->run_avg;
	dem = boost_share(run, slp);
	bpf_spin_lock(&k->lock);
	v = pack_v(k);
	/*
	 * Boosts can serve a few sleepers, not a crowd of them. A hackbench
	 * thread sleeps briefly, waits long in the queue and looks as if it
	 * wanted half a CPU; hundreds of them boosted all ran at every wakeup
	 * and switched five times as often. Once the runnable sleepers ask
	 * for more than half the CPUs together, none of them gets a boost.
	 */
	if (k->dem + dem > c * 512)
		slp = 0;
	w = eff_weight(w, run, slp, k->w, k->nr + 1, c);
	/* at the weight it left with: that is what taking it out moved V by */
	lag = vclamp(debt_left(t, llc, v, k->w, t->pw ? t->pw : w), VDIST_MAX);
	/* a lag kept at another weight, as reweight_entity() scales it */
	if (t->pw && t->pw != w)
		lag = sdiv(lag * (s64)t->pw, w);
	/* @grace is CPU time, the lag is in vruntime */
	pass = lag >= 0 || (u64)-lag * w / NICE0_WEIGHT <= grace;
	if (k->w)
		lag = sdiv(lag * (s64)(k->w + w), k->w);
	t->vruntime = v - lag;
	k->wv += (s64)w * vclamp((s64)(t->vruntime - k->base), VDIST_MAX);
	k->w += w;
	k->dem += dem;
	k->nr++;
	pack_rebase(k);
	bpf_spin_unlock(&k->lock);
	t->left_pack = 0;
	t->pack = llc + 1;
	t->pw = w;
	t->dem = dem;
	return pass;
}

/* @t leaves its pack and keeps its lag, bounded, for the next join. */
static void pack_leave(struct task_ctx *t)
{
	struct pack *k;
	u64 v;

	if (!t->pack)
		return;
	k = pack_of(t->pack - 1);
	if (!k)
		return;
	bpf_spin_lock(&k->lock);
	k->wv += t->pend;
	v = pack_v(k);
	k->wv -= (s64)t->pw * vclamp((s64)(t->vruntime - k->base), VDIST_MAX);
	k->w = k->w > t->pw ? k->w - t->pw : 0;
	k->dem = k->dem > t->dem ? k->dem - t->dem : 0;
	if (k->nr)
		k->nr--;
	if (!k->w)
		k->wv = 0;
	pack_rebase(k);
	bpf_spin_unlock(&k->lock);
	t->pend = 0;
	t->lag = vclamp((s64)(v - t->vruntime), lag_limit(t->pw));
	t->left_ref = v;
	t->left_pack = t->pack;
	t->pack = 0;
}

/*
 * w * dv a task may run up before it is added to its pack: a millisecond at
 * nice 0, which V then lags by at most per running task. A leave adds what is
 * left, so the sums stay exact.
 */
#define PEND_MAX		(NICE0_WEIGHT * 1000000LL)

/* @t of its pack ran @dv more vruntime */
static void pack_charge(struct task_ctx *t, u64 dv)
{
	struct pack *k;

	t->pend += (s64)t->pw * (s64)dv;
	if (t->pend < PEND_MAX)
		return;
	k = pack_of(t->pack - 1);
	if (!k)
		return;
	bpf_spin_lock(&k->lock);
	k->wv += t->pend;
	pack_rebase(k);
	bpf_spin_unlock(&k->lock);
	t->pend = 0;
}

/*
 * v <= V, as fair.c's vruntime_eligible(): (v - base) * w <= wv. A forked
 * task that hasn't run yet counts as eligible: it was placed at V (less its
 * debit), and V moving a little before it is queued left it, in crowds of
 * CPU hogs, behind all of them in the wait queue. So does a task that woke
 * with no debt, which is placed at V too: fair.c decides under the runqueue
 * lock, but here other CPUs join and leave between the steps of a wakeup.
 */
static bool task_eligible(const struct task_ctx *t)
{
	struct pack *k;

	if (t->fresh || t->due)
		return true;
	if (!t->pack)
		return true;
	k = pack_of(t->pack - 1);
	if (!k)
		return true;
	return vclamp((s64)(t->vruntime - READ_ONCE(k->base)), VDIST_MAX) *
	       (s64)READ_ONCE(k->w) <= READ_ONCE(k->wv);
}

/*
 * An exiting task counts as eligible for its first slice_max_ns of CPU time:
 * its parent waits for it. What it then still owes, the task that forked it
 * pays (see settle_children()). A large process that takes longer to tear down
 * waits for its turn like anyone else.
 *
 * So does a forked task, once it has started, for the CPU time it was charged
 * at fork. Put back in the queue after a first slice of 0.2 ms, owing the
 * whole debit, a tool that needed 0.3 ms waited for a round of the CPU hogs.
 */
static void let_finish(const struct task_struct *p, struct task_ctx *t)
{
	if (p->flags & PF_EXITING) {
		t->due = t->run_now < slice_max_ns;
	} else if (t->credit && !t->fresh) {
		t->due = 1;
	}
}

/*
 * @t ran for @ran: how much of it to charge. A forked task was charged for the
 * first of it in advance. Once it has slept that debt is paid off, or on its
 * way to be, and it pays for what it runs; the rest of the credit then only
 * says how new it is.
 */
static u64 use_credit(struct task_ctx *t, u64 ran)
{
	u64 used = ran < t->credit ? ran : t->credit;

	t->credit -= used;
	return t->prepaid ? ran - used : ran;
}

/* Charge the CPU time @p used since run_at; cut bursts at NN_CAP_NS. */
static void account(struct task_struct *p, struct task_ctx *t, u64 now)
{
	u64 ran = time_before(t->run_at, now) ? now - t->run_at : 0, dv;

	t->run_at = now;
	t->burst_ns += ran;
	t->run_now += ran;
	ran = use_credit(t, ran);
	dv = t->pack && t->pw ? ran * NICE0_WEIGHT / t->pw :
				scale_by_task_weight_inverse(p, ran);
	t->vruntime += dv;
	if (t->pack && dv)
		pack_charge(t, dv);
	/*
	 * Boosted, but now running long: back to its own weight. Or held
	 * below its own weight to stay feasible (see feasible_weight()), while
	 * the others' weight has since changed: join again (see reweigh()).
	 */
	if (t->pack && t->pw > p->scx.weight &&
	    t->run_now > 2 * t->run_avg + slice_max_ns) {
		u32 llc = t->pack - 1;

		pack_leave(t);
		pack_join(t, llc, p->scx.weight, 0);
	} else if (t->pack) {
		u32 llc = t->pack - 1, c = llc_cpus[llc & (MAX_LLCS - 1)];
		struct pack *k = pack_of(llc);
		u64 tot = k ? READ_ONCE(k->w) : 0, nr = k ? READ_ONCE(k->nr) : 0;

		if (reweigh(t->pw, p->scx.weight, tot, nr, c)) {
			pack_leave(t);
			pack_join(t, llc, p->scx.weight, 0);
		}
	}

	if (t->burst_ns >= NN_CAP_NS) {
		finish_burst(p, t, NN_CAP_NS, now);
		t->burst_ns -= NN_CAP_NS;
		predict_plain(p, t, now, 0);
		STAT_INC(nr_chunk);
	}
}

/*
 * The task that runs on this CPU now woke @t: note it as one of the inputs
 * of @t's prediction, and as a wakeup @waker did.
 */
static s32 note_waker(u64 now)
{
	struct task_struct *cur = bpf_get_current_task_btf();
	struct task_ctx *w;

	if (cur->flags & PF_KTHREAD)
		return 0;
	w = tctx_get(cur);
	if (!w)
		return 0;
	if (w->woke_at)
		nn_hist_woke(&w->hist, now - w->woke_at);
	w->woke_at = now;
	return w->hist.ewma;
}

static s32 pick_idle(struct task_struct *p, struct task_ctx *t, s32 prev_cpu,
		     u64 wake_flags, struct cortex_stats *s)
{
	struct bpf_cpumask *fast;
	s32 cpu;

	/*
	 * An idle fast CPU first, for any task: a short one that keeps waking
	 * on the slow CPU it last ran on (and its partners, handed off to it)
	 * would never leave it.
	 */
	if (have_fast && p->nr_cpus_allowed > 1) {
		fast = fast_cpumask;
		if (fast) {
			cpu = scx_bpf_select_cpu_and(p, prev_cpu, wake_flags,
						     cast_mask(fast), 0);
			if (cpu >= 0) {
				if (s && wants_fast(p, t))
					s->nr_fast++;
				return cpu;
			}
		}
	}
	return scx_bpf_select_cpu_and(p, prev_cpu, wake_flags, p->cpus_ptr, 0);
}

/*
 * May @t be queued on this CPU's local queue, past its LLC's queue? A task
 * placed there runs before anything queued in the LLC, whatever its lag, so
 * pairs that hand off to each other could keep a CPU from the queue for good.
 * While the queue is empty that costs no one anything. Otherwise only a task
 * that would be eligible may go there, and only for a slice after the CPU
 * last looked at the queue (dispatch() starts the count again).
 */
static bool handoff_ok(struct task_ctx *t, s32 cpu, u64 now)
{
	struct cpu_run *r = cpu_run_get();

	if (!r)
		return false;
	if (!nr_waiting(llc_of(cpu))) {
		r->handoff_at = 0;
		return true;
	}
	if (t->pack ? !task_eligible(t) : t->lag < 0)
		return false;
	if (!r->handoff_at) {
		r->handoff_at = now;
		return true;
	}
	return now - r->handoff_at <= slice_max_ns;
}

/*
 * A synchronous wakeup where both the waker and the wakee are predicted to
 * run briefly, like the two ends of a request and its response: queue the
 * wakee on the waker's CPU, which the waker is about to leave. It runs there
 * next, with the cache the waker just warmed, and takes no CPU from anyone.
 */
static bool handoff(struct task_struct *p, struct task_ctx *t, u64 wake_flags,
		    u64 now)
{
	struct task_struct *cur;
	struct task_ctx *w;
	s32 cpu;

	if (!handoff_ns || !(wake_flags & SCX_WAKE_SYNC) ||
	    task_req(t) > handoff_ns)
		return false;
	cur = bpf_get_current_task_btf();
	if (cur->flags & PF_KTHREAD)
		return false;
	w = tctx_get(cur);
	if (!w || w->pred_ns > handoff_ns ||
	    w->burst_ns + (now - w->run_at) > handoff_ns)
		return false;
	cpu = bpf_get_smp_processor_id();
	/* not onto a slow CPU: a pair handed off there would stay there */
	if (have_fast && !is_fast(cpu))
		return false;
	return bpf_cpumask_test_cpu(cpu, p->cpus_ptr) &&
	       !scx_bpf_dsq_nr_queued(SCX_DSQ_LOCAL) && handoff_ok(t, cpu, now);
}

s32 BPF_STRUCT_OPS(cortex_select_cpu, struct task_struct *p, s32 prev_cpu,
		   u64 wake_flags)
{
	struct task_ctx *t = tctx_get(p);
	struct cortex_stats *s;
	u64 now;
	s32 cpu;

	if (!t)
		return prev_cpu;

	now = scx_bpf_now();
	if (t->need_pred) {
		struct nn_wakeup w = {
			.sleep_ns = slept_ns(t, now),
			.weight = p->scx.weight,
			.waker = note_waker(now),
			.wake_gap = wake_gap(t, now),
				.sync = !!(wake_flags & SCX_WAKE_SYNC),
		};
		predict(p, t, &w);
	}

	if (handoff(p, t, wake_flags, now)) {
		scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, task_slice(t), 0);
		STAT_INC(nr_handoff);
		return bpf_get_smp_processor_id();
	}

	/*
	 * With SYNC the kernel may pick the waker's busy CPU while others
	 * idle; with a shared queue that only adds waiting.
	 */
	s = stats_get();
	cpu = pick_idle(p, t, prev_cpu, wake_flags & ~SCX_WAKE_SYNC, s);
	if (cpu >= 0) {
		scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, task_slice(t), 0);
		if (s)
			s->nr_direct++;
		return cpu;
	}

	/*
	 * Nothing idle, and a waker that keeps running woke a short task
	 * synchronously: queue it behind the waker, on the CPU whose cache holds
	 * what the waker just produced for it. It runs when the waker blocks or
	 * its slice ends, with whatever more the waker produced by then.
	 */
	if ((wake_flags & SCX_WAKE_SYNC) &&
	    task_req(t) <= handoff_ns) {
		cpu = bpf_get_smp_processor_id();
		if (!(bpf_get_current_task_btf()->flags & PF_KTHREAD) &&
		    bpf_cpumask_test_cpu(cpu, p->cpus_ptr) &&
		    !scx_bpf_dsq_nr_queued(SCX_DSQ_LOCAL) &&
		    handoff_ok(t, cpu, now)) {
			scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, task_slice(t), 0);
			STAT_INC(nr_handoff);
			return cpu;
		}
	}
	return prev_cpu;
}

/*
 * No CPU is idle for a waking task: find the CPU running the task predicted
 * to run longest, if that one is predicted to run at least 4x longer than the
 * waking task, has a later deadline and has had a minimal run. A CPU of the
 * task's own LLC wins over one of another LLC, and its own CPU, looked at
 * first, wins a tie.
 */
static s32 find_victim(struct task_struct *p, struct task_ctx *t, u64 deadline)
{
	u64 now = bpf_ktime_get_ns(), req = task_req(t), best_req = 0;
	u32 nr = scx_bpf_nr_cpu_ids(), own, zero = 0, i;
	s32 start = scx_bpf_task_cpu(p), cpu, best = -1;
	bool best_own = false, here;
	struct cpu_run *r;

	if (no_preempt || start < 0 || !nr || !task_eligible(t))
		return -1;
	own = llc_of(start);
	bpf_for(i, 0, PREEMPT_SCAN) {
		if (i >= nr)
			break;
		cpu = (start + i) % nr;
		if (!bpf_cpumask_test_cpu(cpu, p->cpus_ptr))
			continue;
		here = llc_of(cpu) == own;
		if (best_own && !here)
			continue;
		r = bpf_map_lookup_percpu_elem(&cpu_runs, &zero, cpu);
		/*
		 * No deadline test: taking the CPU for an eligible task at any
		 * time keeps the lag bound, and a CPU hog's deadline, its
		 * request capped at a slice, says little about how long it
		 * will run.
		 */
		if (!r || req * 4 > r->req ||
		    time_before(now, r->since + slice_min_ns / 2))
			continue;
		if (r->req <= best_req && (best_own || !here))
			continue;
		best = cpu;
		best_req = r->req;
		best_own = here;
	}
	return best;
}

void BPF_STRUCT_OPS(cortex_enqueue, struct task_struct *p, u64 enq_flags)
{
	struct task_ctx *t = tctx_get(p);
	s32 cpu = scx_bpf_task_cpu(p), dst, victim;
	u64 slice, deadline, now;
	u32 dst_llc;

	if (!t) {
		scx_bpf_dsq_insert(p, SCX_DSQ_GLOBAL, slice_max_ns, enq_flags);
		return;
	}
	now = scx_bpf_now();
	if (t->need_pred)
		predict_plain(p, t, now, slept_ns(t, now));
	let_finish(p, t);
	slice = task_slice(t);

	/* the tick found it a fast CPU to move to */
	if (t->promote) {
		dst = t->promote - 1;
		t->promote = 0;
		if (bpf_cpumask_test_cpu(dst, p->cpus_ptr) &&
		    scx_bpf_test_and_clear_cpu_idle(dst)) {
			scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL_ON | dst, slice,
					   enq_flags);
			scx_bpf_kick_cpu(dst, SCX_KICK_IDLE);
			STAT_INC(nr_promote);
			return;
		}
	}

	/*
	 * The last task of a CPU that found nothing else to run: keep it
	 * there. Queueing it would let the first CPU out of work take it.
	 */
	if (enq_flags & SCX_ENQ_LAST) {
		scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice, enq_flags);
		return;
	}

	/*
	 * Per-CPU kthreads (ksoftirqd, per-CPU kworkers) can't run anywhere
	 * else, and whoever waits on them waits behind the current task: run
	 * them next when they wake. A requeue after a full slice takes the
	 * normal path, so a busy kthread can't monopolize its CPU.
	 */
	if ((enq_flags & SCX_ENQ_WAKEUP) && p->nr_cpus_allowed == 1 &&
	    (p->flags & PF_KTHREAD)) {
		scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice,
				   enq_flags | SCX_ENQ_HEAD | SCX_ENQ_PREEMPT);
		STAT_INC(nr_kthread);
		return;
	}

	deadline = task_deadline(p, t);

	/*
	 * Don't leave it queued while a CPU it may use sits idle, and else
	 * preempt one for a waking task if it may. Either way, queue it in the
	 * LLC of that CPU, whose queue is the one the CPU looks at first.
	 *
	 * A task that slept for less than the shortest slice may not preempt.
	 * The ends of a ping-pong sleep for microseconds, and each wakeup threw
	 * a CPU hog off its CPU for a few more: the hogs got half their share
	 * and the ping-pong itself went slower than without.
	 */
	victim = -1;
	dst = scx_bpf_pick_idle_cpu(p->cpus_ptr, 0);
	if (dst < 0 && (enq_flags & SCX_ENQ_WAKEUP) &&
	    slept_ns(t, now) >= slice_min_ns)
		victim = find_victim(p, t, deadline);
	dst_llc = llc_of(dst >= 0 ? dst : victim >= 0 ? victim : cpu);
	if (t->pack && t->pack - 1 != dst_llc) {
		pack_leave(t);
		pack_join(t, dst_llc, p->scx.weight, 0);
		deadline = task_deadline(p, t);
	}
	/*
	 * Give the preempted CPU to the task that preempts it. Left to
	 * dispatch(), it went to the earliest deadline in the queue, often a
	 * CPU hog that had waited long: in a crowd, one such wakeup in four
	 * waited on. Any eligible task may run next without breaking the lag
	 * bound. Show the CPU as running this task from now on, so that the
	 * next waker looks for another one.
	 */
	if (victim >= 0 && task_eligible(t)) {
		u32 zero = 0;
		struct cpu_run *r = bpf_map_lookup_percpu_elem(&cpu_runs, &zero,
							       victim);

		if (r)
			r->req = task_req(t);
		scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL_ON | victim, slice,
				   enq_flags | SCX_ENQ_PREEMPT);
		STAT_INC(nr_preempt);
		return;
	}
	if (t->pack && !task_eligible(t))
		scx_bpf_dsq_insert_vtime(p, WAITQ(dst_llc), slice, t->vruntime,
					 enq_flags);
	else
		scx_bpf_dsq_insert_vtime(p, dst_llc, slice, deadline, enq_flags);
	STAT_INC(nr_queued);
	if (dst >= 0) {
		scx_bpf_kick_cpu(dst, SCX_KICK_IDLE);
	} else if (victim >= 0) {
		scx_bpf_kick_cpu(victim, SCX_KICK_PREEMPT);
		STAT_INC(nr_preempt);
	}
}

/*
 * May @p take the CPU from @prev, whose slice ended or which a waker kicked
 * (or, with no @prev, from nothing)? @p must be eligible, and earlier than
 * @prev, as in EEVDF, unless @prev is no longer eligible itself or @p is
 * predicted to run for at most a quarter of what @prev asks for, the test
 * that made the waker kick (see find_victim()). Any eligible task may take
 * the CPU at any time without breaking the lag bound. See give_way().
 */
static bool may_take_over(const struct task_struct *p,
			  const struct task_struct *prev, u64 prev_dl,
			  bool prev_elig, u64 prev_req)
{
	struct task_ctx *t = tctx_get(p);

	if (t && !task_eligible(t))
		return false;
	return !prev || !prev_elig || time_before(p->scx.dsq_vtime, prev_dl) ||
	       (t && task_req(t) * 4 <= prev_req);
}

/* Does @p use whole slices? */
static bool runs_long(const struct task_struct *p)
{
	struct task_ctx *t = tctx_get(p);

	return t && task_req(t) * 2 >= slice_max_ns;
}

/*
 * Move the task to run next from @dsq to @cpu: the first one it may take, or,
 * when that one is a CPU hog that last ran elsewhere, a task due within a
 * slice of it that last ran on @cpu, whose cache is still warm here. The hog
 * loses nothing by waiting for one more slice, and hogs stop trading CPUs at
 * every slice.
 *
 * With @prev, only tasks that may take the CPU from it count (see give_way()).
 */
static void promote_eligible(u64 dsq)
{
	struct task_struct *p;
	struct task_ctx *t;
	int n = 0;

	/*
	 * Ordered by vruntime: if the first one isn't eligible, none is, and
	 * a look at it takes no lock, unlike the iterator.
	 */
	p = __COMPAT_scx_bpf_dsq_peek(WAITQ(dsq));
	if (!p)
		return;
	t = tctx_get(p);
	if (t && !task_eligible(t))
		return;
	bpf_for_each(scx_dsq, p, WAITQ(dsq), 0) {
		if (++n > PEEK_MAX)
			break;
		t = tctx_get(p);
		if (t && !task_eligible(t))
			break;
		if (t)
			scx_bpf_dsq_move_set_vtime(BPF_FOR_EACH_ITER,
						   task_deadline(p, t));
		scx_bpf_dsq_move_vtime(BPF_FOR_EACH_ITER, p, dsq, 0);
	}
}

static bool take(s32 cpu, u64 dsq, struct task_struct *prev, u64 prev_dl,
		 bool prev_elig, u64 prev_req)
{
	struct task_struct *p;
	u64 head = 0;
	bool found = false;
	int n = 0;

	promote_eligible(dsq);

	/*
	 * The common case without walking the queue, whose iterator takes the
	 * queue's lock at every step: the first task may take over, and it is
	 * either short, which loses nothing to a move, or warm here.
	 */
	p = __COMPAT_scx_bpf_dsq_peek(dsq);
	if (!p)
		goto fallback;
	if (bpf_cpumask_test_cpu(cpu, p->cpus_ptr) &&
	    may_take_over(p, prev, prev_dl, prev_elig, prev_req) &&
	    (no_affinity || scx_bpf_task_cpu(p) == cpu || !runs_long(p)))
		return scx_bpf_dsq_move_to_local(dsq, 0);

	bpf_for_each(scx_dsq, p, dsq, 0) {
		if (++n > PEEK_MAX)
			break;
		if (!bpf_cpumask_test_cpu(cpu, p->cpus_ptr) ||
		    !may_take_over(p, prev, prev_dl, prev_elig, prev_req))
			continue;
		if (!found) {
			if (no_affinity || scx_bpf_task_cpu(p) == cpu ||
			    !runs_long(p)) {
				if (scx_bpf_dsq_move(BPF_FOR_EACH_ITER, p,
						     SCX_DSQ_LOCAL, 0))
					return true;
				continue;
			}
			found = true;
			head = p->scx.dsq_vtime;
			continue;
		}
		if (time_after(p->scx.dsq_vtime, head + slice_max_ns))
			break;
		if (scx_bpf_task_cpu(p) == cpu &&
		    scx_bpf_dsq_move(BPF_FOR_EACH_ITER, p, SCX_DSQ_LOCAL, 0)) {
			STAT_INC(nr_affine);
			return true;
		}
	}
	if (!found)
		goto fallback;

	n = 0;
	bpf_for_each(scx_dsq, p, dsq, 0) {
		if (++n > PEEK_MAX)
			break;
		if (!bpf_cpumask_test_cpu(cpu, p->cpus_ptr) ||
		    !may_take_over(p, prev, prev_dl, prev_elig, prev_req))
			continue;
		if (scx_bpf_dsq_move(BPF_FOR_EACH_ITER, p, SCX_DSQ_LOCAL, 0))
			return true;
	}
fallback:
	/*
	 * No eligible task among the first PEEK_MAX that may take over. An
	 * idle CPU runs the first one rather than idle, and so does a CPU whose
	 * @prev is no longer eligible: only an eligible task may start another
	 * slice, or the lag bound is gone.
	 */
	if (prev && !prev_elig) {
		struct task_ctx *pt = tctx_get(prev);
		struct task_struct *w = __COMPAT_scx_bpf_dsq_peek(WAITQ(dsq));

		/*
		 * Of @prev and the waiting tasks, none eligible, the one
		 * furthest behind goes on: @prev, unless a waiting one has less
		 * vruntime. Taking the first waiting one whatever its vruntime
		 * gave a nice 19 hog, far ahead of everyone, a slice whenever
		 * the hog before it was just past V.
		 */
		if (pt && pt->pack && w &&
		    !time_before(w->scx.dsq_vtime, pt->vruntime))
			return false;
	}
	if (!prev || !prev_elig)
		return scx_bpf_dsq_move_to_local(WAITQ(dsq), 0) ||
		       scx_bpf_dsq_move_to_local(dsq, 0);
	return false;
}

/*
 * @prev used up its slice but still wants to run. Move a queued task that may
 * take over from it to @cpu (see take() and may_take_over()), and say whether
 * there was one.
 */
static bool give_way(s32 cpu, struct task_struct *prev, struct task_ctx *t)
{
	return take(cpu, llc_of(cpu), prev, task_deadline(prev, t),
		    task_eligible(t), task_req(t));
}

/*
 * With more than one LLC: is a task in another LLC's queue, which @cpu may
 * run, due more than a slice before the first one in its own queue (and
 * before @prev_dl, with @prev)? Take the earliest such one. Each LLC's queue is served by
 * its own CPUs, which balance only by stealing when their queue runs dry; this
 * keeps a short task from waiting behind the CPU hogs of a busier LLC.
 */
static bool take_remote(s32 cpu, struct task_struct *prev, u64 prev_dl)
{
	struct task_struct *own_head, *h;
	u32 own = llc_of(cpu), i, best = MAX_LLCS;
	u64 best_dl = 0;

	if (nr_llcs <= 1)
		return false;
	own_head = __COMPAT_scx_bpf_dsq_peek(own);
	bpf_for(i, 0, nr_llcs) {
		if (i >= MAX_LLCS)
			break;
		if (i == own)
			continue;
		h = __COMPAT_scx_bpf_dsq_peek(i);
		if (!h || !may_take_over(h, NULL, 0, false, 0) ||
		    (own_head && !time_before(h->scx.dsq_vtime + slice_max_ns,
					      own_head->scx.dsq_vtime)) ||
		    (prev && !time_before(h->scx.dsq_vtime, prev_dl)) ||
		    !bpf_cpumask_test_cpu(cpu, h->cpus_ptr) ||
		    (best < MAX_LLCS && !time_before(h->scx.dsq_vtime, best_dl)))
			continue;
		best = i;
		best_dl = h->scx.dsq_vtime;
	}
	if (best >= MAX_LLCS || !scx_bpf_dsq_move_to_local(best, 0))
		return false;
	STAT_INC(nr_steal);
	return true;
}

/* This CPU's queue is empty: take from the other LLCs'. */
static bool steal(s32 cpu)
{
	u32 own = llc_of(cpu), i;

	bpf_for(i, 0, nr_llcs) {
		if (i >= MAX_LLCS)
			break;
		if (i == own)
			continue;
		if (scx_bpf_dsq_move_to_local(i, 0) ||
		    scx_bpf_dsq_move_to_local(WAITQ(i), 0)) {
			STAT_INC(nr_steal);
			return true;
		}
	}
	return false;
}

void BPF_STRUCT_OPS(cortex_dispatch, s32 cpu, struct task_struct *prev)
{
	struct task_ctx *t = NULL;
	struct cpu_run *r;

	/* the local queue ran dry: handoffs may start again (handoff_ok()) */
	r = cpu_run_get();
	if (r)
		r->handoff_at = 0;

	/*
	 * If prev still wants to run, settle its time first: the kernel won't
	 * call stopping()/running() for a task that goes on, and this also lets
	 * a CPU hog's burst grow and be cut.
	 */
	if (prev && (prev->scx.flags & SCX_TASK_QUEUED)) {
		t = tctx_get(prev);
		if (t) {
			account(prev, t, scx_bpf_now());
			let_finish(prev, t);
		}
	}
	if (!t) {
		if (!take_remote(cpu, NULL, 0) &&
		    !take(cpu, llc_of(cpu), NULL, 0, false, 0))
			steal(cpu);
		return;
	}
	if (take_remote(cpu, prev, task_deadline(prev, t)) ||
	    give_way(cpu, prev, t))
		return;
	/* the tick wants it on a fast CPU: let it go through enqueue() */
	if (t->promote)
		return;
	scx_bpf_task_set_slice(prev, task_slice(t));
	r = cpu_run_get();
	if (r) {
		/* it has proven longer than predicted: let short wakers in */
		r->req = task_req(t);
		r->deadline = task_deadline(prev, t);
	}
	STAT_INC(nr_keep);
}

/*
 * A task that runs long on a slow CPU while a fast one idles: end its slice,
 * and enqueue() moves it there.
 */
void BPF_STRUCT_OPS(cortex_tick, struct task_struct *p)
{
	const struct cpumask *idle;
	struct bpf_cpumask *fast;
	struct task_ctx *t;
	s32 cpu, dst;

	if (!have_fast)
		return;
	cpu = scx_bpf_task_cpu(p);
	if (is_fast(cpu))
		return;
	t = tctx_get(p);
	if (!t || t->promote || !wants_fast(p, t) || t->burst_ns < slice_min_ns)
		return;
	fast = fast_cpumask;
	if (!fast)
		return;

	idle = scx_bpf_get_idle_cpumask();
	dst = bpf_cpumask_any_and_distribute(idle, cast_mask(fast));
	scx_bpf_put_idle_cpumask(idle);
	if (dst >= scx_bpf_nr_cpu_ids() || !bpf_cpumask_test_cpu(dst, p->cpus_ptr))
		return;
	t->promote = dst + 1;
	scx_bpf_task_set_slice(p, 0);
}

void BPF_STRUCT_OPS(cortex_running, struct task_struct *p)
{
	struct task_ctx *t = tctx_get(p);
	struct cpu_run *r;
	s32 cpu;

	if (!t)
		return;
	t->run_at = scx_bpf_now();
	t->fresh = 0;
	t->due = 0;
	/* stolen by, or moved to, another LLC: join that one's pack */
	cpu = scx_bpf_task_cpu(p);
	if (t->pack != llc_of(cpu) + 1) {
		pack_leave(t);
		pack_join(t, llc_of(cpu), p->scx.weight, 0);
	}

	r = cpu_run_get();
	if (r) {
		r->req = task_req(t);
		r->deadline = task_deadline(p, t);
		r->since = bpf_ktime_get_ns();
	}
}

void BPF_STRUCT_OPS(cortex_stopping, struct task_struct *p, bool runnable)
{
	struct task_ctx *t = tctx_get(p);
	struct cpu_run *r;

	if (t)
		account(p, t, scx_bpf_now());

	/*
	 * The CPU may go idle or run a task of another class next, and neither
	 * calls running(): until one of ours does, there is nothing to preempt.
	 */
	r = cpu_run_get();
	if (r)
		r->req = 0;
}

/*
 * @t, which is asleep or about to be, owes what its dead children left it, up
 * to the most any task may owe.
 */
static void take_bill(struct task_ctx *t)
{
	u32 w = t->pw ? t->pw : 1;
	u64 owed;

	owed = __sync_lock_test_and_set(&t->owed, 0);
	t->lag = vclamp(t->lag - (s64)(owed * NICE0_WEIGHT / w), lag_limit(w));
}

/* Is it a child @p forked that wakes it, by dying? */
static bool woken_by_child(const struct task_struct *p)
{
	struct task_struct *cur = bpf_get_current_task_btf();
	struct task_ctx *c;

	if (!(cur->flags & PF_EXITING))
		return false;
	c = tctx_get(cur);
	return c && c->forker == p->pid;
}

/* what a task may owe and still run right away when its dying child wakes it */
#define REAP_GRACE_NS		1000000ULL

/* Runnable again: join the pack of the LLC it is placed in. */
void BPF_STRUCT_OPS(cortex_runnable, struct task_struct *p, u64 enq_flags)
{
	struct task_ctx *t = tctx_get(p);
	u64 grace = 0;

	if (!t)
		return;
	if (enq_flags & SCX_ENQ_WAKEUP) {
		u64 slp = slept_ns(t, scx_bpf_now());

		t->slp_avg += ((s64)slp - (s64)t->slp_avg) / 8;
	}
	pack_leave(t);
	if (enq_flags & SCX_ENQ_WAKEUP) {
		/*
		 * A shell that forks a tool and waits for it owes the 50 us the
		 * fork took, and next to many CPU hogs V takes milliseconds to
		 * make up for that. So let it owe a little when its dying child
		 * wakes it, but not if it owes for other children: then a fork
		 * loop would always run on credit.
		 *
		 * A child sends its bill once it is off the CPU, and its parent
		 * may be asleep again by then: at any other wakeup, count it as
		 * if it had been there in time.
		 */
		if (woken_by_child(p))
			grace = t->billed ? 0 : REAP_GRACE_NS;
		else if (READ_ONCE(t->owed))
			take_bill(t);
	}
	t->due = pack_join(t, llc_of(scx_bpf_task_cpu(p)), p->scx.weight, grace) &&
		 (enq_flags & SCX_ENQ_WAKEUP);
}

/*
 * @t goes to sleep, or dies. Dying, it leaves the CPU time it has not paid
 * for to the task that forked it, or a loop of short children would get theirs
 * for free: at most what it ran since it last slept, as the debit at fork was
 * never CPU time. Going to sleep, it takes on what its dead children left it,
 * and pays that off while it sleeps like any debt. Not when it wakes: it has
 * the child's result to handle then.
 */
static void settle_children(const struct task_struct *p, struct task_ctx *t)
{
	u32 w = t->pw ? t->pw : 1;
	u64 owed;

	if (p->flags & PF_EXITING) {
		owed = t->lag < 0 ? (u64)-t->lag * w / NICE0_WEIGHT : 0;
		t->bill = owed < t->run_now ? owed : t->run_now;
		return;
	}
	t->billed = READ_ONCE(t->owed) != 0;
	if (t->billed)
		take_bill(t);
}

void BPF_STRUCT_OPS(cortex_quiescent, struct task_struct *p, u64 deq_flags)
{
	struct task_ctx *t;
	u64 now;

	t = tctx_get(p);
	if (!t)
		return;
	pack_leave(t);
	if (!(deq_flags & SCX_DEQ_SLEEP))
		return;
	t->prepaid = 0;
	settle_children(p, t);
	t->run_avg += ((s64)t->run_now - (s64)t->run_avg) / 8;
	t->run_now = 0;

	/* the burst is over: this is the label its prediction waited for */
	now = scx_bpf_now();
	if (t->burst_ns)
		finish_burst(p, t, t->burst_ns, now);
	t->burst_ns = 0;
	t->sleep_at = now;
	t->need_pred = 1;
	t->promote = 0;
}

void BPF_STRUCT_OPS(cortex_enable, struct task_struct *p)
{
	struct task_ctx *t = tctx_get(p);

	if (!t)
		return;
	t->credit = t->forked ? fork_debit_ns : 0;
	t->prepaid = t->forked;
	t->fresh = t->forked;
	t->pw = p->scx.weight ? p->scx.weight : 1;
	t->lag = -(s64)(t->credit * NICE0_WEIGHT / t->pw);
	t->pack = 0;
	t->pend = 0;
	t->left_pack = 0;
	t->sleep_at = scx_bpf_now();
	t->need_pred = 1;
}

s32 BPF_STRUCT_OPS(cortex_init_task, struct task_struct *p,
		   struct scx_init_task_args *args)
{
	struct task_ctx *t, *parent;

	t = bpf_task_storage_get(&task_ctxs, p, 0,
				 BPF_LOCAL_STORAGE_GET_F_CREATE);
	if (!t)
		return -ENOMEM;

	nn_hist_init(&t->hist);
	/*
	 * A new thread starts from its creator's burst history, but not from
	 * its track record: with no history of its own, the network's learned
	 * priors (F_FRESH) are the better bet, and nn_pick() falls back for the
	 * task if they prove wrong.
	 */
	if (args->fork) {
		parent = tctx_get(bpf_get_current_task_btf());
		if (parent) {
			t->hist = parent->hist;
			t->hist.err_nn = 0;
			t->hist.err_ewma = 0;
			t->hist.nr = 0;
		}
	}
	t->forked = args->fork;
	t->forker = args->fork ? bpf_get_current_task_btf()->pid : 0;
	t->need_pred = 1;
	return 0;
}

void BPF_STRUCT_OPS(cortex_exit_task, struct task_struct *p,
		    struct scx_exit_task_args *args)
{
	struct task_ctx *t = tctx_get(p), *ft;
	struct task_struct *forker;

	if (!t || !t->bill || !t->forker)
		return;
	forker = bpf_task_from_pid(t->forker);
	if (!forker)
		return;
	ft = tctx_get(forker);
	if (ft)
		__sync_fetch_and_add(&ft->owed, t->bill);
	bpf_task_release(forker);
}

static s32 init_fast_cpumask(void)
{
	struct bpf_cpumask *mask;
	s32 cpu;

	mask = bpf_cpumask_create();
	if (!mask)
		return -ENOMEM;
	bpf_for(cpu, 0, MAX_CPUS) {
		if (cpu >= scx_bpf_nr_cpu_ids())
			break;
		if (cpu_fast[cpu])
			bpf_cpumask_set_cpu(cpu, mask);
	}
	mask = bpf_kptr_xchg(&fast_cpumask, mask);
	if (mask)
		bpf_cpumask_release(mask);
	return 0;
}

/*
 * No ops.cpu_online/cpu_offline on purpose: an offline CPU stops calling
 * ops.dispatch(), so tasks queued on its runqueue but waiting in an LLC queue
 * could keep it from ever emptying and hang the hotplug (and suspend).
 * Without the callbacks the kernel unloads the scheduler on hotplug and the
 * loader reloads it, keeping the learned weights.
 */
s32 BPF_STRUCT_OPS_SLEEPABLE(cortex_init)
{
	s32 ret;
	u32 i;

	/* userspace may have loaded weights saved by an earlier run */
	if (!model.ready)
		nn_init(&model, (u64)bpf_get_prandom_u32() << 32 |
				bpf_get_prandom_u32());

	bpf_for(i, 0, nr_llcs) {
		if (i >= MAX_LLCS)
			break;
		ret = scx_bpf_create_dsq(i, -1);
		if (!ret)
			ret = scx_bpf_create_dsq(WAITQ(i), -1);
		if (ret)
			return ret;
	}
	bpf_for(i, 0, MAX_CPUS) {
		if (i >= scx_bpf_nr_cpu_ids())
			break;
		llc_cpus[llc_of(i) & (MAX_LLCS - 1)]++;
	}
	return init_fast_cpumask();
}

void BPF_STRUCT_OPS(cortex_exit, struct scx_exit_info *ei)
{
	UEI_RECORD(uei, ei);
}

SCX_OPS_DEFINE(cortex_ops,
	       .select_cpu		= (void *)cortex_select_cpu,
	       .enqueue			= (void *)cortex_enqueue,
	       .dispatch		= (void *)cortex_dispatch,
	       .tick			= (void *)cortex_tick,
	       .runnable		= (void *)cortex_runnable,
	       .running			= (void *)cortex_running,
	       .stopping		= (void *)cortex_stopping,
	       .quiescent		= (void *)cortex_quiescent,
	       .enable			= (void *)cortex_enable,
	       .init_task		= (void *)cortex_init_task,
	       .exit_task		= (void *)cortex_exit_task,
	       .init			= (void *)cortex_init,
	       .exit			= (void *)cortex_exit,
	       .name			= "cortex");
