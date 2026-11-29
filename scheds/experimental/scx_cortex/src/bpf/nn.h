/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Copyright (c) 2026 Arsenova <arsenova@a7snv.com>
 *
 * nn.h - a small fixed-point neural network that learns online.
 *
 * The scheduler uses it to predict how long a task will run before it blocks
 * again, its next CPU burst. When the burst ends, its real length is the label
 * the network learns from, so it trains on the scheduler's own observations:
 * no offline data, and no userspace in the loop.
 *
 * BPF has no FPU, so everything is integer:
 *
 *   inputs, activations, output   Q16 in s32   1.0 == 1 << 16
 *   weights                       Q24 in s32   1.0 == 1 << 24
 *   gradient sums                 Q32 in s64
 *
 * Input 0 is the constant 1, so column 0 of w1 is the hidden bias and w0[0]
 * the output bias. There are NN_HID leaky-ReLU hidden units and one linear
 * output, plus a linear path from the inputs straight to the output ("wide
 * and deep"), so linear rules such as "next = the one before last" don't use
 * up hidden units. The output is a correction to the classic exponential
 * average of the burst length:
 *
 *   y = x[F_EWMA] + w0 . x + w2 . h
 *
 * w0 and w2 start at zero, so a fresh model is that textbook predictor, and
 * the network only learns where the textbook is wrong. Each task also keeps
 * score of both predictors and is scheduled by whichever has been more
 * accurate for it lately (a tournament, as in a combining branch predictor),
 * so learning can't leave a task the average predicts well worse off.
 *
 * Times are learned in log space: z(ns) = (log2(ns) - 17) / 4, clamped to
 * [-2, 2], which spans 512ns .. 33.5ms. An error of 0.25 in z is a factor of 2.
 */
#ifndef __CORTEX_NN_H
#define __CORTEX_NN_H

#include "intf.h"

#ifndef __always_inline
#define __always_inline inline __attribute__((always_inline))
#endif

#define NN_BATCH	8	/* samples a CPU sums before it updates the weights */

#define NN_ONE		(1 << 16)		/* 1.0, Q16 */
#define NN_WONE		(1 << 24)		/* 1.0, Q24 */
#define NN_WMAX		(8 * NN_WONE)		/* weights are clamped to +-8 */
#define NN_PRE_MAX	(32 * NN_ONE)		/* hidden pre-activation clamp */
#define NN_Y_MAX	(8 * NN_ONE)		/* raw output clamp */
#define NN_Z_MAX	(2 * NN_ONE)		/* inputs and targets: [-2, 2] */
#define NN_HUBER	(NN_ONE / 2)		/* errors beyond 4x count linearly */

#define NN_Z_MID	(17 << 16)		/* bursts: z = 0 at 2^17ns ~ 131us */
#define NN_GAP_MID	(22 << 16)		/* sleeps and gaps: 0 at ~4.2ms */
#define NN_LOG2_100	435410			/* log2(100) in Q16; nice 0 */
#define NN_CAP_NS	(1ULL << 25)		/* z = 2; longer bursts are cut */

enum nn_feature {
	F_BIAS,		/* constant 1 */
	F_LAST,		/* z of the last burst */
	F_PREV,		/* z of the burst before that */
	F_EWMA,		/* exponential average of z, alpha 1/2 (the base) */
	F_SLOW,		/* exponential average of z, alpha 1/16 */
	F_SLEEP,	/* how long the task slept before this burst */
	F_SLEEP_DEV,	/* ... compared with how long it usually sleeps */
	F_WEIGHT,	/* log2(weight / 100) / 4: the nice level */
	F_SYNC,		/* +1 if the waker said it is about to sleep */
	F_WAKER,	/* the waker's average burst (0 if unknown) */
	F_WAKES,	/* how often this task wakes other tasks */
	F_FRESH,	/* +1 for a new task, down to -1 after 4 bursts */
	NR_FEATURES,
};

_Static_assert(NR_FEATURES == NN_IN, "one input per feature");

/* A task's burst history and track record. All z values, Q16. */
struct nn_hist {
	s32 last;
	s32 prev;
	s32 ewma;
	s32 slow;
	s32 sleep_avg;		/* average sleep, in gap z */
	s32 wake_gap;		/* average gap between its wakeups of others */
	s32 err_nn;		/* recent mean |error| of the network ... */
	s32 err_ewma;		/* ... and of the exponential average */
	u32 nr;			/* bursts seen, saturating */
	u32 pad;
};

/* What a prediction saw and computed, kept until its label arrives. */
struct nn_cache {
	s32 x[NN_IN];
	s32 h[NN_HID];
	s32 y;			/* the network's raw output */
	s32 pick;		/* the z the scheduler acted on */
};

/* Gradient sums, one per CPU, applied every NN_BATCH samples. */
struct nn_grad {
	s64 w1[NN_HID][NN_IN];
	s64 w2[NN_HID];
	s64 w0[NN_IN];
	u32 n;
	u32 pad;
};

/* What a wakeup tells the network besides the task's history. */
struct nn_wakeup {
	u64 sleep_ns;
	u32 weight;
	s32 waker;		/* the waker's ewma, 0 when unknown */
	s32 wake_gap;		/* gap z of this task's own waking of others */
	u32 sync;
};

static __always_inline s64 nn_clamp(s64 v, s64 lo, s64 hi)
{
	return v < lo ? lo : v > hi ? hi : v;
}

static __always_inline s64 nn_abs(s64 v)
{
	return v < 0 ? -v : v;
}

/* floor(log2(v)) for v > 0 */
static __always_inline u32 nn_msb32(u32 v)
{
	u32 shift, r;

	r = (v > 0xffff) << 4; v >>= r;
	shift = (v > 0xff) << 3; v >>= shift; r |= shift;
	shift = (v > 0xf) << 2; v >>= shift; r |= shift;
	shift = (v > 0x3) << 1; v >>= shift; r |= shift;
	r |= (v >> 1);
	return r;
}

/* log2(v) in Q16, within ~0.01 of the real value; log2(0) is taken as 0 */
static __always_inline s32 nn_log2(u64 v)
{
	u32 hi = v >> 32;
	u32 n = hi ? 32 + nn_msb32(hi) : nn_msb32((u32)v);
	u64 m;

	if (!v)
		return 0;
	/* v = 2^n * (1 + m): m is the 16 bits below the leading one */
	if (n >= 16)
		m = (v >> (n - 16)) & 0xffff;
	else
		m = (v << (16 - n)) & 0xffff;
	/* log2(1 + m) ~= m + 0.3399 m (1 - m) */
	m += ((m * (NN_ONE - m)) >> 16) * 22273 >> 16;
	return (s32)((n << 16) + m);
}

/* 2^(e / 2^16) as an integer, for e >= 0 */
static __always_inline u64 nn_exp2(s32 e)
{
	u64 n, f;

	if (e < 0)
		return 1;
	n = (u32)e >> 16;
	f = (u32)e & 0xffff;
	if (n > 40)
		n = 40;
	/* 2^f ~= 1 + f - 0.3431 f (1 - f) */
	f = NN_ONE + f - (((f * (NN_ONE - f)) >> 16) * 22489 >> 16);
	return n >= 16 ? f << (n - 16) : f >> (16 - n);
}

/* burst length -> z */
static __always_inline s32 nn_z(u64 ns)
{
	return nn_clamp((s64)(nn_log2(ns) - NN_Z_MID) >> 2, -NN_Z_MAX, NN_Z_MAX);
}

/* sleep or gap length -> z, on a scale centred on ~4ms */
static __always_inline s32 nn_gap_z(u64 ns)
{
	return nn_clamp((s64)(nn_log2(ns) - NN_GAP_MID) >> 2, -NN_Z_MAX,
			NN_Z_MAX);
}

/* z -> burst length */
static __always_inline u64 nn_unz(s32 z)
{
	z = nn_clamp(z, -NN_Z_MAX, NN_Z_MAX);
	return nn_exp2(NN_Z_MID + z * 4);
}

static __always_inline void nn_hist_init(struct nn_hist *hs)
{
	__builtin_memset(hs, 0, sizeof(*hs));
	hs->wake_gap = NN_Z_MAX;	/* wakes nobody */
}

/* Record a finished burst (as z) in the task's history. */
static __always_inline void nn_hist_push(struct nn_hist *hs, s32 z)
{
	hs->prev = hs->last;
	hs->last = z;
	hs->ewma = (hs->ewma + z) >> 1;
	hs->slow += (z - hs->slow) >> 4;
	if (hs->nr < 255)
		hs->nr++;
}

/* The task woke another task, @gap_ns after it last did. */
static __always_inline void nn_hist_woke(struct nn_hist *hs, u64 gap_ns)
{
	hs->wake_gap += (nn_gap_z(gap_ns) - hs->wake_gap) >> 2;
}

/* The network's prediction as the scheduler can use it. */
static __always_inline s32 nn_out(const struct nn_cache *c)
{
	return nn_clamp(c->y, -NN_Z_MAX, NN_Z_MAX);
}

/* Score both predictors for this task against @target (averages, 1/8). */
static __always_inline void nn_track(struct nn_hist *hs,
				     const struct nn_cache *c, s32 target)
{
	s32 en = nn_abs(nn_out(c) - target);
	s32 ee = nn_abs(c->x[F_EWMA] - target);

	hs->err_nn += (en - hs->err_nn) >> 3;
	hs->err_ewma += (ee - hs->err_ewma) >> 3;
}

/* The z to act on: the network's, unless the average has done better. */
static __always_inline s32 nn_pick(const struct nn_hist *hs,
				   struct nn_cache *c)
{
	c->pick = hs->err_nn <= hs->err_ewma ? nn_out(c) : c->x[F_EWMA];
	return c->pick;
}

static __always_inline void nn_features(s32 *x, struct nn_hist *hs,
					const struct nn_wakeup *w)
{
	s64 lw = nn_log2(w->weight ? w->weight : 1) - NN_LOG2_100;
	s32 sleep = nn_gap_z(w->sleep_ns);
	u32 nr = hs->nr < 4 ? hs->nr : 4;

	x[F_BIAS] = NN_ONE;
	x[F_LAST] = hs->last;
	x[F_PREV] = hs->prev;
	x[F_EWMA] = hs->ewma;
	x[F_SLOW] = hs->slow;
	x[F_SLEEP] = sleep;
	x[F_SLEEP_DEV] = nn_clamp(sleep - hs->sleep_avg, -NN_Z_MAX, NN_Z_MAX);
	x[F_WEIGHT] = nn_clamp(lw >> 2, -NN_Z_MAX, NN_Z_MAX);
	x[F_SYNC] = w->sync ? NN_ONE : -NN_ONE;
	x[F_WAKER] = w->waker;
	x[F_WAKES] = w->wake_gap;
	x[F_FRESH] = (s32)(((4 - nr) * NN_ONE) >> 1) - NN_ONE;

	/* a wakeup from a real sleep updates what "usual" is */
	if (w->sleep_ns)
		hs->sleep_avg += (sleep - hs->sleep_avg) >> 3;
}

/* Run the network on c->x; fills c->h and c->y. */
static __always_inline void nn_forward(const struct nn_model *m,
				       struct nn_cache *c)
{
	s64 acc, out = 0;
	int i, j;

	for (i = 0; i < NN_IN; i++)
		out += (s64)m->w0[i] * c->x[i];
	for (j = 0; j < NN_HID; j++) {
		acc = 0;
		for (i = 0; i < NN_IN; i++)
			acc += (s64)m->w1[j][i] * c->x[i];
		acc = nn_clamp(acc >> 24, -NN_PRE_MAX, NN_PRE_MAX);
		c->h[j] = acc > 0 ? acc : acc >> 3;	/* leaky ReLU, 1/8 */
		out += (s64)m->w2[j] * c->h[j];
	}
	c->y = nn_clamp(c->x[F_EWMA] + (out >> 24), -NN_Y_MAX, NN_Y_MAX);
}

/*
 * Add the gradient of the Huber loss between the usable prediction and
 * @target to @g, using the current output weights. The loss is taken after
 * clamping to [-2, 2]: when the label sits at a bound (a burst cut at
 * NN_CAP_NS), predicting past it is already right.
 */
static __always_inline void nn_backward(const struct nn_model *m,
					struct nn_grad *g,
					const struct nn_cache *c, s32 target)
{
	s32 err = nn_out(c) - target;
	s64 d = nn_clamp(err, -NN_HUBER, NN_HUBER), dh;
	int i, j;

	for (i = 0; i < NN_IN; i++)
		g->w0[i] += d * c->x[i];
	for (j = 0; j < NN_HID; j++) {
		g->w2[j] += d * c->h[j];
		/* a pre-activation clamped at +-NN_PRE_MAX has no gradient */
		if (c->h[j] >= NN_PRE_MAX || c->h[j] <= -(NN_PRE_MAX >> 3))
			continue;
		dh = (d * m->w2[j]) >> 24;
		if (c->h[j] <= 0)
			dh >>= 3;
		for (i = 0; i < NN_IN; i++)
			g->w1[j][i] += dh * c->x[i];
	}
	g->n++;
}

static __always_inline s32 nn_step(s32 w, s64 *acc, u32 shift)
{
	s64 d = (*acc + (1LL << (shift - 1))) >> shift;

	*acc = 0;
	return nn_clamp((s64)w - d, -NN_WMAX, NN_WMAX);
}

/*
 * Apply and clear the summed gradient. The learning rate is 2^-lr_shift per
 * sample. Several CPUs may do this at once without a lock (Hogwild!): a lost
 * update only drops one CPU's batch, it can't corrupt a weight.
 */
static __always_inline void nn_apply(struct nn_model *m, struct nn_grad *g,
				     u32 lr_shift)
{
	u32 shift = 8 + lr_shift;	/* Q32 sum -> Q24 step */
	int i, j;

	for (j = 0; j < NN_HID; j++) {
		for (i = 0; i < NN_IN; i++)
			m->w1[j][i] = nn_step(m->w1[j][i], &g->w1[j][i], shift);
		m->w2[j] = nn_step(m->w2[j], &g->w2[j], shift);
	}
	for (i = 0; i < NN_IN; i++)
		m->w0[i] = nn_step(m->w0[i], &g->w0[i], shift);
	g->n = 0;
}

/* Hidden weights uniform in [-0.5, 0.5), output weights zero. */
static __always_inline void nn_init(struct nn_model *m, u64 seed)
{
	u64 r = seed | 1;
	int i, j;

	for (j = 0; j < NN_HID; j++) {
		for (i = 0; i < NN_IN; i++) {
			r ^= r << 13;
			r ^= r >> 7;
			r ^= r << 17;
			m->w1[j][i] = (s32)(r >> 40) - NN_WONE / 2;
		}
		m->w2[j] = 0;
	}
	for (i = 0; i < NN_IN; i++)
		m->w0[i] = 0;
	m->ready = 1;
}

#endif /* __CORTEX_NN_H */
