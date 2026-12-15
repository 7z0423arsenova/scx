/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Copyright (c) 2026 Arsenova <arsenova@a7snv.com>
 *
 * Types and constants shared by the BPF scheduler and its loader.
 */
#ifndef __INTF_H
#define __INTF_H

#ifndef __VMLINUX_H__
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef signed char s8;
typedef signed short s16;
typedef signed int s32;
typedef signed long long s64;
#endif

enum consts {
	MAX_CPUS = 1024,
	MAX_LLCS = 64,

	/* the ring of sampled bursts userspace prints with --verbose */
	NR_SAMPLES = 64,
	SAMPLE_EVERY = 1024,
};

enum cortex_mode {
	MODE_LEARN = 0,		/* predict with the network, keep learning */
	MODE_FROZEN = 1,	/* predict with the network, stop learning */
	MODE_EWMA = 2,		/* act on the exponential average, learn alongside */
	MODE_OFF = 3,		/* act on the average, never run the network */
};

/*
 * The network's shape. NN_HID can be changed at build time; a weight file
 * records it, and one of another shape is not loaded.
 */
#define NN_IN		12
#ifndef NN_HID
#define NN_HID		8
#endif

/* The shape as userspace sees it, also when NN_HID comes from the command line. */
enum nn_shape {
	NN_SHAPE_IN = NN_IN,
	NN_SHAPE_HID = NN_HID,
};

struct nn_model {
	s32 w1[NN_HID][NN_IN];	/* input -> hidden, Q24 */
	s32 w2[NN_HID];		/* hidden -> output, Q24 */
	s32 w0[NN_IN];		/* input -> output (the linear path), Q24 */
	u32 ready;		/* set once initialized or loaded */
	u32 age;		/* weight updates so far, saturating */
};

/* Per-CPU counters, summed by userspace. Errors are |z| sums in Q16. */
struct cortex_stats {
	u64 nr_burst;		/* bursts that ended with a prediction to score */
	u64 nr_infer;		/* ... of which the network was run for */
	u64 nr_learn;		/* ... of which the network learned from */
	u64 nr_easy;		/* ... skipped because the error was in the dead zone */
	u64 nr_busy;		/* ... skipped because the CPU learned too recently */
	u64 nr_update;		/* batched weight updates */
	u64 nr_pick_nn;		/* predictions acted on that came from the network */
	u64 err_nn;
	u64 err_ewma;
	u64 err_pick;
	u64 nr_direct;		/* wakeups placed straight on an idle CPU */
	u64 nr_fast;		/* ... of which on a fast CPU because they run long */
	u64 nr_queued;		/* tasks queued on an LLC queue */
	u64 nr_affine;		/* dispatches that took a cache-warm task over the head */
	u64 nr_steal;		/* dispatches from another LLC's queue */
	u64 nr_preempt;		/* wakeup preemptions */
	u64 nr_keep;		/* slices refilled because no queued task was due */
	u64 nr_promote;		/* long-running tasks moved up to an idle fast CPU */
	u64 nr_chunk;		/* bursts cut at the cap */
	u64 nr_kthread;		/* per-CPU kthread wakeups run next */
	u64 nr_handoff;		/* synchronous wakeups queued on the waker's CPU */
};

struct cortex_sample {
	u64 seq;
	u64 actual_ns;
	u64 nn_ns;
	u64 ewma_ns;
	u32 pid;
	u32 used_nn;
	char comm[16];
};

#endif /* __INTF_H */
