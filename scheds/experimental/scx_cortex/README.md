# scx_cortex

A scheduler that predicts how long each task will run before it blocks again,
its next CPU burst, with a small neural network that learns online inside the
BPF program. The prediction sets the task's place in line, its time slice, the
CPU it runs on and whether it may preempt another task.

## Overview

The scheduler knows the one thing a scheduler most lacks, how long a task is
about to run, only by guessing. The textbook guess is an exponential average
of past bursts. It misses patterns: bursts that alternate long and short, that
depend on how long the task slept or on who woke it, that are short in a
request/response pair and long otherwise, or the first burst of a new task.

When a task wakes up, a fixed-point network (`src/bpf/nn.h`) predicts the
burst from the task's burst history, its sleep, its weight, the waker's own
bursts and how often the task wakes others. The network's output corrects the
exponential average, and its correction weights start at zero, so a fresh
model is the textbook predictor. Each task keeps score of both and is
scheduled by whichever has been more accurate for it lately.

When the burst ends, its length is the label. The network learns only from
bursts it got wrong by more than a margin (`--dead-zone`), as perceptron
branch predictors and set-membership filters do, and each CPU sums its
gradients and applies them every 8 samples without a lock. No userspace is in
the loop; the loader only saves and restores the weights.

The prediction is the request of an EEVDF-style virtual deadline:

```
req      = max(predicted burst, CPU time used so far in this burst)
deadline = vruntime + req / weight
slice    = clamp(2 * req, slice_min, slice_max)
```

A task predicted to run briefly goes first. A burst that outlives its
prediction only gets a later deadline and a longer slice, so a wrong
prediction costs at most what the burst has already shown.

The prediction also places tasks:

- A waking task goes to an idle CPU if there is one. Where CPUs differ in
  speed, a task predicted to run long prefers a fast one, and one that keeps
  running on a slow CPU moves up when a fast CPU goes idle.
- A synchronous wakeup where both ends are predicted to be brief, like a
  request and its response, is queued on the waker's CPU, which the waker is
  about to leave.
- Otherwise the task is queued on its LLC's queue in deadline order. A CPU
  that runs out of work takes the earliest deadline, unless that is a CPU hog
  that ran elsewhere: then a task due within a slice of it whose cache is
  still warm there goes first, so CPU hogs stop trading CPUs at every slice.
- A waking task predicted to be at least 4x shorter than the task its LLC
  runs longest preempts that one when no CPU is idle.

The network matters most where a task has no history of its own: a process
just forked inherits its parent's average, which says little about it, while
the network learns what new tasks usually run like. For tools that coding
agents fork and wait on, that cut the tail latency of a tool call by an
order of magnitude compared with scheduling on the average alone.

## Typical Use Cases

Desktops and laptops running interactive work next to CPU-intensive work:
games, audio and video, a browser, while a build runs. Workloads whose burst
lengths follow patterns benefit the most from the network.

## Production Ready?

No. This is an experiment.

## Limitations

- cgroup CPU controls (`cpu.weight`, `cpu.max`) are not enforced.
- Nice levels are honoured more strictly than by EEVDF above 0 (on one CPU,
  nice 0 against nice 10 gets about 20:1 of the CPU, EEVDF about 9:1), and
  below 0 they only order the queue: at the end of its slice a task always
  gives way to a queued nice-0 task, so no task waits more than a slice behind
  a CPU hog of any priority.
- Ordering by predicted burst favours tasks that block often. In a message
  passing benchmark (`perf bench sched messaging`), consumers then run as
  soon as one message arrives, and the scheduler switches tasks more often
  than one that lets them batch.
- CPU hotplug unloads the scheduler; the loader reloads it with the learned
  weights.

## Statistics

`--stats 1` prints, every second, how accurate the network (`nn`), the
exponential average (`ewma`) and the predictions acted on (`used`) were, as
mean error factors, and how tasks were placed. `-v` also prints sampled bursts
and, every 30 seconds, how much each input moves the network's output.
