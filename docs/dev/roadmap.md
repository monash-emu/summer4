# Roadmap — the next step, and how to run it

**This file is the authoritative record of where the work has got to.** The
coverage ledger says what summer4 *can do*; this file says what to *do next*.
A new session that is told only "next step" should be able to start work from
this page alone.

```{admonition} Contract for anyone finishing a step
:class: important

1. The *Current position* block names exactly one step. It is the only place
   that records position; nothing else on this site should claim to.
2. Statuses are exactly `done`, `in-progress`, `next`, `planned` or `blocked`.
   Nothing else parses.
3. Finishing a step means committing the handoff **on the step's own branch**,
   so it merges with the work. A step that lands without its handoff has left
   the next worker with nothing.
4. Run `pixi run roadmap` after editing. `tests/test_roadmap.py` fails if a
   status is misspelled, if the current step is missing or ambiguous, if a step
   cites a plan file that does not exist, or if a step section is incomplete.
```

## How to run a step

Follow this exactly. It assumes you know nothing about the project.

1. Read the **Current position** block below. It names one step number.
2. Jump to that step's `## Step N` section. **Present its *Summary* to the user
   before doing anything else** — three or four sentences covering what the step
   ships, which branch it lands on, and what it closes. Then begin; you do not
   need approval to start, but stop and ask if the summary names an open
   question.
3. Read everything under *Read first*, in the order listed. `AGENTS.md` is
   always first and is not optional.
4. Cut the branch named in the step table, from the branch named in *Cut from*.
   Copy the step's plan onto the branch under `plans/` if it is not already
   there (`pixi run check-branch` fails a feature branch with no plan).
5. Do the work under *Do*, following the plan section it cites. **Where *Do*
   contradicts the cited plan, *Do* wins** — plans under `plans/` are immutable
   history, so corrections made since they were written live here, in
   [Corrections to committed plans](#corrections-to-committed-plans).
6. Run every command under *Exit checks*. All of them must pass.
7. Open a PR into the branch named in *Merges into*. Put the user-gate checklist
   in the body: every notebook the step ships or unblocks, and the claim to
   check in each. **The notebooks are a blocking manual sign-off** — the branch
   is not merged until the user has run them (`pixi run notebook`). Each gate
   notebook is an **acceptance** notebook: it explains the claim, and for each
   section gives a *What to check* box attached to a titled plot or a displayed
   object. An assertion is not user acceptance; the claim's assertions live in
   `tests/`. (This replaces the older "a titled plot and an assertion of the
   same claim" wording; notebooks 22 and 24 are the signed-off examples.)
8. Make the *Handoff* commit last, on this branch, before the merge. It is one
   commit, `Hand off after step N: <slug>.`, and it does four things:

   - sets step N's status to `done` in the step table, and adds a line
     `**Landed:** <branch>, PR #<n>, <date>.` to the top of step N's section
     (the checker requires it, so a done step can always be traced to its PR);
   - sets step N+1 to `next` and rewrites the *Current position* block;
   - adds a `### What the previous worker left you` section to step N+1 —
     deviations from the plan, anything deferred, every `futureplans/` note
     written, and anything that turned out to be untrue;
   - moves any ledger rows the step closed, in this same commit.

Two conventions that are easy to get wrong:

- **Ledger rows move in the same commit as the code that moves them.** Both
  `docs/evaluation/coverage-ledger.md` and `docs/evaluation/tb-ports.md`, then
  `pixi run coverage-write` and `pixi run coverage`.
- **Notebook numbering is first-come.** Where a step names a notebook number,
  that number assumes the default order below. If an earlier-numbered slot has
  been taken by a step that landed out of order, use the next free two-digit
  prefix and correct this file in the same commit.

## Running a step with tiered workers

Steps that carry a `### Worker` section (31 onward) are run this way. The plan behind it is
`plans/unified-lazy-idiom.plan.md` (*Execution model*). Haiku is used where a step is clearly
defined, and the tier steps up only when an independent checker fails the work.

**All coding is delegated to Claude worker subagents.** Every change a step makes to source,
tests, notebooks or docs content is written by a worker subagent: `Agent(model="haiku")` or
`Agent(model="sonnet")`, with a fresh context. It is never written by the orchestrator. Steps
31–35 and 46–47 were run with Cursor implementers; their *Landed* and *Worker* lines record that
and are left as they were. Claude has three roles:

- **orchestrator**: summary, branch, briefs, checks, commits, PR, handoff and roadmap edits;
- **worker**: implements the step from the brief;
- **checker**: read-only review.

**Tier map.** A step's `### Worker` tier names the implementer:

| Tier | Use it for | Implementer |
|---|---|---|
| haiku | clearly defined tasks: the plan names the files, the spellings and the tests | `Agent(model="haiku")` |
| sonnet | anything else: design choices, cross-cutting refactors, typing work | `Agent(model="sonnet")` |

There is no opus implementer. When in doubt about a step's tier, use sonnet.

The session told "next step" is the **orchestrator**. It may run on any model, and it writes no
step code itself.

1. **Present the step's *Summary*** to the user before any tool use, as in
   [How to run a step](#how-to-run-a-step).
2. **Cut the branch** from *Cut from*, and record the base SHA.
3. **Delegate the implementation to a worker subagent.**
   - Write the brief to `.delegations/briefs/step-N-<tier>.md` (`.delegations/` is gitignored),
     then pass its contents as the worker's prompt. The worker sees none of the conversation, so
     the brief is self-contained:

     > You are implementing roadmap step N of summer4, in the checkout at `<repo path>`, on branch
     > `<branch>` (already checked out). Read `AGENTS.md`, then `docs/dev/roadmap.md` § Step N
     > (*What the previous worker left you*, *Read first*, *Do*, *Files*), then
     > the plan the step's *Read first* names, § Step N (`plans/unified-lazy-idiom.plan.md` for
     > steps 31–35; `plans/phase-m-revised.plan.md` for steps 36–38, 42–44, 53 and 54). Change only the files the step's *Files* line
     > names, plus its step plan, tests and notebook. Run the targeted pytest files the step names
     > (`pixi run pytest tests/<file>.py -q`), plus `pixi run lint` and `pixi run format-check`.
     > Do not edit the roadmap step table, *Current position* or any *Handoff*. Do not commit,
     > push, or open a PR. Do not delete, skip or loosen an existing test unless the step names
     > that test. End with a WORKER REPORT listing:
     > - the files changed;
     > - the commands you ran and their results;
     > - every deviation from the plan, with the reason.

     On an escalated attempt, append the checker's findings and the `wip/` branch name ("reuse
     what is correct").
   - If the worker stops without a WORKER REPORT, continue it once (`SendMessage` to the same
     agent: "Continue the task; finish with the WORKER REPORT."). A second stop counts as a FAIL.
   - **Verify; don't trust the report.**
     - Read `git diff` yourself.
     - Rerun the targeted tests yourself.
     - Then commit the working tree yourself, excluding `.delegations/`, with a message ending
       `(Claude <tier> worker)`.
   - A step that needs ordered commits (step 35: the characterisation test first) is two
     delegations, with the orchestrator committing after each one.
4. **Run the checks.**
   - Light checks, locally: `lint`, `format-check`, `check-notebooks`, `check-branch`, `coverage`,
     `roadmap`, `composability`.
   - Heavy checks: `pixi run test`, `test-all`, `-e docs docs-strict`.
     - These run on the laptop, never on the shared Mac mini (user, 2026-12-21). The checkout is
       `~/dev/EMU/summer4-main`. Push the branch, then run
       `ssh laptop 'cd ~/dev/EMU/summer4-main && git fetch -q && git checkout -q <branch> && git pull -q --ff-only && PATH=$HOME/.pixi/bin:$HOME/.devq/bin:$PATH devq build -- pixi run <task>'`.
     - If the laptop does not answer, the checks wait; they do not fall back to another machine.
   - A red check counts as a FAIL, with the log as the finding.
5. **Spawn the checker.** It is a Claude subagent: `Agent(model=<checker tier>)`, with a fresh
   context. The checker reviews only; it never edits files. It is one tier above the implementer:
   haiku→sonnet, sonnet→opus. Pass it:
   - the step's roadmap and plan sections;
   - `git diff <base>...HEAD`;
   - the worker's WORKER REPORT;
   - the step's `### Sanity check` list;
   - this instruction:

   > Verify each item by reading code or running the named targeted tests. Also verify:
   > - (a) the changed files are within the step's *Files* line plus `plans/`, `tests/`, the
   >   phase notebook and the docs it names, and nothing under `.delegations/` is committed;
   > - (b) no existing test was deleted, skipped or loosened except those the step names
   >   (`git diff <base>...HEAD -- tests/`);
   > - (c) new tests assert the step's claims, not just execution;
   > - (d) no new `# type: ignore`, `pytest.skip`, `xfail`, bare `except`, or digest keyed on
   >   `id(` outside `_callable_key`;
   > - (e) the notebook section has a *What to check* box, a titled plot or a displayed object, and no asserts;
   > - (f) every deviation in the WORKER REPORT is recorded in the step plan.
   >
   > Reply `VERDICT: PASS` or `VERDICT: FAIL`, then numbered findings, each citing a checklist item
   > and a file:line.

6. **On FAIL, escalate.**
   - Commit the attempt and push it to `wip/<slug>-<tier>`.
   - Run `git reset --hard <base>` on the step branch.
   - After a haiku failure, delegate again to a fresh sonnet worker, with the findings and the wip
     branch.
   - After a sonnet failure, try one more fresh sonnet worker with the findings. If that fails
     too, stop and ask the user.
7. **On PASS, hand off.**
   - Open the PR first, with the user-gate checklist; the `**Landed:**` line needs the PR number.
   - Then make the handoff commit: the standard handoff, plus this line under `**Landed:**`:
     `**Worker:** Claude <tier>; checker <tier>; attempts <n> (<tiers tried>).`
   - **Stop for the user gate.** Do not merge.

Gate notebooks for these steps are **acceptance** notebooks, in the style of notebooks 22 and 24:

- a *What to check* box per section;
- a titled Plotly plot or a displayed object;
- no asserts; the asserts live in `tests/`.

Each step that touches `src/` also has its worker write a short step plan,
`plans/<branch-slug>.plan.md`, so that `check-branch` sees a plan change.
`plans/unified-lazy-idiom.plan.md` itself is never edited after it lands.

## Current position

<!-- roadmap:current -->
| Field | Value |
| --- | --- |
| Step | 28 |
| Status | next |
| Branch | `feat/calib-outputs` |
| Cut from | `main` |
| Last landed | `feat/kiribati-gaps` (PR #84, step 52); `v0.3.0a6` has been released since |
<!-- /roadmap:current -->

## Steps

Phases A–F are sequential. Track G is independent of them and may run at any
time after step 1. Phase H is downstream work in other repositories and needs
only step 2's tag. **Phase I** (steps 22–23) is rate-expression ergonomics: it
is independent of every other phase and of its own two steps' ordering, and may
run at any time from `main`. **Phase J** (steps 24–28) is the composable
calibration workflow toolkit (WP19, `plans/calibration-toolkit.plan.md`). Its
rows close the `CW` block of the {doc}`../evaluation/coverage-ledger`, not
tb-ports rows. **Phase K** (step 29 onward) works through the composability
survey's packages ({doc}`../evaluation/composability`); its rows close `CX`
findings and name `CP` packages. Step 29 (`CP1`) was inserted on 2026-09-28,
after step 27, and lands before step 28; step 30 (`CP2`) was inserted on
2026-09-28 after step 29, also before step 28. Step 46 (`CP3`, step NH2 of
`plans/tb-nh-joint-calibration.plan.md`) was inserted on 2026-10-19, cut from
`main` beside step 31: it lets the workflow stages run on any numpyro model, for
the joint TB natural-history calibration in `monash-emu/tb-nh-joint-calibration`. Step 47
(`CP7`) was inserted on 2026-10-20, cut from `main` after step 46: a NUTS tuning stage
that picks a mass matrix, tree depth, target acceptance and warm-up length for any
`Posterior` from short pilot runs.

**Phases L and M** (steps 31–45) are the staged unification of summer4's lazy
idioms (`plans/unified-lazy-idiom.plan.md`): one way to write rates, derived
outputs and anything else computed from a parameter. **Phase L** (steps 31–35,
`CP5`) is additive bridges and was inserted on 2026-10-14 to land **before
step 28**. **Phase M** (steps 36–44, `CP6`) makes the rate tree the only
expression type and lands **after step 28, before Track G resumes**. Step 45
removes the deprecated doors and stays `blocked` until a release is cut after
step 44. These steps are run with [tiered workers](#running-a-step-with-tiered-workers):
all coding is delegated to Claude worker subagents (haiku or sonnet), and Claude
orchestrates and checks.

**Phase M was revised on 2026-12-21** (`plans/phase-m-revised.plan.md`), after a review of
`main` against the original plan. Steps 36, 37, 38, 42, 43 and 44 now follow the revised plan,
which is written against the code as it stands (steps 40 and 41 landed first, and `OutputExpr`
grew). **Step 53** (`feat/post-solve-vocabulary`) and **step 54**
(`feat/posterior-runs-non-series`) are new. Step 39's remainder moved into step 53, so step 39 is
`done`. All of these are cut from and merge into `integrate/phase-m`; the user signs off notebook
27 once, on that branch's PR into `main` (step 44), instead of one notebook gate per step.
Step 28 is independent of them and keeps its place as the current step.

**Landing order after step 14.** Step numbers are not the landing order here.
The order is fixed as:

```text
14 → 15 → 24 → 25 → 26 → 27 → 29 → 30 → 46 → 47 → 31 → 32 → 33 → 34 → 35 → 48 → 49 → 50 → 28 → 36 → 37 → 38 → 53 → 54 → 42 → 43 → 44 → 16 → 17 → 18 → 19
```

Phase J comes **directly after step 15** and before Track G resumes at step 16.
Steps 24–27 would technically run on step 14 alone, but they are not started
before step 15 lands. Each handoff below names its successor explicitly;
`tests/test_roadmap.py` checks that they agree with this line.
Step 46 is independent of Phases L and M and does not move *Current position*;
the line places it where it was cut. If Phase L steps merge first, whoever
merges step 46 moves it in this line to where it actually landed and fixes the
two handoffs either side.
Step 47 is placed the same way, after step 46.
Step 50 (`feat/multi-model`, multi-model calibration helpers) was cut from `main` on
2026-11-17 while step 28 was current. Like step 46 it does not move *Current position*; the
line places it where it was cut.
Step 51 (`feat/output-requests`, summer2-style output requests) was cut from `main` on
2026-11-19 while step 28 was current, the same way: it does not move *Current position*. It
uses only `OutputSet`'s public surface, so it lands before `CP6` (steps 36-44); step 38 must keep
`tests/test_output_requests.py` green unchanged.
Step 52 (`feat/kiribati-gaps`) was cut from `main` on 2026-11-19, after PR #83, while step 28 was
current, the same way: it does not move *Current position*. It fixes or records the summer4 gaps
found porting the Kiribati TB model (`plans/kiribati-gaps.plan.md`).
**Phase N** (step 48, `feat/clean-surface`, `plans/clean-surface.plan.md`) was inserted on
2026-10-30, after PRs #69–#71 merged and before step 28. It removes the spellings that already
have working replacements, rebuilds the published documentation in the unified idiom only, and
publishes it to GitHub Pages. From then on Phase M deletes each old door in the step that lands
its replacement, so step 45 has nothing left to do and is marked `done` (absorbed).
Step 49 (`feat/runtime-defaults`, `plans/runtime-defaults.plan.md`) was inserted on 2026-11-11,
after step 48 and before step 28. It makes the defaults accurate and fast with nothing to
configure: Tsit5 with an adaptive controller as the default solver, one JAX host device per CPU
core on import, and parallel MCMC chains when the devices allow.

<!-- roadmap:steps -->
| Step | Phase | WP | Branch | Plan | Section | Status | Closes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | WP12 | `chore/merge-flows-stack` | `plans/wp12-release.plan.md` | Step 1 | done | — |
| 2 | A | WP12 | `chore/release-v0.2` | `plans/wp12-release.plan.md` | Step 2 | done | KI23 TM9 |
| 3 | A | WP12 | `chore/downstream-smoke-ci` | `plans/wp12-release.plan.md` | Step 3 | done | — |
| 4 | B | WP13 | `feat/rate-math` | `plans/tb-ports-feature-completeness.plan.md` | 13.1 | done | — |
| 5 | B | WP13 | `feat/table-interp` | `plans/tb-ports-feature-completeness.plan.md` | 13.2 | done | KI6 KI10 KI11 TM4 |
| 6 | B | WP13 | `feat/ageing-sugar` | `plans/tb-ports-feature-completeness.plan.md` | 13.3 | done | KI2 TM3 |
| 7 | C | WP14 | `feat/epi-generalised-foi` | `plans/tb-ports-feature-completeness.plan.md` | 14a | done | — |
| 8 | C | WP14 | `feat/epi-compartment-infectiousness` | `plans/tb-ports-feature-completeness.plan.md` | 14b | done | KI4 KI5 TM5 |
| 9 | D | WP15 | `feat/trace-algebra` | `plans/tb-ports-feature-completeness.plan.md` | 15a | done | — |
| 10 | D | WP15 | `feat/output-sets` | `plans/tb-ports-feature-completeness.plan.md` | 15c | done | KI13 KI14 KI15 KI16 KI17 |
| 11 | E | WP16 | `feat/tb-scale-bench` | `plans/tb-ports-feature-completeness.plan.md` | 16a | done | — |
| 12 | E | WP16 | `feat/solver-safety` | `plans/tb-ports-feature-completeness.plan.md` | 16b | done | KI22 |
| 13 | F | WP10 | `feat/epi-priors-likelihoods` | `plans/tb-ports-feature-completeness.plan.md` | 10.1 | done | — |
| 14 | F | WP10 | `feat/epi-sampling` | `plans/tb-ports-feature-completeness.plan.md` | 10.2 | done | — |
| 15 | F | WP10 | `feat/epi-posterior-runs` | `plans/tb-ports-feature-completeness.plan.md` | 10.3 | done | KI18 KI19 KI20 KI21 TM8 |
| 16 | G | WP17 | `feat/foi-susceptibility` | `plans/wp17-foi-susceptibility.plan.md` | Whole | planned | — |
| 17 | G | WP9 | `feat/contact-survey-data` | `plans/wp9-contact-surveys.plan.md` | Step 17 | planned | — |
| 18 | G | WP9 | `feat/contact-matrix-adaptation` | `plans/wp9-contact-surveys.plan.md` | Step 18 | planned | — |
| 19 | G | WP9 | `docs/textbook-16-19` | `plans/wp9-contact-surveys.plan.md` | Step 19 | planned | — |
| 20 | H | — | *(new repo)* | `plans/tb-macro-summer4-port.plan.md` | Whole | planned | — |
| 21 | H | — | *(new repo)* | `plans/kiribati-tb-summer4-port.plan.md` | Whole | planned | — |
| 22 | I | WP18 | `feat/rate-array-dispatch` | `plans/rate-dispatch-and-defer.plan.md` | Step 22 | done | — |
| 23 | I | WP18 | `feat/rate-defer` | `plans/rate-dispatch-and-defer.plan.md` | Step 23 | done | — |
| 24 | J | WP19 | `feat/calib-candidates` | `plans/calibration-toolkit.plan.md` | Step 24 | done | CW1 CW2 CW3 CW4 |
| 25 | J | WP19 | `feat/calib-multistart` | `plans/calibration-toolkit.plan.md` | Step 25 | done | CW5 CW6 |
| 26 | J | WP19 | `feat/calib-gradient-free` | `plans/calibration-toolkit.plan.md` | Step 26 | done | CW7 |
| 27 | J | WP19 | `feat/calib-seeded-mcmc` | `plans/calibration-toolkit.plan.md` | Step 27 | done | CW8 CW9 |
| 28 | J | WP19 | `feat/calib-outputs` | `plans/calibration-toolkit.plan.md` | Step 28 | next | CW10 CW11 |
| 29 | K | CP1 | `feat/solve-composable` | `plans/solve-composable.plan.md` | Whole | done | CX1 CX2 CX3 CX4 CX5 |
| 30 | K | CP2 | `feat/calib-composable` | `plans/calib-composable.plan.md` | Whole | done | CX16 CX17 CX18 CX19 CX24 |
| 31 | L | CP5 | `fix/likelihood-scale-expr` | `plans/unified-lazy-idiom.plan.md` | Step 31 | done | CX26 |
| 32 | L | CP5 | `feat/output-ufuncs` | `plans/unified-lazy-idiom.plan.md` | Step 32 | done | CX27 |
| 33 | L | CP5 | `feat/output-defer` | `plans/unified-lazy-idiom.plan.md` | Step 33 | done | CX28 |
| 34 | L | CP5 | `feat/named-callables` | `plans/unified-lazy-idiom.plan.md` | Step 34 | done | CX7 |
| 35 | L | CP5 | `fix/rate-children-fold` | `plans/unified-lazy-idiom.plan.md` | Step 35 | done | CX29 |
| 36 | M | CP6 | `feat/stage-lattice` | `plans/phase-m-revised.plan.md` | Step 36 | done | — |
| 37 | M | CP6 | `feat/post-stage-nodes` | `plans/phase-m-revised.plan.md` | Step 37 | done | — |
| 38 | M | CP6 | `feat/outputset-on-rate-nodes` | `plans/phase-m-revised.plan.md` | Step 38 | done | CX30 |
| 39 | M | CP6 | `feat/shared-nodes-and-fields` | `plans/unified-lazy-idiom.plan.md` | Step 39 | done | — |
| 40 | M | CP6 | `feat/save-expressions` | `plans/save-expressions.plan.md` | Part C | done | CX32 |
| 41 | M | CP6 | `feat/save-expressions` | `plans/save-expressions.plan.md` | Parts A, B | done | CX31 |
| 42 | M | CP6 | `feat/callable-doors` | `plans/phase-m-revised.plan.md` | Step 42 | done | CX33 CX11 |
| 43 | M | CP6 | `feat/typed-stages` | `plans/phase-m-revised.plan.md` | Step 43 | done | CX34 |
| 44 | M | CP6 | `docs/unified-lazy-idiom` | `plans/phase-m-revised.plan.md` | Step 44 | done | — |
| 45 | M | — | `chore/remove-deprecated-doors` | `plans/unified-lazy-idiom.plan.md` | Step 45 | done | — |
| 46 | K | CP3 | `feat/calib-posterior-protocol` | `plans/tb-nh-joint-calibration.plan.md` | §4, §5 NH2 | done | CX21 CX22 CX35 |
| 47 | K | CP7 | `feat/nuts-tuning` | `plans/nuts-tuning.plan.md` | all | done | CX36 CX37 CX38 |
| 48 | N | — | `feat/clean-surface` | `plans/clean-surface.plan.md` | Steps C0–C9 | done | — |
| 49 | N | — | `feat/runtime-defaults` | `plans/runtime-defaults.plan.md` | Steps R0–R5 | done | — |
| 50 | K | CP9 | `feat/multi-model` | `plans/multi-model-helpers.plan.md` | all | done | CX46 CX47 CX48 |
| 51 | K | CP10 | `feat/output-requests` | `plans/output-requests.plan.md` | all | done | CX49 CX50 |
| 52 | K | CP11 | `feat/kiribati-gaps` | `plans/kiribati-gaps.plan.md` | all | done | CX51 CX52 CX53 CX54 CX55 CX56 CX58 |
| 53 | M | CP6 | `feat/post-solve-vocabulary` | `plans/phase-m-revised.plan.md` | Step 53 | done | — |
| 54 | M | CP6 | `feat/posterior-runs-non-series` | `plans/phase-m-revised.plan.md` | Step 54 | done | — |
<!-- /roadmap:steps -->

`Closes` lists row IDs of {doc}`../evaluation/tb-ports` (and, where a step moves
one, {doc}`../evaluation/coverage-ledger`, including its `CW` calibration
workflow block). A step with `—` closes no ledger row
but is still required by the steps after it.

## Corrections to committed plans

`plans/*.plan.md` are historical records and are never rewritten (see
`AGENTS.md`, *Plans land in the workspace on merge*). Everything that has since
changed about them is recorded here instead, and overrides them.

| Plan | Section | Correction |
| --- | --- | --- |
| `tb-ports-feature-completeness` | §12, all of it | Superseded by `plans/wp12-release.plan.md`. The merge target is `feat/model-stratify`, not `feat/epi-infection-mixing`; five stacked PRs are open that §12a did not know about |
| `tb-ports-feature-completeness` | WP3, all of it | **Applied** on `feat/initial-population`; the plan that shipped is `plans/initial-population.plan.md`. `KI3`, `TM6`, `L4`, `L5` and `S8` are already `full`. Port-order step 3 is a no-op — skip it |
| `tb-ports-feature-completeness` | §14c | `EpiModel` no longer exists (`plans/remove-epimodel.plan.md`). There are no `EpiModel.add_infection_*_flow` methods to extend. Builder sugar belongs on `ForceOfInfection` construction, used with `FlowModel`; `adjust=` already exists on `TransitionFlow` |
| `tb-ports-feature-completeness` | §13.3, §14e, §15e | Notebook numbers are stale: `examples/notebooks/` already reaches `12-model-stratification.ipynb`. Use the numbers in the step sections below |
| `tb-ports-feature-completeness` | §15a | Step 4 landed scalar/array `Output` arithmetic, unary ops on an `Output` (`tanh(output)`), and `eval_closed` so a parameter transform can scale an `Output`. Name-aligned `Output` ∘ `Output`, `cumulative(start=)`, `midpoint` and multi-flow `FlowMass` remain step 9. Clear the `D5` note in step 10 |
| `wp12-release` | Step 2b | JAX has native Windows x86_64 CPU support; the Windows `jaxlib` wheel is experimental. Native Windows GPU is unsupported. WSL2 is the Windows GPU route, and that support is experimental. This repository's pixi platforms stay `osx-arm64` and `linux-64` |
| `rate-dispatch-and-defer` | §22.8, §23.8 | Notebook `14` is taken by `14-custom-rate-nodes.ipynb`. Step 22 uses `examples/notebooks/15-array-dispatch.ipynb`. Step 23 uses `examples/notebooks/16-deferred-functions.ipynb` |
| `tb-ports-feature-completeness` | §10.3 | The object `posterior_runs` returns must keep **per-draw outputs** (for example `runs.samples(scenario, output)` → shape `(n, t)`), not only quantiles, so step 28 can draw spaghetti plots from it. Keep its draw input a plain unconstrained/constrained site dict internally so step 28 can pass `Candidates` as well as `InferenceData` |
| `tb-ports-feature-completeness` | §10.4 | Notebook `12-calibration` / step-15 `14-calibration` are taken. Step 13 ships `examples/notebooks/17-priors-and-likelihoods.ipynb`. Step 15 uses the next free `18-calibration.ipynb` |
| `tb-ports-feature-completeness` | §10.2 | No `preprocess=` on `BayesianModel`. Run-start work uses `FlowModel.compile(prepare_fn=...)`. `futureplans/wp10-preprocess-is-prepare-fn.md` is deleted |
| `unified-lazy-idiom` | Step 33 | `defer()` returns `Callable[..., Any]`, not `Callable[..., Defer \| OutputExpr]`. The union made every documented spelling a mypy error (`outputs[...] = defer(f)(...)`, `eval_closed(defer(...))`, `r: RateOps = defer(f)(Time())`). Keep `Any` until steps 36–38 merge the two expression languages, and do not re-widen it |
| `unified-lazy-idiom` | *Execution model* | From 2026-10-29 workers are Claude subagents, not Cursor: haiku for clearly defined steps, sonnet for everything else, and no opus implementer (step 42 moves from opus to sonnet). A sonnet failure gets one more fresh sonnet attempt, then the orchestrator stops and asks. See [Running a step with tiered workers](#running-a-step-with-tiered-workers) |
| `unified-lazy-idiom` | Steps 40, 41, 42, 45 | **Delete outright, no deprecation cycle** (user, 2026-10-30). Step 40 deletes `SaveFn` and `ComputedValue`; step 41 deletes `compile(derived_fn=...)`, `derived_refs`, rule R3 and the `params_are_static` keyword with its test call sites (the "hoist table unchanged for `derived_fn` models" test goes); step 42 deletes the bare-callable FOI `kind`. Each step migrates every caller and keeps equivalence tests only as replacement-only tests with hand values. Step 45 is absorbed and marked `done`. Notebook 27's "before" sections become text-only; its comparison plots use values saved from the old idiom before removal, or hand-computed references |
| `unified-lazy-idiom` | Steps 36–44 | Step 48 rebuilt the published docs (`docs/guide/`, `docs/textbook/`, `docs/roadmap.md`). Each Phase M step that lands a replacement adds the new idiom to the matching guide page and deletes that door's row from `docs/roadmap.md` § *Still here, on the way out*. Step 44 only converts what Phase M added; `tests/test_docs_idiom.py` must keep passing |
| `unified-lazy-idiom` | Step 42 | If step 48 (C2) removed the InitialPopulation callables, step 42's initial-population half is already done; see step 48's handoff |
| `unified-lazy-idiom` | Steps 36–41 | **Steps 40 and 41 landed first, standalone** (user, 2026-11-19), on `feat/save-expressions` with `plans/save-expressions.plan.md`, on today's `OutputExpr`. They also landed the part of step 39 that step 41 needs: the per-call memo, `Item`, `field_refs`, `Params()` and `StateArray()` (step 39's sin-count and equivalence tests are in `tests/test_shared_nodes.py`; notebook 27 does not exist, the user gate is `40-save-expressions.ipynb`). Step 36 drops `params_are_static` from its scope (already gone). Step 38 must port `SavedExpr` lifting (`_coerce` of a step-stage rate expression) onto `Saved(SavedExpr(...))` and keep `tests/test_save_expressions.py` and `tests/test_output_requests.py` green unchanged. Step 39 is left with only what 41 did not need |
| `wp9-contact-surveys`, `wp17-foi-susceptibility` | Steps 16–19 | Step 48 replaced the docs tree. Open PRs #46, #47, #50 and #52 must rebase onto it: textbook pages go under `docs/textbook/`, user-guide material under `docs/guide/`, and nothing may use an idiom `tests/test_docs_idiom.py` forbids |
| `unified-lazy-idiom` | Steps 36–39, 42–44 | **Superseded by `plans/phase-m-revised.plan.md`** (2026-12-21). The original text names post-ops (`sum_over`, `total`, `cumulative`) and line numbers that no longer exist, assumes deprecation cycles that were replaced by outright deletion, and puts step 38's new spellings in the same step as the refactor. The revised plan: keeps 36 and 37; makes 38 a refactor (every spelling on `main` keeps its value; parameter-only outputs are the one deliberate addition); adds step 53 for the new spellings (post-ops on step-stage expressions, save-spec operators, `between` / `reduce_by` / `resample`, multi-output `defer`, and step 39's leftover `RateOps.__getitem__`) and step 54 (`posterior_runs` keeps non-series outputs); cuts step 42 to `custom_kind` only; records step 43's typing spike as **go**. Notebook 27 is written whole in step 44, not a section per step |
| `unified-lazy-idiom` | *Execution model*, user gates | **One notebook gate for Phase M** (user, 2026-12-21). Steps 36–38, 53, 54, 42 and 43 merge into `integrate/phase-m` on a checker PASS and green tests, without a notebook sign-off. The user signs off `27-unified-lazy-idiom.ipynb` once, on the PR from `integrate/phase-m` into `main`. Steps 38 and 43 get a second read-only review by the top-tier model. Everything runs on the laptop |

---

## Step 1 — `chore/merge-flows-stack`

**Landed:** chore/merge-flows-stack, PR #7 (eceba1e) + PR #8 (769f9f1), 2026-09-18.

### Summary

This step puts the flows stack on `main`. Everything summer4 can do beyond the
compartment taxonomy — flows, results, solvers, time-varying functions, force of
infection, initial populations, stratification — currently lives on a tower of
five unmerged pull requests, so a clone of `main` cannot even
`import summer4.flows`. The step retargets PR #7 (`feat/model-stratify`, which
contains PRs #3, #4 and #6) onto `main`, merges it, then rebases and merges the
cookbook PR #8, and closes the superseded ones. It closes no ledger row by
itself — the tag in step 2 does that — but every later step and both downstream
ports are blocked until it lands.

### Read first

1. `AGENTS.md`
2. `plans/wp12-release.plan.md`, *Step 1*
3. `docs/evaluation/coverage-ledger.md`, *Delivery status*

### Do

Follow `plans/wp12-release.plan.md`, *Step 1*. In short: run the full check
suite on `feat/model-stratify` before touching anything; retarget and merge PR
#7 into `main` with a **merge commit** (not a squash — the ledger's landed-phase
table cites per-branch tips); rebase `docs/cookbook-custom-rates` onto `main`
and merge PR #8; close PRs #3, #4 and #6 with a comment naming the merge commit;
verify from a scratch clone that `main` imports `summer4.flows`.

Cut from: `feat/model-stratify`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus, from a clean clone of
`main` in a scratch directory:

```bash
python -c "import summer4; from summer4.flows import FlowModel; print(summer4.__version__)"
```

### Handoff

Set step 1 `done` with its *Landed* line; set step 2 `next` and rewrite the
*Current position* block; record under step 2 anything surprising about the
merge (conflicts resolved, tests that needed fixing, PRs that did not close
themselves).

---

## Step 2 — `chore/release-v0.2`

**Landed:** chore/release-v0.2, PR #10, 2026-09-18.

### Summary

This step makes summer4 installable by tag instead of by commit SHA. It fixes
the packaging first: `import summer4` already imports JAX, so the "NumPy only"
claim in the installation docs is false — JAX, jaxlib, diffrax and equinox move
into the core dependencies, and a new `frames` extra declares the polars and
pyarrow that `Output.to_pandas` silently needs. Then it bumps the version to
`0.2.0a1`, tags it, and documents the git install honestly, including that JAX
has no native Windows support. It closes `KI23` and `TM9`, which unblocks the
tb_macro port (step 20).

### What the previous worker left you

- Stack merge was clean: PR #7 retargeted from `feat/remove-epimodel` to `main` and merge-committed; cookbook PR #8 rebased onto main with no conflicts (the intermediate merge commit dropped away; only `c679c3c`/`40550b9` cookbook commit remained).
- PR #3 auto-closed/merged with #7 (it already targeted `main`); #4 and #6 closed manually with supersession comments naming `eceba1e`.
- No stacked flows PRs remain open.
- Clean-clone import of `summer4.flows.FlowModel` works. `summer4.__version__` is missing as a module attribute; `importlib.metadata.version("summer4")` returns `0.1.0a0` — step 2 should expose version honestly when bumping to `0.2.0a1`.
- Delivery-status warning admonition was removed in this handoff (step 1), so step 2's delivery rewrite should not try to delete it again; still do the rest of 2c (tb-ports KI23/TM9, pointer polish).
- Tip was fully green (`pixi run` full suite) on `feat/model-stratify` before merge; no test fixes needed on the merge branch.

### Read first

1. `AGENTS.md`
2. `plans/wp12-release.plan.md`, *Step 2*
3. `pyproject.toml`, `docs/getting-started/installation.md`
4. `docs/evaluation/coverage-ledger.md`, *Delivery status*

### Do

Follow `plans/wp12-release.plan.md`, *Step 2*. The delivery-status rewrite is
part of this step, not a follow-up: the "The flows stack is not on `main`"
warning admonition is false once step 1 lands, and the landed-phases table stays
as history.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step). After tagging, the readiness
table in `docs/evaluation/tb-ports.md` must read 7 / 23 and 5 / 9 on its `today`
row.

### Handoff

Set step 2 `done`, step 3 `next`. Record the tag name and the packaging arm
actually chosen.

---

## Step 3 — `chore/downstream-smoke-ci`

**Landed:** chore/downstream-smoke-ci, PR #11, 2026-09-18.

### Summary

This step adds a CI job that installs summer4 the way a downstream repository
will: a scratch pixi project depending on the git tag, not an editable local
checkout. It then runs a three-compartment SIR through `compile` → `run` →
`Result`. The point is to catch packaging regressions — a missing dependency, a
module left out of the wheel — that a local editable install hides completely.
It closes no ledger row and ships no notebook.

### What the previous worker left you

- Packaging arm 1: `jax`, `jaxlib`, `diffrax` and `equinox` are core dependencies. The `jax` extra was not emptied; it re-lists those packages for one release, because `src/summer4/solvers/diffrax_backend.py` still says `pip install summer4[jax]`. Emptying it would make that instruction a no-op. No `src/summer4` change, so the feature bar was not pulled onto this chore.
- `summer4.__version__` was not added. The version is `importlib.metadata.version("summer4")`, which is `0.2.0a1` once this release is installed.
- The installation page follows the JAX installation table, not the plan's "no native Windows" sentence. Native Windows x86_64 CPU is supported (experimental `jaxlib` wheel). Native Windows GPU is not. WSL2 is the Windows GPU route. This repo's pixi platforms stay `osx-arm64` and `linux-64`. The correction is in the table above.
- Tag name is `v0.2.0a1`, created on the merge commit of PR #10 after that PR merges. The smoke job must pin that tag, not `main`.
- `KI23` and `TM9` are `full`. Readiness `today` is 7 / 23 and 5 / 9. The delivery-status warning was already gone; it was not deleted again.
- Step 20 (tb_macro port) is unblocked by the tag and may start in parallel with step 3. It still needs the tag to exist before a downstream pin will resolve.

### Read first

1. `AGENTS.md`
2. `plans/wp12-release.plan.md`, *Step 3*
3. `.github/workflows/` — the existing quick and full suites

### Do

Follow `plans/wp12-release.plan.md`, *Step 3* (`tb-ports-feature-completeness`
§12d is the original scope statement).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus the new job green on the PR.

### Handoff

Set step 3 `done`, step 4 `next`. Phase A is finished; say so, and note that
step 20 (tb_macro port) is now unblocked and may run in parallel with phase B.

---

## Step 4 — `feat/rate-math`

**Landed:** feat/rate-math, 2026-09-18.

### Summary

The rate tree can only add, subtract, multiply and divide. Both tuberculosis
models need more: `tanh` scale-ups, triangular seeds built from `abs` and
`clip`, `log`-derived interpolation knots, and `N ** exponent` for a generalised
force of infection. Today each of those forces a `Transform` or a `derived_fn`
callback, which blocks hoisting and obscures the parameter dependencies. This
step adds a `UnaryOp` node, extends `BinOp` with `pow`, `maximum` and `minimum`,
and exports the operators and dunders. It closes no row on its own — steps 5 and
6 do — but nothing else in phase B or C works without it.

### What the previous worker left you

- Phase A is finished. The flows stack is on `main`, tag `v0.2.0a1` exists, and the downstream smoke job is in the full pull-request suite.
- Step 20 (tb_macro port) is unblocked and may run in parallel with phase B. It pins `tag = "v0.2.0a1"`.
- The smoke job pins that tag, not `main` or the PR head. It ran green on PR #11 for `ubuntu-latest` (linux-64) and `macos-latest` (osx-arm64). The script is `scripts/downstream_smoke.py`. With `SUMMER4_SMOKE_REQUIRE_INSTALL=1` it refuses an import from `src/summer4`.
- The susceptible check is `S(1) = 999 * exp(-0.3)`. A population check is looser on purpose: default JAX is float32, and a conserved 1000 drifted by about `1e-3`.
- No ledger rows moved. No `src/summer4` change.

### Read first

1. `AGENTS.md`, especially *JAX is the primary runtime target*
2. `plans/tb-ports-feature-completeness.plan.md` — *Before you start*, **the
   five-site rule**, and §13.1
3. `src/summer4/flows/rates.py`, `src/summer4/flows/compiled.py`
4. `futureplans/derived-fn-blocks-hoisting.md`

### Do

Follow §13.1. **The five-site rule is the thing that fails silently** — a new
node must be wired into the evaluator, `_flow_refs`, `_field_paths`,
`_rate_bytes` and the exports, and a missing `_rate_bytes` case makes two
distinct nodes collide in the jit cache.

Create `examples/notebooks/13-rate-math-and-tables.ipynb` here; steps 5 and 6
extend it.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step).

### Handoff

Set step 4 `done`, step 5 `next`. Record which operators landed and any that
were deferred.

---

## Step 5 — `feat/table-interp`

**Landed:** feat/table-interp, PR #12, 2026-09-18.

### Summary

`Interp` is scalar, so a per-age time series has to become one interpolation
tree per age band — Kiribati's eight death-rate series are about 1,200 knot
nodes written out longhand. This step adds `Data.table` and a `TableInterp` node
that evaluates a whole `(T, K)` table in one batched interpolation returning a
`GroupedRate`, plus a `Lookup` node that gathers a row out of an array carried in
the parameters, so a yearly mixing matrix can be built once per run instead of
rebuilt on every vector-field call. It closes `KI6`, `KI10`, `KI11` and `TM4`.

### What the previous worker left you

- Operators that landed: unary `neg`, `exp`, `log`, `abs`, `tanh`, `sqrt`, `floor`; binary `pow`, `maximum`, `minimum`; `clip` is `minimum(maximum(x, lo), hi)`. Dunders `__pow__`, `__rpow__`, `__neg__`, `__abs__`. None of §13.1's operators were deferred.
- The numeric kernel is `summer4.flows.algebra.apply_unary` / `apply_binary`. Rate evaluation and value-side arithmetic (a `GroupedRate`, a `PropertyData`, an `Output`) share it. Grouped rates still refuse a different grouping.
- `eval_closed(expr, params)` evaluates a parameter-only tree (`tanh(Param("s"))`, `Param("x") ** Param("p")`). The same object can be a flow rate or a `Transform` argument. An `Output` does not carry parameters, so `output * expr` raises and names `eval_closed`; `output * eval_closed(expr, params)` is the combination. Name-aligned `Output` ∘ `Output`, `cumulative(start=)`, `midpoint` and multi-flow `FlowMass` are still step 9.
- `UnaryOp` is run-stage when its argument is. A parameter-only `exp(Param("a") * Param("b"))` is one hoist slot. A step-stage `exp` still descends, so the parameter product inside `exp(a * b + Time())` hoists. `hoist=True` and `hoist=False` matched on that expression.
- Default JAX is float32. The 50-time triangular and tanh checks use `rtol=1e-5`.
- `examples/notebooks/13-rate-math-and-tables.ipynb` exists. Extend it; do not start a second notebook. It currently asserts the triangular seed, the tanh scale-up, and scaling an output by `eval_closed(tanh(Param("se")))`.
- No ledger status moved. Route-today text for `KI4`, `KI11`, `KI14` and `TM4` now names the nodes that exist. `TM4` stays `partial` until this step closes it. `S6` is untouched.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §13.2, and the five-site rule
3. `src/summer4/data.py`, `src/summer4/timevarying.py`
4. `futureplans/mixing-matrix-per-call-normalisation.md`

### Do

Follow §13.2. Verify with `jax.make_jaxpr` that the equation count does not grow
with the number of knots `T` or columns `K`; that is the whole point of the
node. Extend `examples/notebooks/13-rate-math-and-tables.ipynb`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step). Move `KI6`, `KI10`, `KI11`,
`TM4` to `full` in `docs/evaluation/tb-ports.md`, set their `Closed by` to `—`,
update `Route today`, and run `pixi run coverage-write` in the same commit.

### Handoff

Set step 5 `done`, step 6 `next`. Record the jaxpr sizes you measured.

---

## Step 6 — `feat/ageing-sugar`

**Landed:** feat/ageing-sugar, PR #15, 2026-09-20.

### Summary

Both models age people through uneven bands at a rate of one over the band
width, and both hand-write the chain of transitions to do it. This step adds
`TraitChain.from_breakpoints`, which reads the numeric lower bounds out of an
age property's traits and builds that chain. It is pure sugar: the acceptance
test is that it compiles to the same digest as the hand-written version. It
closes `KI2` and `TM3`, finishes WP13, and carries the blocking user sign-off
for the notebook that steps 4–6 built together.

### What the previous worker left you

- This branch was cut from `feat/rate-math`, not `main`. Step 4 had not been pushed. It is now `origin/feat/rate-math` (`15a9a80`) and this step's PR #12 targets it. `main` still ends at step 3. Cut step 6 from `feat/table-interp` until those two branches are on `main`; the step table's `main` is the intended merge target, not a branch you can compile from today.
- Jaxpr sizes, default JAX float32. Linear table interpolation is one `vmap` of `jnp.interp`: 1 equation at `T=4,K=2`, `T=40,K=2` and `T=4,K=8`. Sigmoidal is 61, step is 6, same three shapes. A compiled exit-flow vector field that uses `TableInterp` is 29 equations at 4 knots and at 32 knots. The scalar `Interp` equivalent grows from 24 equations at 4 knots to 84 at 32.
- Step and sigmoidal index the `(T, K)` value array in one gather. Linear is the `vmap`. Both go through `_eval_interp`, which still takes a 1-D value vector for scalar `Interp`.
- `TableInterp` is not hoisted as a value. A `GroupedRate` in `Prepared.hoisted` is not an array. The argument is walked, so a parameter-only piece inside it still hoists. A `Lookup` whose index does not read time is hoisted; `floor(Time() - year0)` is not.
- `MixingMatrix.resolved_matrix` still row-normalises a gathered matrix on every call when `normalize="rows"`. That note is `futureplans/mixing-matrix-per-call-normalisation.md`. `Lookup` only stops the stack being rebuilt.
- `examples/notebooks/13-rate-math-and-tables.ipynb` now also asserts a per-age death table and a yearly mixing `Lookup`. Ageing from breakpoints is still this step. The user-gate checklist for all three subphases belongs on this step's PR.
- `KI6`, `KI10`, `KI11` and `TM4` are `full`. `KI2` and `TM3` stay `partial`. No API-ledger row moved. `S6` is untouched.
- Tests use `rtol=1e-5` because the default JAX dtype is float32.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §13.3
3. `src/summer4/flows/types.py` — `TraitChain`

### Do

Follow §13.3. Note the deliberate limit: `S6` (`AgeStratification`) stays
`partial` in the API ledger — a bundled stratification class is a summer2 shape
summer4 has rejected, not a gap this closes. Finish
`examples/notebooks/13-rate-math-and-tables.ipynb` and put all three subphases'
claims in the PR's user-gate checklist.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `KI2` and `TM3` moved.
**User gate:** `13-rate-math-and-tables.ipynb`.

### Handoff

Set step 6 `done`, step 7 `next`. Re-read both ledgers and list, increment only,
which textbook chapters, summer2 pages and port phases WP13 unblocked.

---

## Step 7 — `feat/epi-generalised-foi`

**Landed:** feat/epi-generalised-foi, PR #19, 2026-09-21.

### Summary

Kiribati's force of infection divides the infectious pool by population raised
to a calibrated exponent — a shape between frequency and density dependence that
summer4 cannot express, because the custom `kind` callable receives no
parameters. This step adds `kind="generalised"` with an `exponent`, built on the
`pow` node from step 4. The correctness bar is that the existing kinds become
special cases: frequency dependence must stay bit-identical to exponent 1, and
density to exponent 0.

### What the previous worker left you

- Cut from `main` as written: steps 4–5 were already on `main` when this branch
  landed, so the stale cut-from-`feat/table-interp` note no longer applies.
- `TraitChain.from_breakpoints` lives on `TraitChain` in `flows/join.py`. Traits
  must be numeric lower-bound names (`"0"`, `"5"`, `"15"`), not labels like
  `"0-4"`. Optional `unit=` scales rates (`1/(width*unit)`). Digest equality with
  the hand-written chain is the acceptance test.
- Plan pointer for the feature-branch gate:
  `plans/ageing-sugar.plan.md` (points at §13.3 of the TB-ports plan).
- WP13 is **applied**. Ports readiness `today` is **11 / 23** (Kiribati) and
  **7 / 9** (tb_macro). `KI2` and `TM3` are `full`. No API-ledger row moved
  (still 47 / 52); `S6` stays `partial`.
- Textbook chapters and summer2 doc pages: **none newly unblocked** at ledger
  status — WP13 closes no API rows. Port-side, Phase B is finished; both
  downstream ports can use ageing sugar, and demography for step 20 (tb_macro
  port) no longer needs hand-written chains.
- User gate for steps 4–6 is still open on PR #15:
  `examples/notebooks/13-rate-math-and-tables.ipynb` (seed, tanh, output scale,
  death table, mixing Lookup, ageing).
- `MixingMatrix` per-call row normalisation remains
  `futureplans/mixing-matrix-per-call-normalisation.md`.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §14a and §14d
3. `src/summer4/epi/infection.py`, `src/summer4/epi/mixing.py`
4. `futureplans/foi-multi-property-mixing.md`,
   `futureplans/foi-unstratified-dummy-pop.md`

### Do

Follow §14a. **Ignore §14c's `EpiModel` builder methods** — `EpiModel` was
removed; see [Corrections](#corrections-to-committed-plans). Raise if
`kind="generalised"` arrives without an exponent, or an exponent with any other
kind.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step).

### Handoff

Set step 7 `done`, step 8 `next`.

---

## Step 8 — `feat/epi-compartment-infectiousness`

**Landed:** feat/epi-compartment-infectiousness, PR #24, 2026-09-21.

### Summary

Infectiousness weights currently key only on the traits of the property the
force of infection groups by, so "subclinical cases are less infectious, and
nobody under 15 transmits" cannot be said — that is a weight per compartment
*and* age. This step accepts selector-keyed weights applied per compartment
before the group sum, keeping the existing trait-keyed form as sugar that
converts to it. It closes `KI4`, `KI5` and `TM5`, finishes WP14, and is the
machinery that step 16's susceptibility surface reuses.

### What the previous worker left you

- `ForceOfInfection` accepts `kind="generalised"` and `exponent=` (float /
  `Param` / rate tree). Shedding is `i_grp / (n_grp ** eval(exponent))`.
  Frequency ≡ generalised with `exponent=1.0` and density ≡ `exponent=0.0` are
  bit-identical (`assert_array_equal`). Raise if kind/exponent pairing is wrong.
- Plan pointer: `plans/epi-generalised-foi.plan.md`. Tests live in
  `tests/test_epi_generalised.py` (formula parity with non-trivial `M`,
  gradient w.r.t. exponent, digest covers exponent).
- `examples/notebooks/09-epi-models.ipynb` already has a short generalised
  section (exp=1 / exp=0 bars). This step extends it with the TB-shaped
  reinfection model from §14e and owns the blocking user-gate checklist.
- No ledger rows moved in step 7. `KI4`, `KI5`, `TM5` stay `partial` until
  this step. Multi-property mixing and unstratified dummy-`pop` remain
  `futureplans/foi-multi-property-mixing.md` and
  `futureplans/foi-unstratified-dummy-pop.md`.
- Ignore §14c (`EpiModel`); `adjust=` already exists on `TransitionFlow`.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §14b, §14d, §14e
3. `src/summer4/epi/infection.py`
4. `futureplans/foi-susceptibility-surface.md`

### Do

Follow §14b, §14d and §14e. Extend `examples/notebooks/09-epi-models.ipynb` with
the generalised-FOI section (steps 7 and 8 share one notebook section; this step
ships it).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `KI4`, `KI5`, `TM5` moved.
**User gate:** `09-epi-models.ipynb`.

### Handoff

Set step 8 `done`, step 9 `next`. Say explicitly whether the weight machinery
came out reusable for step 16's `susceptibility=`, since
`plans/wp17-foi-susceptibility.plan.md` assumes it did.

---

## Step 9 — `feat/trace-algebra`

**Landed:** feat/trace-algebra, PR #25, 2026-09-21.

### Summary

An `Output` cannot be divided by another `Output`, so every per-capita rate, every
percentage and every parameter-scaled output in Kiribati's ~150 derived outputs
would be hand-written array arithmetic. This step gives `Output` arithmetic
operators with name-aligned broadcasting, a windowed `cumulative(start=)`, the
summer2 `midpoint()` flow-output convention needed for numerical parity, and a
`FlowMass` that sums several flows. It also folds in a deferred fix: the rolling
window currently builds a Python loop whose jaxpr grows with trajectory length.

### What the previous worker left you

- The weight machinery **is reusable** for step 16's `susceptibility=`.
  `coerce_compartment_weights` and `apply_compartment_weights` in
  `src/summer4/epi/infection.py` (exported from `summer4.epi`) turn either a
  `group_by` trait map or a sequence of `(selector, weight)` pairs into one
  sorted pair list, then multiply a compartment-aligned vector. Call those.
  Do **not** call `scale_infectious_pool`: susceptibility is not normalised.
  A selector that is not a trait of `group_by` cannot be folded into the
  `GroupedRate`; apply the weights to the compartment-aligned rate after
  mixing. `futureplans/foi-susceptibility-surface.md` points at the two
  functions. `.at[sel].mul` is not usable under `grad` (`scatter_mul` needs
  `unique_indices`); the apply function uses `jnp.where` for that reason.
- Pairs are unrolled. Keep the list small.
- `KI4`, `KI5` and `TM5` are `full`. Ports readiness today is **13 / 23**
  (Kiribati) and **8 / 9** (tb_macro). WP14 is applied. No API-ledger row
  moved (still 47 / 52). `TM5`'s `rel_sus` is still
  `adjust=(Multiply(...),)` on the infection flow, not a FOI susceptibility
  surface — that is step 16.
- User gate, still open on PR #24: `examples/notebooks/09-epi-models.ipynb`
  (generalised exp=1 / exp=0 bars, compartment × age weights, four-source
  reinfection). Plan pointer: `plans/epi-compartment-infectiousness.plan.md`.
- Multi-property mixing and unstratified dummy-`pop` remain
  `futureplans/foi-multi-property-mixing.md` and
  `futureplans/foi-unstratified-dummy-pop.md`. No new `futureplans/` note.
- Steps 22–23 (rate-array dispatch and `defer`) are already on `main` and
  are independent of this sequence. Ignore §14c (`EpiModel`).

### Read first

1. `AGENTS.md`, especially *JAX is the primary runtime target*
2. `plans/tb-ports-feature-completeness.plan.md` §15a, §15b, §15d
3. `src/summer4/results/output.py`, `src/summer4/results/result.py`
4. `futureplans/trace-rolling-jaxpr.md`,
   `futureplans/state-ledgers-flow-integral.md`

### Do

Follow §15a, §15b and the `trace-rolling-jaxpr` half of §15d. Every operation
must work inside `jit`: index alignment at trace time, gathers and arithmetic
traced. Delete `futureplans/trace-rolling-jaxpr.md` and its bullet in
`futureplans/README.md` once it is folded in. Document `midpoint()` as a parity
convention, not the solver's accumulated flow.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus a test that rolling jaxpr
size is flat in trajectory length.

### Handoff

Set step 9 `done`, step 10 `next`.

---

## Step 10 — `feat/output-sets`

**Landed:** feat/output-sets, PR #26, 2026-09-21.

### Summary

Kiribati declares about 150 named outputs, many defined in terms of others.
This step adds `OutputSet`: leaves are save specs, interior nodes are an
expression DAG over other named outputs and parameters, and the set contributes
only its leaves to the `SavePlan` so a calibration run never materialises dense
outputs it does not need. It adds `Result.to_frame` for the wide and long frames
the analyses expect, folds in the deferred target-residual reduction, and closes
`KI13` through `KI17` — the single biggest jump in Kiribati readiness, 13/23 to
18/23.

### What the previous worker left you

- Name-aligned `Output` ∘ `Output` is in. Time axes must match (concrete
  values, or shape and epoch when the times are traced). Dim names broadcast
  when they are equal or one side is a subset; anything else raises and names
  both dim tuples. The result dim order is the richer side, or the left side
  when the names match.
- `PropertyData` is kept when both operands share one map, and also when
  exactly one has a map and the other has no aligned axis, so per-age ÷ total
  stays selectable. Two different maps raise. The plan's "otherwise a raw
  array" is the case where the maps disagree or the other side has its own
  aligned axis and no map.
- `cumulative(start=, end=)` zeros outside the window. Both bounds must be
  save times. `end` is the last included save, not a frozen total. No-argument
  `cumulative()` is still `cumsum`.
- `midpoint()` is summer2 `raw_results=False`: `out[0] = f[0]`, then the
  average with the previous sample. The docstring says it is a parity
  convention, not the solver's accumulated flow.
  `futureplans/state-ledgers-flow-integral.md` stays.
- `FlowMass(flow=("a", "b"), where=..., sum_over=...)` sums after that one
  filter. Selected maps must be equal or evaluation raises and names the
  flows. `FlowMass(flow=("a",))` stores `flow="a"`, so existing save-plan
  digests do not move. `flow_reads` includes every name.
- Rolling sum/mean is a host-side index plus one gather. `ReduceHow` is still
  only sum and mean (no min/max). Jaxpr equation count is 19 at T=8 and at
  T=32 for `rolling(5, how="sum")`. `futureplans/trace-rolling-jaxpr.md` is
  deleted.
- `KI13`–`KI17` stay `partial`. Route-today text for `KI13`–`KI16` and `TM7`
  names what landed. Clear the `D5` note in this step; it still says `Output`
  has no operators.
- Plan pointer: `plans/trace-algebra.plan.md`. User gate signed off:
  `examples/notebooks/06-flow-outputs.ipynb` (per-capita by age,
  cumulative from day 14, midpoint, multi-flow mass). This step extends that
  same notebook with `OutputSet` and `to_frame`.
- No new `futureplans/` note. Readiness today is still **13 / 23** and
  **8 / 9**. No API-ledger row moved (still 47 / 52).

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §15c, §15d, §15e
3. `src/summer4/results/`, `src/summer4/results/targets.py`
4. `futureplans/targetset-residual-reduction.md`

### Do

Follow §15c, the `targetset-residual-reduction` half of §15d, and §15e. Delete
that futureplans note and its README bullet. Clear the `D5` row's "`Output` has
no operators yet; they arrive in WP15" note in the API ledger — it is no longer
true. Extend `examples/notebooks/06-flow-outputs.ipynb`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `KI13`–`KI17` moved.
**User gate:** `06-flow-outputs.ipynb`.

### Handoff

Set step 10 `done`, step 11 `next`. Harvest: list the textbook chapters and
summer2 pages this made cheaper to port (do not port them here).

---

## Step 11 — `feat/tb-scale-bench`

**Landed:** feat/tb-scale-bench, PR #27, 2026-09-21.

### Summary

Nothing measures a realistic model. The benchmarks cover the compartment
taxonomy only, so nobody knows what a 160-compartment, 185-year model costs to
compile or to run, or whether its jaxpr stays a sane size. This step builds a
synthetic model with Kiribati's *shape* and none of its data, and records
compile time, jaxpr equation counts, wall time per run and `vmap` over 64
parameter sets, for both the Euler and the adaptive solver. Those numbers become
the baseline that later regressions are measured against.

### What the previous worker left you

- `OutputSet` is the named DAG. A leaf is a save spec; `total()`, `midpoint()`,
  `cumulative(start=)` and the other single-output query methods are post-ops
  applied in `evaluate`, not in the solver. `outputs.ref(name)` (and
  `* Param(...)`, including `tanh(Param(...))`) is an interior node. Cycles
  raise and name the loop.
- `plan()` saves each distinct spec once. The save key is the first output
  name that uses it; a second spec in that same expression is `name__2`. A key
  already in the base plan is kept, times included, when the quantity matches.
  The solved `Result` holds the **raw** leaf under that key. `evaluate` is
  what returns the named values. Do not read a post-processed name off the
  solve result.
- `sum_over` on `Compartments` / `FlowMass` is the save-time field, not a
  post-op (a method of that name would hide the field). Group afterwards with
  `outputs.ref(name).sum_over(...)`. `Compartments(sum_over=)` still reduces
  at save time.
- `Result.to_frame(shape="wide"|"long", backend="polars"|"pandas")` is
  host-side. Wide needs one shared time axis; long adds property columns and
  allows mixed grids. A polars frame writes parquet with `.write_parquet`.
- `Target(reduce="sum"|"mean"|callable)` reduces every axis after the leading
  time axis before the residual. The note's `total=True` on the save spec was
  not added. `futureplans/targetset-residual-reduction.md` is deleted.
- `cumulative(start=)` still needs a concrete time axis, including inside
  `jit`. The DAG unrolls one step per named output; this step's ~150-output
  bench is where that cost gets measured. No new `futureplans/` note.
- `KI13`–`KI17` are `full`. Readiness today is **18 / 23** (Kiribati) and
  **8 / 9** (tb_macro). No API-ledger row moved (still 47 / 52). The `D5`
  note that said `Output` has no operators is cleared.
- Textbook chapter 8 and summer2 `03` and `10` were already ported at `full`.
  `OutputSet` makes a Kiribati-scale rewrite of those pages cheaper; they were
  not re-ported here.
- Plan pointer: `plans/output-sets.plan.md`. User gate signed off:
  `examples/notebooks/06-flow-outputs.ipynb` (prevalence and per-capita
  incidence, a parameter scale, cumulative from day 14, infected people by
  age from the long frame).

### Read first

1. `AGENTS.md`, *JAX is the primary runtime target*
2. `plans/tb-ports-feature-completeness.plan.md` §16a
3. `benchmarks/`, `docs/dev/benchmarking.md`, `docs/dev/performance.ipynb`

### Do

Follow §16a. The model must use what phases B–D landed: a generalised force of
infection over age with a `Lookup` mixing stack, per-age table death rates,
ageing from breakpoints, and an `OutputSet` of roughly 150 outputs. Record the
numbers in a `benchmarks/README` table — a benchmark whose results are not
written down is not a baseline.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step). The benchmark runs under
`pixi run test-all`, marked `slow`.

### Handoff

Set step 11 `done`, step 12 `next`. Put the headline numbers in the handoff, and
open a `futureplans/` note for anything that came out unexpectedly slow rather
than fixing it here.

---

## Step 12 — `feat/solver-safety`

**Landed:** feat/solver-safety, PR #28, 2026-09-21.

### Summary

The adaptive solver runs with `throw=False` and a hard step ceiling of 4096, so
a 185-year run that exceeds it returns silently wrong trajectories — which, in a
calibration, become silently wrong posteriors. This step surfaces failure as
`SolverInfo.ok`, derives a sensible default step ceiling from the time span
instead of a magic number, and makes the mixing-matrix reciprocity check safe
under `vmap` (it currently calls `float()` on an outputd value). It closes `KI22`
and is the last thing before calibration.

### What the previous worker left you

- Headline numbers (macOS arm64, 2026-09-21), also in `benchmarks/README.md`:

  | Solver | Build+compile | VF eqns | Run jaxpr | Wall / run | vmap×64 | OutputSet evaluate |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | euler | 0.013 s | 1041 | 1663 | 1.081 s | 1.556 s | 0.009 s |
  | dopri5 | 0.013 s | 1041 | 104 | 0.014 s | 0.094 s | 0.010 s |

  Model: 160 compartments, 35 flows, 178 outputs, yearly saves 1850–2035.
- Warm **euler** is stuck at ~1 s/run: XLA algebraic simplifier hits a circular
  loop every call. Dopri5 warms to ~14 ms. Note:
  `futureplans/tb-scale-euler-xla-simplifier.md`. Do not treat the euler wall
  column as “185 Euler steps cost a second” until that is fixed.
- The bench passes `max_steps=100000` for dopri5. The library default of 4096
  is exactly the silent-failure bug this step closes (`KI22`).
- Suite: `benchmarks/tb_scale.py` + `benchmarks/test_bench_tb_scale.py`
  (`@pytest.mark.slow`). `pixi run test` / `test-all` collect that file; push
  `test-quick` skips it. Plan pointer: `plans/tb-scale-bench.plan.md`.
- Multi-flow `FlowMass(("inf_a", "inf_b"))` raises when infection flows have
  different selected edge dims after source-specific `adjust=`; the bench sums
  per-flow midpoint refs in the `OutputSet` instead.
- No ledger row moved. No `src/summer4` change. No user-gate notebook (bench
  only).

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §16b, §16c
3. `src/summer4/solvers/diffrax_backend.py`, `src/summer4/epi/mixing.py`

### Do

Follow §16b and §16c. `SolverInfo.ok` is a traced boolean, not a Python one —
step 14 uses it to return an infinitely negative log-likelihood, which has to
work inside `jit`. Extend `examples/notebooks/05-solvers.ipynb` with a
deliberately too-small step ceiling.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `KI22` moved.
**User gate:** `05-solvers.ipynb`.

### Handoff

Set step 12 `done`, step 13 `next`. Phase E is finished.

---

## Step 13 — `feat/epi-priors-likelihoods`

**Landed:** feat/epi-priors-likelihoods, PR #32, 2026-09-23.

### Summary

Calibration targets already exist and already merge their observation times into
the save plan, but they carry no probability: `Target.dispersion` is declared and
never consumed. This step adds prior distributions, likelihoods (normal, Poisson,
negative binomial) attached to targets, and a traceable
`TargetSet.log_likelihood`. A likelihood's scale may itself be a prior, which is
how Kiribati's hierarchical target standard deviation works. It is the first of
three steps that together close WP10.

### What the previous worker left you

- Phase E (WP16) is finished. `KI22` is `full`; Kiribati readiness today is
  **19 / 23**.
- `SolverInfo.ok` is a traced bool (`result_code == 0`). Euler sets
  `result_code=0`. Diffrax still defaults to `throw=False`; pass `throw=True`
  to raise. Step 14 should branch on `ok` inside the jitted log density.
- Default `max_steps` is `max(4096, ceil((t1-t0)/dt) * 64)`. A stiff 185-year
  yearly-dt run still wants an explicit ceiling (the bench uses 100000).
- `MixingMatrix(check_reciprocal=...)` defaults to `False`. Runtime check uses
  `np.max` in the debug callback so `vmap` is safe; prefer
  `MixingMatrix.validate(matrix, population)` on the host.
- User gate: `examples/notebooks/05-solvers.ipynb` (healthy vs `max_steps=16`;
  early saves finite, later `inf`, `ok` is False).
- This branch was cut from `feat/tb-scale-bench` because that handoff was not
  yet on `main`. Retarget the PR to `main` once step 11 merges, or merge the
  stack in order.
- Note `futureplans/tb-scale-euler-xla-simplifier.md` is still open; euler wall
  time in the bench is not a fair step-cost number.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §10.1, and the separation rule
3. `src/summer4/results/targets.py`, `src/summer4/epi/`
4. `docs/case-studies/age-stratified-seirs.ipynb` — the hand-written loss this
   replaces

### Do

Follow §10.1. Calibration is epidemiological assembly, so it lives in
`summer4.epi`, and numpyro and optax stay in the `calibration` extra.
Ship `examples/notebooks/17-priors-and-likelihoods.ipynb` (user gate for this
step). Full sampling notebook is step 15 (`18-calibration.ipynb`).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step). **User gate:**
`17-priors-and-likelihoods.ipynb`.

### Handoff

Set step 13 `done`, step 14 `next`.

---

## Step 14 — `feat/epi-sampling`

**Landed:** feat/epi-sampling, PR #33, 2026-09-24.

### Summary

This step assembles the pieces into a `BayesianModel` that can be sampled: it
draws the priors, runs the model, evaluates the outputs and the likelihood, and
hands numpyro a log density. It offers NUTS where the model is differentiable
and numpyro's gradient-free ensemble samplers as the replacement for the pymc
sampler the Kiribati analysis used, plus a MAP fit through optax. Solver failure
from step 12 becomes an infinitely negative log density, so a diverged run can
never be mistaken for a good fit.

### What the previous worker left you

- Priors and likelihoods live in `summer4.epi.calibration` (also re-exported from
  `summer4.epi`). Named priors: `Uniform`, `Normal`, `LogNormal`,
  `TruncatedNormal`, `Beta`, `Gamma` — each has `.to_numpyro()` and `.bounds()`.
  `priors_from_frame` accepts a mapping or pandas/polars-like frame.
- Likelihoods on `Target(..., likelihood=...)`: `Normal(sd=)`, `Poisson()`,
  `NegativeBinomial(dispersion=)`. Scale may be a float, `Param`/`FieldRef`, or
  a prior (hierarchical). Default per-time aggregate is **mean** (estival);
  pass `aggregate="sum"` for a sum. `Normal.from_tolerance(data, tol_pct)` sets
  `sd = (tol_pct/100) * mean(|data|) / 1.96`.
- `TargetSet.log_likelihood(result, params)` is jittable. `prior_sites(lik)`
  returns nested prior scales for sampling sites. `Target.dispersion` is unused
  by `log_likelihood` — prefer the likelihood's own scale field.
- Import aliases: `NormalPrior` / `NormalLikelihood` from
  `summer4.epi.calibration` (both modules export `Normal`).
- Plan pointer: `plans/epi-priors-likelihoods.plan.md`. User gate signed off:
  `examples/notebooks/17-priors-and-likelihoods.ipynb` (Uniform bounds density,
  true vs wrong SIR score, hierarchical `sd`).
- `KI18` route-today names the density pieces; status stays `none` until
  `BayesianModel` lands (this step + 15). No API-ledger row moved. No new
  `futureplans/` note. `futureplans/tb-scale-euler-xla-simplifier.md` remains
  open. Resolve `preprocess=` vs `prepare_fn` by using prepare_fn only.
- Branch was rebased onto `main` (after PR #31 fuse-incidence-scatter) before
  the PR; no stack dependency left.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §10.2
3. `docs/dev/run-stages.md` — `prepare_fn` is the run-start hook (no separate
   `preprocess=`)

### Do

Follow §10.2. Chains run vectorised by default so one compiled program serves
them all. **Do not add `preprocess=`** — use `FlowModel.compile(prepare_fn=...)`
for run-start transforms (yearly mixing stacks). Delete
`futureplans/wp10-preprocess-is-prepare-fn.md` when this lands.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step).

### Handoff

Set step 14 `done`, step 15 `next`. Record how the `preprocess` / `prepare_fn`
overlap was resolved.

---

## Step 15 — `feat/epi-posterior-runs`

**Landed:** feat/epi-posterior-runs, PR #34, 2026-09-24.

### Summary

A calibrated model is only useful once you can run the posterior forward under
several scenarios and summarise the difference between them. This step adds
batched posterior runs with bounded memory, quantile frames, and the
averted-burden differences the tuberculosis analyses report, in the frame
schemas those analyses already use. It closes `KI18`–`KI21` and `TM8`, taking
both models to 100% of their capability rows, unblocks textbook chapter 20, and
ships the calibration notebook.

### What the previous worker left you

- `BayesianModel` lives in `summer4.epi.calibration.model` (re-exported from
  `summer4.epi` / `summer4.epi.calibration`). API: `log_density` (unconstrained,
  jit-able), `find_map` → constrained dict, `sample(kind=...)` →
  `arviz.InferenceData`. Kinds: `nuts` (default), `aies`, `ess`, `sa`. Default
  `chain_method="vectorized"`.
- **No `preprocess=`.** Passing it raises `TypeError` naming
  `FlowModel.compile(prepare_fn=...)`. `futureplans/wp10-preprocess-is-prepare-fn.md`
  is deleted; corrections table records the decision.
- Solver failure: numpyro rejects non-finite factors, so a failed solve
  (`result.solver.ok` false) and NaN likelihoods become a large finite penalty
  (`-1e30`), not literal `-inf`. Likelihood dists use `validate_args=False` so
  NaN preds do not abort before that gate.
- Hierarchical prior scales on targets are sample sites via `_collect_priors` /
  `prior_sites`. `arviz` is in the `calibration` extra and default pixi env.
- Plan: `plans/epi-sampling.plan.md`. User gate: MAP claim added to
  `17-priors-and-likelihoods.ipynb` (smoke-tested in CI; visual sign-off still
  useful). Slow tests cover NUTS / AIES / SA 95% recovery on a small SIR.
- `KI18`–`KI21` / `TM8` stay open for this step. No new `futureplans/` note.
  `futureplans/tb-scale-euler-xla-simplifier.md` remains open.
- Phase J (`plans/calibration-toolkit.plan.md`) is already on `main`: after this
  step hands off, current position is step **24**, not 16. Correction for
  §10.3: `posterior_runs` must keep **per-draw outputs** (not only quantiles)
  so step 28 can spaghetti-plot; draw input should accept plain site dicts so
  step 28 can pass `Candidates` as well as `InferenceData`.

### Read first

1. `AGENTS.md`
2. `plans/tb-ports-feature-completeness.plan.md` §10.3, §10.4
3. `docs/evaluation/tb-ports.md` — the whole page; this step is what its verdict
   was waiting for
4. Corrections table row for §10.3 (per-draw outputs / `Candidates`)

### Do

Follow §10.3 and §10.4. Ship `examples/notebooks/18-calibration.ipynb` and port
textbook chapter 20. Leave the hand-written loss in
`docs/case-studies/age-stratified-seirs.ipynb` alone unless the user asks — it
is a record of what calibration cost before WP10. Keep per-draw outputs on the
`posterior_runs` result (see corrections).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `KI18`–`KI21` and `TM8`
moved. `docs/evaluation/tb-ports.md` must then read 23 of 23 and 9 of 9, with
the readiness table's `today` row equal to its `WP10` row. **User gate:**
`18-calibration.ipynb` and the chapter 20 port.

### Handoff

Set step 15 `done`, step 24 `next` (Phase J follows Phase F directly — see
*Landing order after step 14*; step 16 waits until step 28 lands). Phase F is
finished; both port repositories are now unblocked end to end.

---

## Step 16 — `feat/foi-susceptibility`

### Summary

The force of infection owns infectiousness weights but has no symmetric
susceptibility surface, so textbook chapter 15 — which is *about* that symmetry —
has to scale susceptibility with flow adjustments or by row-scaling a mixing
matrix, the very thing the chapter argues against. This step adds
`ForceOfInfection(susceptibility=...)` mirroring the infectiousness API, rewrites
the chapter onto it, and moves chapter 15 from `partial` to `full` — the last
textbook chapter outside the contact-survey block. It is independent of phases
B–F but is cheapest after step 8, whose selector-keyed weights it reuses.

### What the previous worker left you

- **Phases L and M (steps 31–44) land before you.** Step 35 replaced the
  per-pass child walks with one `rate_children`, so where
  `plans/wp17-foi-susceptibility.plan.md` (around lines 54 and 111) says to
  extend `ForceOfInfection.__field_paths__`, extend
  `ForceOfInfection.__rate_children__` instead. Its `__field_paths__` and
  `__flow_refs__` no longer exist. Check the Phase M handoffs for anything
  else that changed in `summer4.epi.infection`.

### Read first

1. `AGENTS.md`
2. `plans/wp17-foi-susceptibility.plan.md`
3. `futureplans/foi-susceptibility-surface.md`
4. `src/summer4/epi/infection.py`,
   `docs/textbook/15-susceptibility-infectiousness-matrices.ipynb`

### Do

Follow `plans/wp17-foi-susceptibility.plan.md`. Susceptibility is not
normalised, unlike infectiousness — say so in the docstring and test it. Delete
`futureplans/foi-susceptibility-surface.md` and its README bullet.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus textbook row 15 at `full`
with its `Blocker` cleared. **User gate:** the rewritten chapter 15.

### Handoff

Set step 16 `done`, step 17 `next`.

---

## Step 17 — `feat/contact-survey-data`

### Summary

Textbook chapters 16 to 19 are the four chapters summer4 cannot publish at all:
they are built on empirical contact-survey matrices, and there is no way to load,
validate or inspect one. This step adds a `ContactMatrix` to `summer4.epi` with
constructors from arrays, frames and the per-setting stacks these datasets ship
in, validation that names the offending value when a matrix is not square or a
band is out of order, and inspection including reciprocity error. It carries one
open question that must be settled with the user before coding — where the survey
data itself comes from.

### Read first

1. `AGENTS.md`
2. `plans/wp9-contact-surveys.plan.md`, *Step 17* and *Open question*
3. `docs/evaluation/coverage-ledger.md` — the WP9 paragraph
4. `src/summer4/epi/mixing.py`, `src/summer4/data.py`
5. `futureplans/trace-plot-backend-coupling.md`

### Do

**Put the open question in the summary you present**, and get an answer before
writing the loaders: the plan proposes shipping no data — loaders plus a
synthetic fixture, with the notebooks embedding or fetching a small public
extract — but that is a proposal, not a decision. Then follow
`plans/wp9-contact-surveys.plan.md`, *Step 17*.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step).

### Handoff

Set step 17 `done`, step 18 `next`. **Record the answer to the data question**;
steps 18 and 19 depend on it.

---

## Step 18 — `feat/contact-matrix-adaptation`

### Summary

A survey matrix is never in the shape a model needs: its age bands differ, it is
not reciprocal against the modelled population, and it describes a different
country's demography. This step adds rebinning onto the model's age property,
reciprocity correction, adaptation to another population under both density and
frequency conventions, calibratable scaling for interventions, and conversion to
the `MixingMatrix` the force of infection already accepts. Everything must
survive `jit`, since intervention scaling is a calibration target.

### Read first

1. `AGENTS.md`, especially *JAX is the primary runtime target*
2. `plans/wp9-contact-surveys.plan.md`, *Step 18*
3. The handoff under this step, for the data decision from step 17
4. `futureplans/mixing-matrix-per-call-normalisation.md`

### Do

Follow `plans/wp9-contact-surveys.plan.md`, *Step 18*. Build constant index
arrays at trace time and check with `jax.make_jaxpr` that jaxpr size does not
grow with the number of age bands. Ship
`examples/notebooks/15-contact-matrices.ipynb`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step). **User gate:**
`15-contact-matrices.ipynb`.

### Handoff

Set step 18 `done`, step 19 `next`.

---

## Step 19 — `docs/textbook-16-19`

### Summary

This step ports the four blocked textbook chapters — thinking about contact
surveys, understanding empiric contact data, implementing it, and adapting
mixing matrices — onto the API steps 17 and 18 built. It is documentation only,
but it is the proof that WP9 actually closed the gap: the chapters are the
acceptance test. It moves four textbook rows from `none` to `full`, which is the
largest single move left in the textbook ledger.

### Read first

1. `AGENTS.md`, especially *Documentation*
2. `plans/wp9-contact-surveys.plan.md`, *Step 19*
3. `plans/textbook-catchup.plan.md` — how earlier chapters were ported
4. `docs/evaluation/coverage-ledger.md`, textbook ledger

### Do

Follow `plans/wp9-contact-surveys.plan.md`, *Step 19*. Ported chapters carry the
source prose and figures with their BSD-2-Clause attribution, but every line of
code is written in current summer4 idiom — never a transliteration of summer2.
Every notebook on the site executes at build time, so `pixi run -e docs
docs-strict` is the real test here.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus textbook rows 16–19 at
`full` and the totals quoted in `docs/evaluation/index.md` refreshed. **User
gate:** all four chapters.

### Handoff

Set step 19 `done`, step 20 `next`. Track G is finished; the only textbook row
still short of `full` should be none. Then, once a release has been cut after
step 44, step 45 `next` (it is `blocked` until then).

---

## Step 20 — tb_macro port (`monash-emu/tb-macro-summer4`)

### Summary

This step stands up the first downstream repository: a pixi project depending on
summer4 by tag, reimplementing the tuberculosis macroeconomics model, and
proving numerical parity against golden outputs generated by the original
library before anything else is judged. It can start as soon as step 2 has
tagged — the model is implementable with hand-written glue at that point — and
each later summer4 package becomes a swap in this repo that must keep the
goldens green.

### Read first

1. `AGENTS.md`
2. `plans/tb-macro-summer4-port.plan.md`
3. `docs/evaluation/tb-ports.md` — the `TM*` rows and *Limitations that stay in
   the ports*

### Do

Follow `plans/tb-macro-summer4-port.plan.md`. This work is in a **different
repository**; the only change in this one is the handoff below. Note the
duplicate detection flows called out in the ports page: they are kept for parity
and documented, not cleaned up.

Cut from: n/a. Merges into: n/a.

### Exit checks

The port repository's own parity suite, green against the pinned tag.

### Handoff

Commit the handoff in **this** repository: set step 20 `done`, step 21 `next`,
and record which summer4 APIs the port had to work around, so the next package
can absorb them.

---

## Step 21 — Kiribati port (`monash-emu/kiribati-tb-summer4`)

### Summary

This step stands up the second downstream repository — the 160-compartment,
185-year Kiribati TB screening model with its ~150 derived outputs, twelve
scenarios and full Bayesian calibration. Unlike tb_macro it is not portable
early: it needs everything through step 15. The bar is the same, numerical
parity against goldens from the original library, and then the original analyses
re-run on numpyro.

### Read first

1. `AGENTS.md`
2. `plans/kiribati-tb-summer4-port.plan.md`
3. `docs/evaluation/tb-ports.md` — the `KI*` rows and *Limitations that stay in
   the ports*

### Do

Follow `plans/kiribati-tb-summer4-port.plan.md`, phase gates included. Two
limitations belong to the port, not to summer4: spectral normalisation must use
the symmetric eigenvalue routine to stay differentiable, and the Python loop over
age-band pairs in the mixing builder must be vectorised into one matrix per year
before the solve.

Cut from: n/a. Merges into: n/a.

### Exit checks

The port repository's parity suite, green against the pinned tag, and the
original analyses reproduced.

### Handoff

Set step 21 `done`. Steps 22–23 (phase I) are independent of this one and may
already have landed. If every step is `done`, write the handoff as a short
statement of what the next tranche of work should be, and open a new planning
session rather than inventing steps here.

---

## Step 22 — `feat/rate-array-dispatch`

**Landed:** feat/rate-array-dispatch, PR #21, 2026-09-21.

### Summary

This step makes NumPy's dispatch protocols work on rate expressions, so
`np.sin(Param("phase"))` builds a node instead of raising. Today the only
non-operator arithmetic available on a rate is a hand-maintained allowlist of
eight exported helpers (`exp`, `log`, `tanh`, `sqrt`, `floor`, `maximum`,
`minimum`, `clip`) — `tanh` is in, `sin` is not, and seasonal forcing needs
`sin`. You cannot reach for `jnp` instead, because `jnp.exp` is a
`PjitFunction` rather than a NumPy ufunc and JAX implements no dispatch hook at
all. The step adds `__array_ufunc__` / `__array_function__` to the four wrapper
types, carries the op as a canonical **string** so value-keyed jit digests
survive, and keeps every existing export as an alias. It lands on
`feat/rate-array-dispatch`, closes no ledger row, and is independent of every
other step.

**One open question to raise before starting:** the step deliberately changes
what `np.array([1.0, 2.0]) * Param("x")` does — today it returns an
object-dtype array of `BinOp`s, after the step it builds one node. Confirm the
user is happy with that before implementing (plan §22.5).

### Read first

1. `AGENTS.md`
2. `plans/rate-dispatch-and-defer.plan.md` — *Context*, *Ordering*,
   *Read first*, then all of *Step 22*
3. `docs/dev/rate-expressions.md` — the whole page, especially *The operator
   surface: a fixable mistake*
4. `docs/dev/run-stages.md`
5. `src/summer4/flows/rates.py` and `src/summer4/flows/algebra.py`
6. `src/summer4/results/output.py` and `src/summer4/jax/propertydata.py`

### Do

Follow `plans/rate-dispatch-and-defer.plan.md`, *Step 22*, in section order —
§22.2 (the canonical-name table) genuinely comes first, because the alias map
and the golden digests are what stop the change from silently doubling the jit
cache. Record the three golden `_rate_bytes` hex strings as test literals
before touching any source.

Then §22.3 (`resolve_op` with its deny-set), §22.4 (the shared dunder body on
all four types), §22.5 (the interop table, pinned as tests), §22.6 (widen
`UnaryOp.op` / `BinOp.op` to `str` with construction-time validation), §22.7
(tests), §22.8 (docs and the notebook).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus:

```bash
pixi run python -c "import numpy as np; from summer4 import Param; from summer4.flows.rates import _rate_bytes; \
  assert _rate_bytes(Param('x') * 2).hex() == '62696e6f703a6d756c6669656c64282778272c29636f6e73740000000000000040'; \
  assert np.multiply(Param('x'), 2) == Param('x') * 2; print('digests stable')"
```

### Handoff

Set step 22 `done` with its *Landed* line; set the next `planned` step `next`
and rewrite the *Current position* block. Record under step 23: whether the
`np.ndarray * RateOps` change caused any fallout, any ufunc you had to add to
`DENY_OPS` beyond the planned list, and whether `as_rate` widening to accept
arrays disturbed anything. If `__array_function__` turned out to need more than
the five allowlisted functions, say which and why.

---

## Step 23 — `feat/rate-defer`

**Landed:** feat/rate-defer, PR #22, 2026-09-21.

### Summary

This step gives arbitrary user code a first-class door into the rate slot.
summer2's `computegraph.defer(f)(param("y"), 5.1)` was two lines of library
code and the main entry point for modellers who are not software developers;
summer4 has the capability three times over and no comparable door. `Transform`
**cannot** be a rate (`rate=Transform(...)` raises `TypeError`), is documented
only as an adjustment precedence level, and carries a surprising `prev` first
argument; `derived_fn` needs a `NamedTuple` schema and disables parameter
hoisting model-wide. The step adds a `Defer` node and a `defer(fn)` curry.
Because a `Defer`'s dependencies arrive as explicit arguments it stages
*exactly* — a param-only `Defer` is run-stage and hoists — so the generic node
costs nothing the typed nodes were protecting. It lands on `feat/rate-defer`,
closes no ledger row, and is independent of step 22.

**Check one thing before starting** (plan *Ordering*): whether the
`_rate_bytes` totality fix has landed, with
`grep -n "return type(expr).__name__.encode()" src/summer4/flows/rates.py`.
Either answer is fine; the plan says what each means.

### What the previous worker left you

Phase I is finished. Step 8 stays the single `next` step. There is no step
24, and this handoff does not take the current position: the checker allows
only one current step, and compartment infectiousness has not landed.

- `kwargs` did not break any traversal. They are stored as a key-sorted tuple
  of pairs, so keyword order does not change the node. The keyword-order test
  passes.
- Initial-population R2 found a `Time()` argument without a new rule, but not
  by walking `__rate_children__` (plan §23.6 predicted a child walk; that
  prediction was slightly wrong). `Defer.__rate_stage__` returns `step` when
  any argument is step-stage, and the existing
  `rate_stage(...) != "run"` check in `set_initial_population` then raises.
  The error names `Time`. A param-only `Defer` is accepted.
- Do not generalise `__rate_children__` into `__children__` yet. Hoist is the
  only consumer. Flow-ref order, field paths and capture saving still use
  their own dunders. That remains recommendation item 3 in
  `docs/dev/rate-expressions.md`.
- `rate_stage` does pass `params_are_static`, despite the plan saying no
  change was needed. Without the flag a param-only `Defer` is run-stage even
  when parameters are dynamic. Zero-argument hooks keep the old call;
  a hook that accepts the keyword (or `**kwargs`) receives the flag.
- `futureplans/no-defer-equivalent.md` is deleted. `P2` stays `full`; its
  route now names `defer` first.
- The source-side `adjust=` bug is fixed on `fix/split-adjust-selector-side`:
  a bare trait of a property that flow's `split=` introduces selects the
  destination. `futureplans/split-adjust-selector-side.md` is deleted, and
  `pixi run -e docs docs-strict` passes.
- User gates: `examples/notebooks/15-array-dispatch.ipynb` and
  `examples/notebooks/16-deferred-functions.ipynb`. `pixi run notebook` is
  the sign-off; the suite only proves they execute.

### Read first

1. `AGENTS.md`
2. `plans/rate-dispatch-and-defer.plan.md` — *Context*, *Ordering*,
   *Read first*, then all of *Step 23*
3. `docs/dev/rate-expressions.md` — *The on-ramp is defer* and
   *What identity keying actually costs*. `futureplans/no-defer-equivalent.md`
   was deleted when this step landed.
4. `docs/dev/run-stages.md`
5. `src/summer4/flows/stages.py` (all of it), and `_eval_rate` plus
   `_collect_capture_meta` in `src/summer4/flows/compiled.py`
6. `docs/cookbook/01-custom-rates.ipynb` — the rung structure this step
   inserted into

### Do

Follow `plans/rate-dispatch-and-defer.plan.md`, *Step 23*. In short: the node
and curry (§23.2), the registered evaluator (§23.3), `__rate_stage__` plus the
one change `build_hoist_table` needs so a param-only argument inside a
step-stage `Defer` still hoists (§23.4), the `id()`-keyed digest with optional
`name=` (§23.5), and the descent rules that keep `FlowRef` ordering and
`Capture` saving working (§23.6).

Two things are easy to get wrong and are called out in the plan: **never**
derive the digest key from `fn.__qualname__` — every lambda is `<lambda>`, they
collide, and the failure is silently wrong numbers — and **do** test that a
`FlowRef` inside a `Defer` argument still forces the right topological order.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus the trace-counting test
from plan §23.7 item 6 must show 1 trace for fifty parameter draws against one
model and 50 for fifty rebuilds with an inline callable.

### Handoff

Set step 23 `done` with its *Landed* line; set the next `planned` step `next`
and rewrite the *Current position* block. Delete
`futureplans/no-defer-equivalent.md` and its `futureplans/README.md` entry in
the same commit. Record: whether `kwargs` support caused trouble in any
traversal, whether the initial-population R2 check found `Defer` arguments
without a new rule (plan §23.6 predicts it will), and whether the
`__rate_children__` hook should be generalised into the `__children__`
refactor that `docs/dev/rate-expressions.md` recommends as item 3.


---

## Step 24 — `feat/calib-candidates`

**Landed:** feat/calib-candidates, PR #35, 2026-09-24.

### Summary

This step opens Phase J, the composable calibration workflow toolkit. It ships
the shared value every later stage passes along — `Candidates`, a batch of
parameter points held in both unconstrained and constrained form with their
scores and a provenance record — plus the first three stages: a Latin hypercube
design over the priors, batched memory-bounded scoring, and keep-the-N-best. It
lands on `feat/calib-candidates` and closes `CW1`–`CW4` of the calibration
workflow ledger. It runs after step 15 has landed (the fixed landing order in
*Steps*); technically it depends only on step 14's `BayesianModel`.

### What the previous worker left you

- Phase F (WP10) is finished. Kiribati **23/23**, tb_macro **9/9**; readiness
  `today` equals the WP10 row. `KI18`–`KI21` and `TM8` are `full`.
- `BayesianModel.posterior_runs(draws, n=, burn_in=, seed=, scenarios=, batch_size=)`
  returns `PosteriorRuns` with `samples(scenario, output) → (n, t)`,
  `quantiles()` (time index, MultiIndex `(output, quantile)` string labels),
  and `differences(ref=, outputs={name: src}, at=, relative=)`.
- Draw input is `InferenceData`, a mapping of constrained site arrays, or any
  object with `.params` (ready for `Candidates`). Scenarios are
  `None` (baseline) or `Scenario(params=, model=, outputs=)`.
- Forward saves use the `OutputSet` alone (not target observation times) so
  trajectories stay on the dense grid.
- User gates: `examples/notebooks/18-calibration.ipynb`,
  `docs/textbook/20-calibration.ipynb`. Plan: `plans/epi-posterior-runs.plan.md`.
- Docs env now includes `numpyro` / `arviz` so chapter 20 executes at build.
- No new `futureplans/` note. `futureplans/tb-scale-euler-xla-simplifier.md`
  remains open.

### Read first

1. `AGENTS.md`
2. `plans/calibration-toolkit.plan.md` — *Context*, *Design* (all of it), then
   *Step 24*
3. `src/summer4/epi/calibration/model.py` and `priors.py` — what
   `BayesianModel` and `Prior` offer today
4. `docs/dev/run-stages.md`
5. `docs/evaluation/coverage-ledger.md` — *Calibration workflow ledger*

### Do

Follow the plan's *Step 24*. Create `src/summer4/epi/calibration/workflow/`
(re-exported as `from summer4.epi.calibration import workflow`). Add
`Prior.icdf` (host-side, `scipy.stats`; declare `scipy` in the `calibration`
extra), `BayesianModel.constrain` / `unconstrain`, `Candidates` with
`best`/`take`/`concat`/`to_frame`/`save`/`load`, `wf.lhs`, `wf.prior_draws`
and `wf.evaluate` (`jax.lax.map(..., batch_size=)`). Ship
`examples/notebooks/19-calibration-design.ipynb` (next free number if taken).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `CW1`–`CW4` moved to
`full` with the ledger's quoted *rows complete today* updated, and a
`jax.make_jaxpr` test showing `evaluate`'s program does not grow with M.
**User gate:** `19-calibration-design.ipynb` — the best 16 of the design
bracket the true parameter.

### Handoff

Set step 24 `done` with its *Landed* line; set step 25 `next`
and rewrite the *Current position* block. Record the final `Candidates` field
names and anything in the plan's *Design* that changed, because steps 25–28
build on it.

---

## Step 25 — `feat/calib-multistart`

**Landed:** feat/calib-multistart, PR #37, 2026-09-24.

### Summary

This step optimises from many starting points at once. `wf.optimize` runs every
start as one lane of a single compiled program — a `lax.scan` of optimiser
steps, vmapped over starts — in chunks, and between chunks it detects
convergence, freezes converged starts, restarts failed ones from a reserve of
design points, and (with `AutoTune`) probes a learning-rate grid before the main
run. The optimiser is any optax transformation; the default is Adam with
plateau reduction. It lands on `feat/calib-multistart` and closes `CW5`–`CW6`.

### What the previous worker left you

- `from summer4.epi.calibration import workflow as wf` re-exports `Candidates`,
  `StageRecord`, `lhs`, `prior_draws`, `evaluate`.
- `Candidates` fields: `sites`, `z` (unconstrained), `params` (constrained),
  `log_density`, `ok`, `history` (`StageRecord(stage, settings, seconds)`).
  Methods: `take`, `best`, `concat`, `to_frame`, `save`/`load`,
  `from_params`, `from_idata`. Failed solves: `ok = log_density > -1e29`.
- `Prior.icdf` is host-side (`scipy.stats`); `scipy>=1.11` is in the
  `calibration` extra. `bm.constrain` / `unconstrain` use
  `biject_to(prior.support)`; `bm.site_priors()` returns the Prior objects.
- `wf.evaluate` warms the potential then `jax.lax.map(bm.log_density, z,
  batch_size=)`; jaxpr size is independent of M.
- Plan pointer: `plans/calib-candidates.plan.md`. User gate:
  `19-calibration-design.ipynb` (best 16 bracket truth). CW1–CW4 are `full`.
- No new `futureplans/` note. Design section of the toolkit plan is unchanged
  for Candidates field names.

### Read first

1. `AGENTS.md` — especially *JAX is the primary runtime target*
2. `plans/calibration-toolkit.plan.md` — *Design*, *Optimisation driver*, then
   *Step 25*
3. Step 24's *What the previous worker left you*
4. `src/summer4/epi/calibration/model.py` — `find_map` and `_ensure_potential`

### Do

Follow the plan's *Step 25*. Promote the potential to a public
`bm.potential_fn`. Build the internal `_Method` protocol so step 26 can add a
backend without touching the driver. Ship
`examples/notebooks/20-calibration-multistart.ipynb` (loss traces per start).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `CW5`–`CW6` moved and a
jaxpr test showing the chunk program is independent of `max_steps` and of the
number of starts. **User gate:** `20-calibration-multistart.ipynb`.

### Handoff

Set step 25 `done`, step 26 `next`. Record the `_Method`
protocol as shipped, and any optax version constraint found (for example
`optax.contrib.reduce_on_plateau` availability in the `jax06` env).

---

## Step 26 — `feat/calib-gradient-free`

**Landed:** feat/calib-gradient-free, PR #38, 2026-09-24.

### Summary

This step adds a gradient-free backend to the same multi-start driver: CMA-ES
through evosax, a JAX-native library, so each generation's population is scored
with `vmap` inside the compiled program. It is for models whose gradients are
unavailable or unreliable, and it stays behind a new `gradient-free` extra so
the `calibration` extra stays light. It lands on `feat/calib-gradient-free`
and closes `CW7`.

**Open question to check before starting:** whether evosax resolves in the
`jax06` pixi env. If not, gate its tests with `importorskip` there and write a
`futureplans/` note — do not pin jax.

### What the previous worker left you

- `wf.optimize(bm, candidates, method=wf.Optax() | …, tuning=wf.AutoTune(),
  reserve=, chunk_steps=, max_steps=, seed=, batch_size=)` → `OptimizeResult`
  with `candidates`, `loss_trace` `(n_chunks, n_starts)`, `converged`,
  `restarts`, `learning_rate`, `history`.
- Internal `_Method` protocol: `init(z0, key) -> state`,
  `step(state) -> (state, z_best, loss_best)`. Optax backend is `_OptaxMethod`
  in `workflow/optimize.py`. Chunk runner: `vmap(scan(step))` via
  `_run_chunk_vmap`; host loop freezes converged lanes with `_batch_where`.
- `bm.potential_fn` is a public property (`-log_density`). Default Optax is
  `inject_hyperparams(adam)` + `optax.contrib.reduce_on_plateau` (present in
  jax06 / optax 0.2.8). AutoTune LR probe only when the opt state exposes
  `hyperparams['learning_rate']` (default Optax path).
- Parent package re-exports `optimize` as a function, which shadows the
  submodule name under `import …workflow.optimize` — use
  `importlib.import_module("summer4.epi.calibration.workflow.optimize")` in
  tests that need private helpers.
- Plan: `plans/calib-multistart.plan.md`. User gate:
  `20-calibration-multistart.ipynb`. CW5–CW6 are `full` (6 of 11).
- No new `futureplans/` note.

### Read first

1. `AGENTS.md`
2. `plans/calibration-toolkit.plan.md` — *Optimisation driver*, then *Step 26*
3. Step 25's *What the previous worker left you* and
   `src/summer4/epi/calibration/workflow/optimize.py`

### Do

Follow the plan's *Step 26*. Wrap evosax's ask/tell in the `_Method` adapter
only; nothing else may import evosax. Ship
`examples/notebooks/21-calibration-gradient-free.ipynb` comparing Optax and
CMA-ES loss against the number of model solves.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `CW7` moved. **User
gate:** `21-calibration-gradient-free.ipynb`.

### Handoff

Set step 26 `done`, step 27 `next`. Record the evosax version
pinned and how the `jax06` env was handled.

---

## Step 27 — `feat/calib-seeded-mcmc`

**Landed:** feat/calib-seeded-mcmc, PR #39, 2026-09-28.

### Summary

This step starts MCMC from the points the earlier stages found and decides how
long to run it. `wf.run_mcmc` seeds each chain from a `Candidates` value, then
samples in chunks until a configurable `StopRule` is met — by default split
R-hat below 1.05 and bulk ESS of at least 100, with optional divergence retry
(NUTS) and sample or wall-clock budgets. Non-convergence warns rather than
raises. It lands on `feat/calib-seeded-mcmc` and closes `CW8`–`CW9`.

### What the previous worker left you

- `wf.CMAES(sigma0=, population=)` implements `_Method` via evosax
  `CMA_ES` ask/tell (lazy import). Each step is one generation; cost is
  `population × starts` solves. Wired into `wf.optimize` alongside `Optax`.
- Extra: `summer4[gradient-free]` / pixi `evosax >=0.3.1,<0.4` on jax06 and
  jaxlatest — resolves without pinning jax. No `futureplans/` note.
- Plan: `plans/calib-gradient-free.plan.md`. User gate signed off:
  `21-calibration-gradient-free.ipynb`. CW7 is `full` (7 of 11).
- `_Method` protocol unchanged; CMAES state keys are `z`, `es_state`, `key`,
  `best_z`, `best_loss` (Optax uses `opt_state` instead of `es_state`/`key`).

### Read first

1. `AGENTS.md`
2. `plans/calibration-toolkit.plan.md` — *Seeded MCMC with automated run
   length*, then *Step 27*, then *Risks*
3. `src/summer4/epi/calibration/model.py` — `numpyro_model` and `sample`

### Do

Follow the plan's *Step 27*. Build `numpyro.infer.MCMC` inside the stage;
do not change `BayesianModel.sample`. Use `numpyro.diagnostics` for R-hat and
ESS, not arviz. Ship `examples/notebooks/22-calibration-seeded-mcmc.ipynb`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `CW8`–`CW9` moved.
**User gate:** `22-calibration-seeded-mcmc.ipynb` — an acceptance page with a
*What to check* box per section: starts are the design's best points, seeded
chains begin there, the run stops at the first chunk that clears the
`StopRule` (`MCMCRun.progress`), a budget stop warns and `extend` resumes it,
the posterior matches the exact one, seeding saves chunks when warmup is
short, `run_mcmc` equals its documented expansion, and `warmup_until` finds
the warmup knee of a two-rate model. The original claim —
seeded converges in fewer chunks — does not hold at 50 warmup steps on this
model; it holds at 0–10.

**Correction (composability):** the stage was rewritten before merge so the
caller builds numpyro's `MCMC` around any kernel. summer4 ships
`Candidates.init_params`, `wf.sample_until(mcmc, stop, init_params=)` returning
a resumable `wf.MCMCRun`, and `wf.StopRule` as the default stop callable (any
`row -> (converged, reason) | None` callable works). `wf.run_mcmc` is the
one-call convenience over those pieces. The plan's `kind=` string,
`SampleResult`, and built-in divergence retry are gone: a `max_divergence_frac`
breach now ends the run with reason `"divergences"`, and the retry is the
caller rebuilding `NUTS(..., target_accept_prob=0.95)`. Two further pieces:
`wf.warmup_until(make_mcmc, num_warmup, wf.WarmupRule())` grows NUTS warmup
(doubling, positions carried over) until R-hat, step-size agreement,
acceptance, divergences and tree depth pass on the second half of the warmup
draws — it takes an `MCMC` factory because numpyro cannot re-warm one object —
and `wf.replay(stop, samples, chunk)` applies a stop rule to existing draws.
`run_mcmc(kernel=)` became `run_mcmc(make_kernel=)` (a kernel cannot be shared
between `MCMC` objects) and gained `warmup=`. Every `MCMC.run` recompiles, so
each chunk costs a compile: see `futureplans/mcmc-chunk-recompile.md`.

### Handoff

Set step 27 `done`, step 29 `next` (this read step 28 until `CP1` was inserted
as step 29 on 2026-09-28). Record the `StopRule`
defaults as shipped and whether R-hat is meaningful for the ensemble kernels
(AIES/ESS) in practice.

---

## Step 28 — `feat/calib-outputs`

### Summary

This step closes Phase J with what a modeller looks at after calibrating:
sampled outputs as spaghetti plots and quantile ribbons with the targets
overlaid, and scenario outputs plotted against a reference. `posterior_runs`
(step 15) learns to take a `Candidates` value, so the same plots work for a
design's best points or optimised points, not only a posterior. An end-to-end
notebook composes every stage, plus two shorter compositions. It lands on
`feat/calib-outputs`, closes `CW10`–`CW11`, and needs step 15 merged.

### What the previous worker left you

- **The MCMC stage is composable, not the plan's shape** (see step 27's
  *Correction (composability)* and `AGENTS.md` § Composability). The caller
  builds numpyro's `MCMC`; summer4 ships `Candidates.init_params`,
  `wf.warmup_until(make_mcmc, num_warmup, wf.WarmupRule())`,
  `wf.sample_until(mcmc, stop, init_params=)` → resumable `wf.MCMCRun`
  (`samples`, `progress`, `diagnostics`, `idata`, `candidates(bm)`,
  `extend(stop)`), `wf.StopRule`, `wf.replay`, and `wf.run_mcmc` as the
  one-call convenience. There is no `SampleResult`: the plan's
  `plot_chains(sample_result)` should take an `MCMCRun` (use `.samples` and
  `.progress`), and `Candidates.from_idata(bm, run.idata, ...)` works on it.
- `StopRule` defaults as shipped: `rhat=1.05`, `ess=100`,
  `max_divergence_frac=None`, `max_samples=5000`, `max_seconds=None`.
  A divergence breach ends the run with reason `"divergences"`; there is no
  built-in retry. `WarmupRule` defaults: `min_warmup=100`, `rhat=1.1`,
  `max_step_size_ratio=3.0`, `accept_tolerance=0.15`,
  `max_divergence_frac=0.01`, `max_treedepth_frac=0.05`; `warmup_until`
  doubles up to `max_warmup=4000`.
- **R-hat for ensemble kernels (AIES/ESS):** not validated in practice.
  Walkers move together, so they are not the independent chains split R-hat
  assumes; treat it as indicative only. `sample_until` works with AIES (tested)
  and no longer requests the `diverging` field those kernels lack;
  `WarmupRule` judges them on R-hat alone.
- **Performance gotcha:** every `MCMC.run` is a fresh XLA compile inside
  numpyro, so every `sample_until` chunk costs one
  (`futureplans/mcmc-chunk-recompile.md`). Keep chunks large; for sweeps, run
  replicates as extra vectorized chains in one `MCMC` and use `wf.replay`
  (notebook 22 section F does this).
- Plan: `plans/calibration-toolkit.plan.md`. User gate signed off:
  `22-calibration-seeded-mcmc.ipynb`, rewritten as the model **acceptance**
  notebook: a *What to check* box per section, plots and objects to inspect,
  no asserts (those live in `tests/`). Write step 28's gate notebook the same
  way. CW8–CW9 are `full` (9 of 11).
- Seeding only saves chunks when warmup is short (notebook 22 section F); the
  step's original claim does not hold at 50 warmup steps on the one-rate model.
- **Step 29 (`CP1`) landed before you** (PR #44). `run(solver=)` takes a
  backend: `summer4.solvers.Diffrax(solver, stepsize_controller=, adjoint=,
  event=, progress_meter=)`, `Euler()`, or any `SolverBackend`; names and
  `rtol` / `atol` still work unchanged, so `bm.posterior_runs` and the
  workflow stages need no edits. New and useful here: `Result.final_state` /
  `final_time` (continue a run, e.g. from the end of a calibration window into
  a scenario), `SolverInfo.event`, and `CompiledModel.assemble_result`. Plan:
  `plans/solve-composable.plan.md`. User gate signed off:
  `23-solve-backends.ipynb`. `CX1`–`CX5` are `done` in the composability
  survey.
- Your gate notebook is **`25-calibration-workflow.ipynb`** (23 went to step
  29, 24 to step 30; 26 is Phase L's, 27 is reserved for Phase M).
- **Phase L is on `main`.** The user signed off notebook 26 on 2026-10-29, and
  PRs #56–#59 were merged down the stack into #55, which merged into `main`.
  **This step is already implemented on PR #48** (`feat/calib-outputs`, handoff
  commit 550329c, 2026-09-29), on a base older than Phase L and steps 46–47.
  Do not start over: merge `main` into `feat/calib-outputs`, retarget #48 onto
  `main`, resolve conflicts (keep both sides' ledger rows, then
  `pixi run coverage-write` / `composability-write`), adapt anything Phase L
  changed, rerun the exit checks, and stop for the notebook-25 user gate.
- **Steps 46 and 47 also landed before you** (PRs #60, #61): workflow stages
  take any `Posterior` (`NumpyroPosterior`), and notebooks 28 and 29 are taken.
- **Workers are Claude subagents now, not Cursor** (PR #62): haiku for clearly
  defined steps, sonnet for anything else. See
  [Running a step with tiered workers](#running-a-step-with-tiered-workers).
- **Phase L worker tally:**

  | Step | Final tier | Attempts | Escalated because |
  |---|---|---|---|
  | 31 | haiku | 1 | — |
  | 32 | haiku | 1 | — |
  | 33 | opus | 3 | an unrecorded deviation, then the plan's own wrong `defer` return annotation |
  | 34 | haiku | 1 | — |
  | 35 | opus | 2 | sonnet's code passed; its step plan omitted the deviations |

  No haiku attempt ever failed on code correctness. Every failure was
  bookkeeping, or an error in the master plan.
- **Phase L (steps 31–35) landed before you.** Its spellings are available in
  notebook 25:
  - `defer(f)(outputs.ref(...), Param(...))` applies a function to outputs;
  - `np.*` and the named helpers work on `outputs.ref(...)`;
  - likelihood `sd=` / `dispersion=` take expressions such as
    `np.exp(Param("log_k"))`;
  - `named(fn, name)` keys a callable for the jit cache.

  Phase M (steps 36–44) rewrites `OutputSet` internals after you and will
  update notebook 25's calls. Assert values, not node classes, in any test you
  add.
- **Step 30 (`CP2`) landed before you** (PR #45). The entry points now return
  run objects: `wf.optimize` → `wf.OptimizeRun` (`.candidates`, `.loss_trace`,
  `.best_params`, `.extend()`, cumulative `.history`); `bm.find_map` → the same
  (use `.best_params` for the dict); `bm.sample(kernel, init=, stop=)` → the
  `MCMCRun` (use `.idata`). `posterior_runs` accepts either run directly, and a
  `Scenario(outputs=...)` asks forward runs for outputs the fit never saved
  (notebook 24 section F: a six-month projection from four weeks of data).
  The plan's `plot_chains(sample_result)` should take an `MCMCRun`;
  `OptimizeResult` is now `OptimizeRun`. Plan: `plans/calib-composable.plan.md`.
  User gate signed off: `24-calibration-entry-points.ipynb`.
- **Write the gate on a model where the workflow matters.** The user rejected a
  one-rate SIR for notebook 24: every start converged to one point, so nothing
  was shown. Notebook 24 uses an SIR with both contact and recovery unknown,
  fitted to early-growth data only — a ridge of near-equal fits whose
  projections disagree. Reuse it for step 28's spaghetti plots and ribbons:
  they are only interesting when the fits disagree. `BacksolveAdjoint` is refused by diffrax with summer4's
  `SaveAt(subs=...)`; use the default or `DirectAdjoint()` for gradients.

### Read first

1. `AGENTS.md`
2. `plans/calibration-toolkit.plan.md` — *Post-calibration outputs*, then
   *Step 28*
3. `docs/dev/plotting.md` and `futureplans/trace-plot-backend-coupling.md`
4. Step 15's section and the `posterior_runs` source it shipped

### Do

Follow the plan's *Step 28*. Plotly, imported lazily, added to the
`calibration` extra. Do not touch `Output.plot`. Ship
`examples/notebooks/25-calibration-workflow.ipynb` (23 and 24 were taken by
steps 29 and 30, which landed first).

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `CW10`–`CW11` moved; the
ledger must then read *Calibration workflow rows complete today: **11 of
11***. **User gate:** `25-calibration-workflow.ipynb`, run in both pixi envs.

### Handoff

Set step 28 `done`, step 36 `next` (Phase M of the lazy-idiom unification;
Track G resumes at step 16 after step 44 — see *Landing order after step 14*). Phase J is finished; record which stages users should reach
for first.


---

## Step 29 — `feat/solve-composable`

**Landed:** feat/solve-composable, PR #44, 2026-09-28.

### Summary

This step makes the solve composable (`CP1` of
{doc}`../evaluation/composability`). `run(solver=)` takes a solver backend
object: `summer4.solvers.Diffrax(solver, stepsize_controller=, adjoint=,
event=, progress_meter=)` holding the caller's own diffrax objects, or
`Euler()`, or anything implementing the public `SolverBackend` protocol.
Names and `rtol` / `atol` stay as sugar. `SolveSpec` becomes public, `run`
becomes a documented composition of public steps, and `Result` gains
`final_state` / `final_time` so a run can be continued. It lands on
`feat/solve-composable` and closes `CX1`–`CX5`.

### Read first

1. `AGENTS.md` (§ *Composability is a design goal*)
2. `plans/solve-composable.plan.md`
3. {doc}`../evaluation/composability` — rows `CX1`–`CX5`
4. `src/summer4/flows/compiled.py` (`CompiledModel.run`) and `src/summer4/solvers/`

### Do

Follow the plan. Existing calls (`solver="dopri5", rtol=, atol=`) must keep
working unchanged. Ship `examples/notebooks/23-solve-backends.ipynb` as an
acceptance page (notebook 22's style). Set `CX1`–`CX5` to `done` in the survey
in the same commit as the code, then `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `23-solve-backends.ipynb`.

### Handoff

Set step 29 `done`, step 30 `next` (this read step 28 until `CP2` was inserted
as step 30 on 2026-09-28). Record in step 28's *What the previous worker left
you* anything that changes how step 28 calls `run` (for example
`final_state`).


---

## Step 30 — `feat/calib-composable`

**Landed:** feat/calib-composable, PR #45, 2026-09-29.

### Summary

This step rebuilds the calibration entry points on the composable workflow
pieces (`CP2` of {doc}`../evaluation/composability`). The optimiser backend
protocol becomes public (`wf.OptimizeBackend`, `wf.OptimizeMethod`), and
`wf.optimize` returns a resumable `wf.OptimizeRun` with `.extend()` and a
cumulative history. `BayesianModel.find_map` becomes a one-start
`wf.optimize` and `BayesianModel.sample` a model-bound `wf.run_mcmc` taking a
caller-built numpyro kernel and `Candidates` seeds; both return the run
object. It lands on `feat/calib-composable` and closes `CX16`–`CX19` and
`CX24`.

### Read first

1. `AGENTS.md` (§ *Composability is a design goal*)
2. `plans/calib-composable.plan.md`
3. {doc}`../evaluation/composability` — rows `CX16`–`CX19`, `CX24`
4. `src/summer4/epi/calibration/workflow/optimize.py`, `mcmc.py`, and
   `BayesianModel.sample` / `find_map` in `src/summer4/epi/calibration/model.py`

### Do

Follow the plan. Update every caller it lists in the same branch. Ship
`examples/notebooks/24-calibration-entry-points.ipynb` as an acceptance page.
Set the closed findings to `done` in the survey in the same commit as the
code, then `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`
and `pixi run -e docs docs-strict` (the textbook chapter 20 calls change).
**User gate:** `24-calibration-entry-points.ipynb`.

### Handoff

Set step 30 `done`, step 28 `next`. Record in step 28's *What the previous
worker left you* that `sample` / `find_map` / `optimize` now return run
objects (`.idata`, `.best_params`, `.candidates`).

(Re-sequenced 2026-10-14: step 31 `next`. Phase L, steps 31–35, was inserted
ahead of step 28, which now follows step 35.)

(Re-sequenced 2026-10-19: step 46 `next` beside step 31. Step 46 was cut from
`main` while step 31 was current and does not move *Current position*.)

---

## Step 31 — `fix/likelihood-scale-expr`

**Landed:** fix/likelihood-scale-expr, PR #55, 2026-10-15.
**Worker:** Cursor claude-haiku-5-5-thinking-high (haiku); checker sonnet; attempts 1 (haiku, with two resumes of the same chat: the gate-model switch and a text fix); receipts 20261014-213438, 20261014-214404, 20261014-214801.

### Summary

Likelihood `sd=` and `dispersion=` accept any parameter-only rate expression,
such as `np.exp(Param("log_k"))`, not only a bare `Param`. `resolve_scale`
routes every `RateOps` through `eval_closed`. It lands on
`fix/likelihood-scale-expr` and closes `CX26`. It also creates the Phase L gate
notebook `26-lazy-idiom-bridges.ipynb`.

### What the previous worker left you

- **This step was inserted on 2026-10-14**, ahead of step 28, by the plan
  `plans/unified-lazy-idiom.plan.md` (the user chose to run Phase L before step
  28, and Phase M after it). Read that plan's *Context* and *Execution model*
  first.
- **This is the first step run with tiered workers, with Cursor writing all
  the code.** Follow
  [Running a step with tiered workers](#running-a-step-with-tiered-workers)
  exactly. Record the worker line in the handoff, because it is the first data
  point on how far the haiku tier gets.
- There is no checkout on the mini yet, so the heavy checks run locally.

### Worker

Implementer: **haiku**, delegated to Cursor
(`--model claude-haiku-5-5-thinking-high`). Checker: **sonnet**.
Escalate per [Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/epi/calibration/likelihoods.py`, `tests/test_epi_calibration.py`,
`examples/notebooks/26-lazy-idiom-bridges.ipynb` (new),
`plans/likelihood-scale-expr.plan.md` (new step plan).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 31*
3. {doc}`../evaluation/composability`: rows `CX26` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 31* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/likelihood-scale-expr.plan.md`: one line saying
"Implements Step 31 of `unified-lazy-idiom.plan.md`", followed by every
deviation and its reason.

Notebook: `26-lazy-idiom-bridges.ipynb` section A (new notebook), in the
acceptance style: a *What to check* box per section, a titled Plotly plot or a
displayed object, and no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- No branch of `resolve_scale` returns a `RateOps`.
- The existing `Prior`/`FieldRef` tests are untouched and green.
- `resolve_scale(Param("a")*2, {"a": 1.5}) == 3.0` is tested, and so are the
  jit, grad and `Time()`-raises cases.
- CX26 is `done` in the composability survey.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `26-lazy-idiom-bridges.ipynb` section A (new notebook).

### Handoff

Set step 31 `done`, step 32 `next`.

---

## Step 32 — `feat/output-ufuncs`

**Landed:** feat/output-ufuncs, PR #56, 2026-10-15.
**Worker:** Cursor claude-haiku-5-5-thinking-high (haiku); checker sonnet; attempts 1 (haiku); receipts 20261015-061721.

### Summary

`np.exp`, `np.sin`, `np.maximum`, `np.clip` and the named helpers (`tanh`,
`maximum`, ...) work on `outputs.ref(...)`. They use the shared `algebra`
dispatch in a new `output_expr` mode. `Param("s") * outputs.ref("x")` works too.
It lands on `feat/output-ufuncs` and closes `CX27`.

### What the previous worker left you

- **Cut this branch from `fix/likelihood-scale-expr`, not `main`.** Step 31's
  PR (#55) is waiting for the user gate, and the user asked for Phase L to keep
  going without pausing. Steps 32–35 are therefore stacked: each PR targets
  the previous step's branch. Once a lower PR merges, retarget the next one
  onto `main`.
- **Notebook 26's gate model is SEIRS, not SEIR.** It has waning immunity at
  `omega` = 1/120 per day. Without waning, the first wave burns out in about 40
  of the 104 weeks, which leaves the dispersion likelihood uninformative.
  Reuse the model as it is for section B.
- **`jupyter nbconvert` is not installed** in the pixi environment. Check that
  the notebook executes with `pixi run pytest tests/test_notebooks.py -q -k 26`,
  which runs it in about 3 s.
- **Write Cursor briefs to a file and pass them with `-f`.** A brief passed as a
  shell string in double quotes loses its backticked names to command
  substitution; that is how `eval_closed` vanished from the CX26 row on the
  first attempt.
- `resolve_scale` now routes every `RateOps`, including a bare `FieldRef`,
  through `eval_closed`. Nothing else in `summer4.flows` changed.

### Worker

Implementer: **haiku**, delegated to Cursor
(`--model claude-haiku-5-5-thinking-high`). Checker: **sonnet**.
Escalate per [Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/algebra.py`, `src/summer4/flows/rates.py`,
`src/summer4/results/outputset.py`, `tests/test_output_expr_dispatch.py` (new),
notebook 26, `plans/output-ufuncs.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 32*
3. {doc}`../evaluation/composability`: rows `CX27` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 32* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/output-ufuncs.plan.md`: one line saying "Implements
Step 32 of `unified-lazy-idiom.plan.md`", followed by every deviation and its
reason.

Notebook: `26-lazy-idiom-bridges.ipynb` section B, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- `DENY_OPS` still refuses comparisons.
- No new alias map was introduced.
- The ndarray-left and RateOps-left cases are tested.
- The tests assert evaluated values, not node classes or `kind` strings.
- CX27 is `done`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `26-lazy-idiom-bridges.ipynb` section B.

### Handoff

Set step 32 `done`, step 33 `next`.

---

## Step 33 — `feat/output-defer`

**Landed:** feat/output-defer, PR #57, 2026-10-15.
**Worker:** Cursor claude-opus-5-5-high (opus); checker opus (fresh context); attempts 3 (haiku → sonnet → opus); receipts 20261015-064127, 20261015-065650, 20261015-070319.

### Summary

`defer(f)(outputs.ref("incidence"), Param("delay"))` builds a post-solve node.
It is the port of summer2's `Function(f, [DerivedOutput(...), Parameter(...)])`,
with a documented return contract. The gate model gains notifications (delayed
incidence). It lands on `feat/output-defer` and closes `CX28`.

### What the previous worker left you

- **Stacked again.** Cut from `feat/output-ufuncs`; the PR targets it (#56,
  itself on #55). Retarget once the lower PRs merge.
- `OutputExpr` now has `__array_ufunc__` / `__array_function__` (mode
  `output_expr` in `algebra._apply_mode`, which calls `outputset._coerce` and
  `outputset._binary`). The `rates` helpers (`_unary`, `_binary`, `clip`) build
  `OutputExpr` nodes when an operand is one, and `RateOps` operators return
  `NotImplemented` against an `OutputExpr`. Your `defer` branch sits alongside
  these; `_is_output_expr` in `rates.py` is the helper to reuse.
- Comparisons on an `OutputExpr` raise `ValueError` (via `DENY_OPS`), not
  `TypeError`.
- Section B of notebook 26 has two wording nits the checker flagged (an unused
  `tanh` mention; "scores exactly like" in row B). The step 33 brief asks
  Cursor to fix them while it edits the notebook.

### Worker

Implementer: **haiku**, delegated to Cursor
(`--model claude-haiku-5-5-thinking-high`). Checker: **sonnet**.
Escalate per [Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/rates.py` (`defer`), `src/summer4/results/outputset.py`,
`tests/test_output_defer.py` (new), notebook 26, `plans/output-defer.plan.md`
(new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 33*
3. {doc}`../evaluation/composability`: rows `CX28` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 33* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/output-defer.plan.md`: one line saying "Implements
Step 33 of `unified-lazy-idiom.plan.md`", followed by every deviation and its
reason.

Notebook: `26-lazy-idiom-bridges.ipynb` section C, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- `tests/test_rate_defer.py` is untouched and green.
- Both return branches (an `Output`, and a same-shape array) are tested, plus
  the bad-shape error.
- An output passed as a keyword argument is saved by `plan()`.
- CX28 is `done`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `26-lazy-idiom-bridges.ipynb` section C.

### Handoff

Set step 33 `done`, step 34 `next`.

---

## Step 34 — `feat/named-callables`

**Landed:** feat/named-callables, PR #58, 2026-10-15.
**Worker:** Cursor claude-haiku-5-5-thinking-high (haiku); checker sonnet; attempts 1 (haiku, two resumes for brief-permitted doc fixes); receipts 20261015-071856.

### Summary

`named(fn, "seasonal")` gives any callable hook a stable digest key: Transform,
SaveFn, derived_fn, prepare_fn, InitialPopulation callables and FOI `kind`.
Rebuilding a model with a fresh closure therefore hits the jit cache, under the
same contract as `defer(name=)`. It lands on `feat/named-callables` and closes
`CX7`.

### What the previous worker left you

- **Stacked:** cut from `feat/output-defer` (PR #57, on #56 and #55).
- **Step 33 needed all three tiers.**
  - Haiku's work was correct but left a deviation unrecorded.
  - Sonnet then followed the master plan's `Defer | OutputExpr` return annotation, which an opus
    checker showed breaks mypy for the documented spellings.
  - `defer` now returns `Callable[..., Any]` (see *Corrections to committed plans*).
  - Lesson for briefs: when a plan prescribes a type annotation, ask the implementer to prove it
    with a `/tmp` mypy probe of the user-facing spellings.
- `Defer.__rate_bytes__` is unchanged by step 33. Your `_callable_key` change there must keep the
  unnamed encoding (`str(id(fn))`), so the `tests/test_rate_dispatch.py` goldens stay
  byte-identical.
- The step 34 brief also carries two cosmetic notebook-26 and step-plan fixes from the step 33
  review.

### Worker

Implementer: **haiku**, delegated to Cursor
(`--model claude-haiku-5-5-thinking-high`). Checker: **sonnet**.
Escalate per [Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/rates.py`, `compiled.py`, `initial.py`, `flows/__init__.py`,
`src/summer4/__init__.py`, `src/summer4/results/plan.py`,
`src/summer4/epi/infection.py`, `docs/dev/rate-expressions.md`,
`tests/test_named_callables.py` (new), notebook 26,
`plans/named-callables.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 34*
3. {doc}`../evaluation/composability`: rows `CX7` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 34* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/named-callables.plan.md`: one line saying "Implements
Step 34 of `unified-lazy-idiom.plan.md`", followed by every deviation and its
reason.

Notebook: `26-lazy-idiom-bridges.ipynb` section D, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- Every digest that keys on a callable goes through `_callable_key`. The
  remaining `id(` uses (hoist slots, the jit cache) are allowed.
- `tests/test_rate_dispatch.py` goldens are green.
- `derived_fn=named(f, "d")` still validates its `ComputedValue` schema.
- CX7 is `done`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `26-lazy-idiom-bridges.ipynb` section D.

### Handoff

Set step 34 `done`, step 35 `next`.

---

## Step 35 — `fix/rate-children-fold`

**Landed:** fix/rate-children-fold, PR #59, 2026-10-15.
**Worker:** Cursor claude-opus-5-5-high (opus); checker opus (fresh context); attempts 2 (sonnet → opus; sonnet's code passed, its step plan omitted the deviations); receipts 20261015-080724 and its resumes, plus the opus fix-up.

### Summary

One `rate_children(expr)` replaces the duplicated child walks, so a custom node
needs only `__rate_children__` and `__rate_bytes__`. This fixes `FlowRef`s lost
under `ForceOfInfection` (never topologically ordered) and capture metadata lost
under `TableInterp` / `Lookup`. A characterisation test is committed first. It
lands on `fix/rate-children-fold` and closes `CX29`, which finishes Phase L.

### What the previous worker left you

- **Stacked:** cut from `feat/named-callables` (PR #58, on #57, #56, #55).
- `_callable_key` (`src/summer4/flows/rates.py`) is the only place a digest keys on a callable.
  `ForceOfInfection.__rate_bytes__` now uses it for a callable `kind`. Leave `__rate_bytes__`
  alone in this step: the refold must not change `_rate_bytes` or `_eval_rate`.
- **Run this step as two Cursor delegations** (briefs `step-35a-sonnet.md` and
  `step-35b-sonnet.md`). Commit the characterisation test after the first, before delegating the
  refactor.
- The 35b brief also carries two cosmetic notebook-26 title-cell fixes from the step 34 review.
- **Lesson from step 34:** a brief's "Also fix" list must also widen its *Constraints* file list.
  Otherwise a careful implementer refuses the edit, rightly.

### Worker

Implementer: **sonnet**, delegated to Cursor (`--model claude-sonnet-5-5-high`).
Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/rates.py`, `stages.py`, `compiled.py`, `flows/__init__.py`,
`src/summer4/epi/infection.py`, `docs/dev/rate-expressions.md`,
`docs/cookbook/01-custom-rates.ipynb`,
`examples/notebooks/14-custom-rate-nodes.ipynb`, `tests/test_rate_children.py`
(new), notebook 26, `plans/rate-children-fold.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 35*
3. {doc}`../evaluation/composability`: rows `CX29` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 35* exactly. Delegate it to Cursor
as **two** tasks: first the characterisation test (commit it), then the
refactor. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/rate-children-fold.plan.md`: one line saying
"Implements Step 35 of `unified-lazy-idiom.plan.md`", followed by every
deviation and its reason.

Notebook: `26-lazy-idiom-bridges.ipynb` section E, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- The characterisation commit precedes the refactor (`git log`), and its later
  diff touches only lines marked `# fixed in step 35`.
- The `tests/test_rate_dispatch.py` goldens are green.
- `test_hoisting.py` and `test_rate_defer.py` are untouched.
- `ForceOfInfection` has `__rate_stage__` returning `"step"`, so a
  parameter-only FOI is never hoisted whole.
- CX29 is `done`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `26-lazy-idiom-bridges.ipynb` section E.

### Handoff

Set step 35 `done`, step 48 `next`. Phase L is finished. Record in step 28's
*What the previous worker left you* which Phase L spellings notebook 25 may use,
and the worker-tier tally for steps 31–35.

---

## Step 36 — `feat/stage-lattice`

**Landed:** feat/stage-lattice, PR #96 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude haiku; checker sonnet; attempts 1 (haiku).

### Summary

Stages become an ordered lattice `run < step < post` with one `join_stages` helper. A `"post"`
stage is accepted by the stage machinery and rejected by flow rates, initial populations and
`eval_closed`. No post-solve node exists yet, so nothing a user can write changes. The step also
teaches `check-branch` that a PR into an `integrate/` branch needs no notebook. It lands on
`feat/stage-lattice`, and it creates `integrate/phase-m` from `main` first.

### Worker

Implementer: **haiku** (Claude worker subagent). Checker: **sonnet**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/stages.py`, `rates.py`, `compiled.py`, `initial.py`, `__init__.py`,
`scripts/check_feature_branch.py`, `docs/dev/run-stages.md`, `AGENTS.md`,
`tests/test_stage_lattice.py` (new), a test of `check_feature_branch`,
`plans/stage-lattice.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 36*
3. `docs/dev/run-stages.md`
4. `src/summer4/flows/stages.py`, whole; `Defer` in `src/summer4/flows/rates.py`

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 36* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 36 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 36*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 36 `done`, step 37 `next`.

---

## Step 37 — `feat/post-stage-nodes`

**Landed:** feat/post-stage-nodes, PR #97 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude sonnet; checker opus; attempts 1 (sonnet).

### Summary

Post-solve quantities become `RateOps` nodes in a new `results/expr.py`: `Saved`, `OutputRef`,
`PostOp` and `PostValue`, with an evaluator `eval_post` that gives the values
`OutputSet.evaluate` gives today, and a per-call memo. `OutputSet` is not switched yet. It lands
on `feat/post-stage-nodes`.

### What the previous worker left you

- Step 36 landed as planned (PR #96). `join_stages` is exported from `summer4.flows`;
  `_reject_post_roots` in `compiled.py` runs for every flow straight after `topo_sort`.
- `OutputSet`'s `_coerce` (`results/outputset.py`) tests `rate_stage(value) == "step"`, so a
  post-stage `RateOps` would fall into its `kind="param"` branch. Nothing builds one through
  `_coerce` in this step (your nodes are evaluated by `eval_post`, not stored in an
  `OutputSet`); step 38 deletes `_coerce`. Do not route post nodes through it.
- No test covers a post-stage split proportion being rejected at `compile`; add one to
  `tests/test_stage_lattice.py` if you touch that file (the code path exists).
- Everything runs on the laptop: `/Users/s/dev/EMU/worktrees/laptop-run.sh <worktree> <pixi task>`.
  `pixi run test` takes about 14 minutes there.

### Worker

Implementer: **sonnet** (Claude worker subagent). Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/results/expr.py` (new), `src/summer4/results/outputset.py` (two helpers move to
`expr.py`; imports),
`tests/test_post_nodes.py` (new), `plans/post-stage-nodes.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 37*
3. `src/summer4/results/outputset.py`, whole: `OutputExpr`, `_coerce`, `_apply_deferred`, `evaluate`
4. `src/summer4/results/plan.py`: the save specs and `_quantity_bytes`

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 37* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 37 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 37*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 37 `done`, step 38 `next`.

---

## Step 38 — `feat/outputset-on-rate-nodes`

**Landed:** feat/outputset-on-rate-nodes, PR #98 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude sonnet; checker opus; attempts 2 (sonnet).

### Summary

`OutputSet` stores `RateOps` and evaluates with `eval_post`; `OutputExpr` and `_coerce` are
deleted, leaving one expression language. This is a refactor: every spelling that works on
`main` keeps its value; the new spellings are step 53, apart from three the one node set gives
for free (a parameter-only output such as `outputs["r0"] = Param("b") / Param("g")` among them). Post-op methods move to
`RateOps`, and `Param("x")["at"]` is the path escape for the names they take. It lands on
`feat/outputset-on-rate-nodes` and closes `CX30`.

### What the previous worker left you

Step 37 landed as planned (PR #97): `results/expr.py` holds `Saved`, `OutputRef`, `PostOp`,
`PostValue`, `as_post`, `apply_deferred`, `OUTPUT_CALLS`, `POST_METHODS` and `eval_post`. Its
checker left these for you. **Each one overrides the plan's step 38 text where they differ.**

1. **`as_post` must pass every plain value through unchanged.** Today `_coerce` hands a
   number or array to the evaluation exactly as written. Step 37's `as_post` sends floats and
   ndarrays through `as_rate`, which turns an ndarray into a float64 `ArrayConst` (so an integer
   index array or a boolean mask passed to `defer` loses its dtype) and a `np.float32` into a
   Python float. Change `as_post` to: a `RateOps` as is; a save spec → `Saved`; **any other
   value `_is_numeric` accepts → `PostValue`**; otherwise the `TypeError`. `as_rate` is no
   longer called from `as_post`. Update the step 37 tests that pinned the old order.
2. **Coerce with `as_post` wherever a post operand is involved.** The `RateOps` dunders, the
   ufunc dispatch, `_unary` / `_binary` / `clip` and `Defer`'s arguments all coerce with
   `as_rate` today, so `Saved(x) * 2` becomes `Const(2.0)`, `Saved(x) * jnp.ones(3)` raises, and
   `Defer(f, ref, 3)` passes `3.0`. The plan's one coercion rule (Do 5) covers the first four.
   For `Defer`: the `defer(...)` wrapper applies `as_post` to every argument when any argument
   is post-stage or a save spec, and `Defer.__init__` must not re-coerce a `RateOps` it is
   given. Test the natural spellings: `ref ** 2`, `ref * jnp.ones(n)`, `ref + np.arange(n)`
   (integer array), and a deferred function receiving `3`, `True`, an integer ndarray and a
   `np.float32` unchanged (type and dtype).
3. **Parity must cover more than values.** `tests/test_post_nodes.py` compares data only. When
   you turn its rows into value tests, also assert for each row whether the result is an
   `Output` or an array, and for an `Output` its `times`, `dims` and dtype.
4. **`Saved` reports no children**, so `_field_paths` and `_flow_refs` do not see inside
   `Saved(SavedExpr(expr))`. `OutputSet._leaves` collects the `SavedExpr`, and the solve's save
   plan reads its flows (`SavePlan.flow_reads`), so nothing needs to change for the solve. If
   you add any walk that needs the parameters or flows an output reads, walk `SavedExpr.expr`
   too.
5. `PostOp` uses dataclass equality, so comparing or hashing one whose `args` hold an ndarray
   raises. Declare `PostOp` with `eq=False` (identity equality, as `PostValue` has); nothing
   needs structural equality of post nodes, and the lift memo and `eval_post`'s memo are keyed
   by identity.
6. `eval_post` calls `rate_stage(node)` at every node, which re-walks the subtree each time
   (quadratic in depth). Keep one `dict[int, Stage]` per `eval_post` call, beside the memo.
7. Minor, accept: `PostOp` evaluates its arguments before checking the receiver, so with
   `params=None` a `with_values(<parameter expression>)` on a non-`Output` receiver reports the
   missing parameters first. And `Defer` passes keyword arguments in sorted order.

Everything runs on the laptop: `/Users/s/dev/EMU/worktrees/laptop-run.sh <worktree> <pixi task>`.
`pixi run test` takes about 13 minutes there (1291 tests).

### Worker

Implementer: **sonnet** (Claude worker subagent). Checker: **opus**, then a second read-only
review by the top-tier model before the merge. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/rates.py`, `algebra.py`, `src/summer4/results/outputset.py`, `plan.py`,
`expr.py`, `__init__.py`, `src/summer4/__init__.py`, `docs/dev/rate-expressions.md` and any
docs page that names `OutputExpr`, `tests/test_output_set.py` and `tests/test_output_defer.py`
(the named assertions only), `tests/test_save_expressions.py` (one named test),
`tests/test_post_nodes.py`, `tests/test_docs_idiom.py`, `CHANGELOG.md`,
`docs/evaluation/composability.md`, `plans/outputset-on-rate-nodes.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 38*
3. {doc}`../evaluation/composability`: row `CX30`
4. `src/summer4/results/expr.py` and `outputset.py`, whole; the `RateOps` dunders, `defer`,
   `as_rate`, `_unary` and `_binary` in `src/summer4/flows/rates.py`; `_apply_mode` in `algebra.py`

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 38* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 38 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Set `CX30` to `done` in {doc}`../evaluation/composability` in the same commit as the code,
then run `pixi run composability-write`.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 38*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`, then `pixi run test-all` and `pixi run -e docs docs-strict`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 38 `done`, step 53 `next`.

---

## Step 39 — `feat/shared-nodes-and-fields`

**Landed:** absorbed, 2026-12-21. The per-call memo, `Item`, `field_refs`, `Params()` and
`StateArray()` landed with steps 40 and 41 on `feat/save-expressions` (PR #83, 2026-11-19).
What was left, `RateOps.__getitem__` and the non-iterable `RateOps`, is in steps 38 and 53 of
`plans/phase-m-revised.plan.md`. Nothing below this line is to be run.

### Summary

Two additions:

- A sub-expression object used by several flows is evaluated once per
  vector-field call, through a per-call memo.
- `field_refs(expr, Schema)` reads fields of a structured `defer` result with
  typed access, using the new `Item`, `StateArray()` and `Params()` nodes.

Together they let a new-idiom model replace `derived_fn` and keep parameter
hoisting. It lands on `feat/shared-nodes-and-fields`.

### Worker

Implementer: **sonnet** (Claude worker subagent).
Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/rates.py`, `compiled.py`, `stages.py`, `flows/__init__.py`,
`src/summer4/__init__.py`, `tests/test_shared_nodes.py` (new), notebook 27,
`plans/shared-nodes-and-fields.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 39*
3. {doc}`../evaluation/composability`: rows `CX30`–`CX34` and packages `CP5` /
   `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 39* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/shared-nodes-and-fields.plan.md`: one line saying
"Implements Step 39 of `unified-lazy-idiom.plan.md`", followed by every
deviation and its reason.

Notebook: `27-unified-lazy-idiom.ipynb` section C, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- The memo never bypasses a hoist slot.
- The jaxpr `sin`-count test is present and asserts exactly one equation.
- `Params()` contributes no `_field_paths`.
- The `hoist=False` equivalence tests are green.
- The new-idiom equivalence test matches the `derived_fn` model for `hoist` on
  and off.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `27-unified-lazy-idiom.ipynb` section C.

### Handoff

Set step 39 `done`, step 40 `next`.

---

## Step 40 — `feat/save-expressions`

**Landed:** feat/save-expressions, PR #83, 2026-11-19; standalone, see the corrections table (*Steps 36–41*).

### Summary

`outputs["foi"] = <step-stage expression>` is saved during the solve, through a
`SavedExpr` quantity and `SaveContext.evaluate`. `SaveFn` and `ComputedValue`
are deprecated. It lands on `feat/save-expressions` and closes `CX32`.

### Worker

Implementer: **sonnet** (Claude worker subagent).
Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/results/plan.py`, `eval.py`, `outputset.py`, `expr.py`,
`src/summer4/flows/compiled.py`, tests, notebook 27,
`plans/save-expressions.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 40*
3. {doc}`../evaluation/composability`: rows `CX32` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 40* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/save-expressions.plan.md`: one line saying
"Implements Step 40 of `unified-lazy-idiom.plan.md`", followed by every
deviation and its reason.

Notebook: `27-unified-lazy-idiom.ipynb` section D, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- Both solver backends (Euler, Diffrax) are tested.
- `SavePlan.flow_reads()` covers `SavedExpr`.
- The deprecation warnings name the replacement.
- Warning filters are per-file marks, not a global `pyproject.toml` entry.
- CX32 is `done`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `27-unified-lazy-idiom.ipynb` section D.

### Handoff

Set step 40 `done`, step 41 `next`.

**Done (2026-11-19), standalone with step 41 on `feat/save-expressions`.** See the corrections
table (*Steps 36–41*) and `plans/save-expressions.plan.md` Part C: `SavedExpr(expr, over=)`,
`SaveContext.evaluate` sharing the vector field's memo, `over` inferred in `expand`, lifting in
`OutputSet._coerce` and `outputs[name] = expr`. `SaveFn` and `ComputedValue` are deleted. User
gate: `examples/notebooks/40-save-expressions.ipynb` sections A–C.

---

## Step 41 — `feat/derived-fn-deprecation`

**Landed:** feat/save-expressions, PR #83, 2026-11-19; standalone, see the corrections table (*Steps 36–41*).

### Summary

`compile(derived_fn=...)` and `derived_refs` are deprecated in favour of
`field_refs(defer(...))`, so any model in the new idiom gets parameter hoisting
back. `derived_fn` models keep today's exact behaviour, R3 included, until step
45 removes them. It lands on `feat/derived-fn-deprecation` and closes `CX31`.

### Worker

Implementer: **sonnet** (Claude worker subagent).
Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/compiled.py`, `stages.py`, `rates.py`,
`docs/dev/run-stages.md`, `docs/dev/rate-expressions.md`,
`futureplans/derived-fn-blocks-hoisting.md`, tests, notebook 27,
`plans/derived-fn-deprecation.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 41*
3. {doc}`../evaluation/composability`: rows `CX31` and packages `CP5` / `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 41* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/derived-fn-deprecation.plan.md`: one line saying
"Implements Step 41 of `unified-lazy-idiom.plan.md`", followed by every
deviation and its reason.

Notebook: `27-unified-lazy-idiom.ipynb` section E, in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and
no asserts (asserts live in `tests/`).

Set the closed findings to `done` in {doc}`../evaluation/composability` in the
same commit as the code, then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- No `derived_fn` model's numbers or hoist table changed, and existing tests are
  untouched apart from warning marks.
- The hoisting gain for new-idiom models is asserted by a test.
- CX31 is `done`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `27-unified-lazy-idiom.ipynb` section E.

### Handoff

Set step 41 `done`, step 42 `next`.

**Done (2026-11-19), standalone with step 40 on `feat/save-expressions`.** Plan Parts A and B:
the per-call memo, `Params()`, `StateArray()`, `Item`, `field_refs`; `compile(derived_fn=)`,
`derived_refs`, `computed_paths`, rule R3 and `params_are_static` are deleted and every caller
migrated (`derived_refs(S)` for typed parameters is `field_refs(Params(), S)`, the same
`FieldRef`s). The `EVERYTHING` plan no longer saves parameter paths. User gate:
`examples/notebooks/40-save-expressions.ipynb` sections D–E. `futureplans/derived-fn-blocks-hoisting.md`
is marked done.

---

## Step 42 — `feat/callable-doors`

**Landed:** feat/callable-doors, PR #101 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude haiku; checker sonnet; attempts 1 (haiku).

### Summary

A custom force-of-infection shape can learn parameters:
`ForceOfInfection(kind=custom_kind(fn, Param("k")))`. The bare-callable `kind` is deleted, with
no deprecation cycle. The InitialPopulation half of the original step is already done (step 48
removed those callables). It lands on `feat/callable-doors` and closes `CX11` and `CX33`.

### What the previous worker left you

Step 54 landed (PR #100): `PosteriorRuns.arrays` / `array_names` / `array_quantiles`. Nothing in
it touches this step's files. From steps 38 and 53, for this step:

- `OutputExpr` is gone. `defer(f)(...)` always returns a `Defer`; `named(...)` is unchanged.
- `contains_post` (`flows/stages.py`) is what rejects a post-solve node anywhere in a rate,
  including under a `ForceOfInfection`. If `custom_kind` holds rate-expression arguments, make
  sure `ForceOfInfection.__rate_children__` still yields them, so that check and the hoist
  table see them.
- Pass pytest explicit paths through `laptop-run.sh`: a bare `pytest -q` runs the whole suite.

### Worker

Implementer: **haiku** (Claude worker subagent). Checker: **sonnet**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/epi/infection.py`, `src/summer4/epi/__init__.py`,
`tests/test_epi_custom_kind.py` (new), the tests that pass a bare callable `kind`,
`tests/test_docs_idiom.py` (one regex), `docs/roadmap.md`, `docs/evaluation/composability.md`,
`plans/callable-doors.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 42*
3. {doc}`../evaluation/composability`: rows `CX11` and `CX33`
4. `src/summer4/epi/infection.py`, whole

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 42* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 42 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Set `CX11` and `CX33` to `done` in {doc}`../evaluation/composability` in the same commit as the code,
then run `pixi run composability-write`.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 42*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 42 `done`, step 43 `next`.

---

## Step 43 — `feat/typed-stages`

**Landed:** feat/typed-stages, PR #102 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude sonnet; checker opus; attempts 2 (sonnet).

### Summary

The stage becomes a type parameter, `RateOps[Run | Step | Post]`, so mypy rejects a post-solve
expression in a rate slot, `Time()` in an initial population and a step-stage likelihood scale.
The go/no-go spike is done and is **go**: `scripts/spikes/typed_stage_spike.py` is the
reference for the typing. Every runtime check stays. It lands on `feat/typed-stages` and closes
`CX34`.

### What the previous worker left you

Steps 36–38, 53, 54 and 42 are on `integrate/phase-m`. What the plan's step 43 text could not
know, because it was written before them:

- **More modules name `RateOps` now.** Besides the plan's list: `results/expr.py` (`Saved`,
  `OutputRef`, `PostOp`, `PostValue`, `as_post`, `eval_post`, `node_stage`), `results/plan.py`
  (`_PostOpChain`'s operators return post nodes), `results/outputset.py` (`_lift`, the
  `_lifted` memo), `flows/stages.py` (`contains_post`, `join_stages`), `epi/infection.py`
  (`custom_kind.args`). Start from `grep -rln RateOps src/summer4`.
- **Post-op methods on `RateOps`** (`select`, `sum_by`, `rolling`, `cumsum`,
  `cumulative_integral`, `midpoint`, `integrate_intervals`, `integrate`, `at`, `at_times`,
  `array`, `scalar`, `with_values`, `between`, `reduce_by`, `resample`) return a post-stage
  node whatever the receiver's stage: type them `-> RateOps[Post]`. `RateOps.__getitem__`
  returns an `Item` of the receiver's stage: `-> RateOps[S]`. `FlowRef.sum_by` and
  `FieldRef.__getitem__` are overrides with their own return types; keep them compatible.
- **Operators with a post operand** go through `_post_operands` / `as_post`, and a plain
  number or array becomes a `PostValue`; the overloads must give `RateOps[Post]` whenever
  either side is post-stage or a save spec.
- **Slots that take only earlier stages:** flow rates, adjustments and split proportions
  (`RateOps[Step]`: run or step); initial-population values and `eval_closed`
  (`RateOps[Run]`); `OutputSet.set` (`RateOps[Post]`: anything). The runtime checks
  (`contains_post`, the `initial.py` validators) stay; the types are an earlier, partial
  version of them. `custom_kind(fn, *args)` takes `RateOps[Step]` arguments.
- `scripts/spikes/typed_stage_spike.py` is the worked pattern (go decision recorded in the
  plan): markers `Post`, `Step(Post)`, `Run(Step)`, covariant `S`, child fields typed
  `RateOps[S]`, `Defer` / `Lookup` with `[S: Post = Any]`.
- mypy runs strict over `src/summer4` only (57 files clean today). `tests/` is not
  type-checked; the new `tests/typing/` cases are checked by the test the plan describes.
- Pass pytest explicit paths through `laptop-run.sh`: a bare `pytest -q` runs the whole suite.
  `pixi run test` takes about 13 minutes (1367 tests).

### Worker

Implementer: **sonnet** (Claude worker subagent). Checker: **opus**, then a second read-only
review by the top-tier model before the merge. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

Every module under `src/summer4` that names `RateOps` (the plan lists them), plus
`src/summer4/flows/_stage_markers.py` (new), `tests/test_typed_stages.py` (new),
`tests/typing/` (new), `tests/conftest.py` (new), `docs/evaluation/composability.md`,
`plans/typed-stages.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 43*
3. `scripts/spikes/typed_stage_spike.py`, whole, and run it: `pixi run mypy --strict scripts/spikes/typed_stage_spike.py`
4. {doc}`../evaluation/composability`: row `CX34`

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 43* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 43 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Set `CX34` to `done` in {doc}`../evaluation/composability` in the same commit as the code,
then run `pixi run composability-write`.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 43*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`, then `pixi run test-all` and `pixi run -e docs docs-strict`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 43 `done`, step 44 `next`.

---

## Step 44 — `docs/unified-lazy-idiom`

**Landed:** docs/unified-lazy-idiom, PR #105 (into `integrate/phase-m`), 2026-12-21. Phase M reaches `main` through the PR from `integrate/phase-m`, which carries the notebook-27 user gate.
**Worker:** Claude sonnet; checker opus; attempts 2 (sonnet).

### Summary

The design docs describe the one idiom, and `27-unified-lazy-idiom.ipynb` is written whole as
the single user gate for Phase M. The step lands on `docs/unified-lazy-idiom`, merges into
`integrate/phase-m`, and then opens the PR from `integrate/phase-m` into `main`.

### What the previous worker left you

Every code step of Phase M is on `integrate/phase-m`. What you document, as it actually landed
(the step plans under `plans/` hold the detail and the deviations; `CHANGELOG.md` §
Unreleased has an entry per step):

- **36** `join_stages`, `contains_post`; a post node anywhere in a rate is rejected at
  `compile`. **37/38** `results/expr.py` (`Saved`, `OutputRef`, `PostOp`, `PostValue`,
  `as_post`, `eval_post`); `OutputExpr` is deleted; a parameter-only output is stored as
  written and comes back in `Result.arrays`.
- **53** post-ops on any time-dependent expression; operators and ufuncs on save specs;
  `between` / `reduce_by` / `resample`; `expr[key]` builds an `Item`; a `defer`red function
  may return a tuple, NamedTuple or mapping (nested too), read with `field_refs`; a
  `keep=False` bundle can be read by field; naming a whole bundle as a returned output raises.
  Not supported (see `futureplans/`): comparisons and `np.where`, `np.sum` / `np.cumsum` of an
  output, multi-property saved expressions. `FlowMass("a") - FlowMass("b")` on two different
  flows cannot be combined per edge; sum each first.
- **54** `PosteriorRuns.arrays`, `array_names`, `samples()` from either store,
  `array_quantiles()` (a dict scenario → frame indexed by `q`).
- **42** `custom_kind(fn, *args)`; a bare callable `kind` raises.
- **43** `RateOps[S]`, markers `Post` / `Step` / `Run` exported from `summer4.flows`; the
  typing gaps are listed in the CHANGELOG entry (more than the plan's three: use that list).
  `linear` and friends are imported from `summer4.timevarying`.
- `docs/guide/04-derived-outputs.ipynb` already has a short section from step 53 (a
  cumulative integral of an expression, R0, a two-output `defer`); extend or tidy it, do not
  duplicate it.
- For notebook 27 section F: `tests/test_typed_stages.py` shows how to call `mypy.api.run`
  with the project config (it needs the working directory to be the repo root, or
  `--config-file` with an absolute path plus `MYPYPATH`); the notebook must run from
  `examples/notebooks/` under `tests/test_notebooks.py`, so resolve the repo root from the
  notebook's location and say plainly in the notebook if mypy is not installed.
- Guide notebooks (`docs/guide/*.ipynb`) are executed only by the docs build; example
  notebooks by `pixi run test-notebooks`.
- Pass pytest explicit paths through `laptop-run.sh`: a bare `pytest -q` runs the whole suite.

### Worker

Implementer: **sonnet** (Claude worker subagent). Checker: **opus**. Escalate per [Running a
step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`docs/dev/rate-expressions.md`, `docs/dev/run-stages.md`, `docs/roadmap.md`,
`docs/guide/03-rates.ipynb`, `docs/guide/04-derived-outputs.ipynb`,
`examples/notebooks/27-unified-lazy-idiom.ipynb` (new), `CHANGELOG.md`,
`plans/unified-lazy-idiom-docs.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`, whole
3. The step plans of steps 36, 37, 38, 53, 54, 42 and 43, for their recorded deviations
4. `examples/notebooks/22-calibration-seeded-mcmc.ipynb` and `24-calibration-entry-points.ipynb`:
   the signed-off acceptance style

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 44* exactly. Notebook 27 is in the acceptance style: a
*What to check* box per section, a titled Plotly plot or a displayed object, and no asserts
(asserts live in `tests/`).

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`; then `integrate/phase-m`
merges into `main` after the user gate.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 44*, plus
the checklist every step gets, and the plan's *Verification at the end of the phase*.

### Exit checks

On the laptop: the [standard checks](#exit-checks-every-step), `pixi run composability`,
`pixi run test-all` and `pixi run -e docs docs-strict`.
**User gate:** `27-unified-lazy-idiom.ipynb`, every section, run in both pixi envs, on the PR
from `integrate/phase-m` into `main`.

### Handoff

Set step 44 `done`, step 16 `next` (Track G resumes). The handoff commit goes on
`integrate/phase-m` before it merges, and adds the `**Landed:**` lines of steps 36, 37, 38, 53,
54, 42 and 43 with that PR's number if they do not already carry one.

---

## Step 45 — `chore/remove-deprecated-doors`

**Landed:** nothing to land. Absorbed into steps 40–42 on 2026-10-30 (user decision recorded in
`plans/clean-surface.plan.md`): each Phase M step deletes its door outright when its replacement
lands. The text below is kept as history.

### Summary

This step is **blocked until a release has been cut after step 44.** It removes
every door in `futureplans/deprecated-lazy-doors-removal.md`:

- `derived_fn`, `derived_refs`, R3 and the `params_are_static` keyword;
- `SaveFn`;
- `ComputedValue`;
- InitialPopulation callables;
- bare-callable FOI `kind`.

It also migrates the remaining callers and deletes the warning marks. It lands
on `chore/remove-deprecated-doors`.

### Worker

Implementer: **haiku** (Claude worker subagent). Checker: **sonnet**.
Escalate per [Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

Everything named in `futureplans/deprecated-lazy-doors-removal.md`.

### Read first

1. `AGENTS.md`
2. `plans/unified-lazy-idiom.plan.md`: *Execution model*, then § *Step 45*
3. {doc}`../evaluation/composability`: rows `CX30`–`CX34` and packages `CP5` /
   `CP6`
4. Every file in *Files* that already exists, at the lines the plan cites

### Do

Follow `plans/unified-lazy-idiom.plan.md` § *Step 45* exactly. Where it and this
section disagree, this section wins, and the correction is recorded in
[Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan `plans/remove-deprecated-doors.plan.md`: one line saying
"Implements Step 45 of `unified-lazy-idiom.plan.md`", followed by every
deviation and its reason.

Notebook: `27-unified-lazy-idiom.ipynb`: old-idiom sections become text-only
"before" cells, in the acceptance style: a *What to check* box per section, a
titled Plotly plot or a displayed object, and no asserts (asserts live in
`tests/`).

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- The inventory is fully removed.
- No `filterwarnings` marks for summer4 deprecations remain.
- The release notes list each removal with its replacement.
- `pixi run coverage` is green.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `27-unified-lazy-idiom.ipynb`: old-idiom sections become
text-only "before" cells.

### Handoff

Set step 45 `done`. The lazy-idiom unification is complete; record the final
tally of worker tiers across steps 31–45.

---

## Step 46 — `feat/calib-posterior-protocol`

**Landed:** feat/calib-posterior-protocol, PR #60, 2026-10-19.

**Worker:** Cursor composer-2.5 (substituted for sonnet: Cursor's Claude models were over their usage limit until 2026-10-26; the user chose a Cursor built-in model); checker opus; attempts 1 implementation plus 5 follow-ups in the same chat after two opus checks (first FAIL, second PASS) (composer-2.5); receipts 20261019-114102, 20261019-114109, 20261019-114220, 20261019-114245, 20261019-114314, 20261019-120013, 20261019-121511, 20261019-122403, 20261019-123142, 20261019-130405, 20261019-131541.

**Pin:** tbcore NH4 and tb-nh-joint-calibration NH5 pin this PR's merge commit on `main`. Deviations from plan §4 are in `plans/calib-posterior-protocol.plan.md`.

### Summary

The calibration workflow stages (`wf.lhs`, `wf.prior_draws`, `wf.evaluate`,
`Candidates`, `wf.optimize`, `wf.run_mcmc` and `MCMCRun.candidates`) accept any
`Posterior`, not only a `BayesianModel`. `NumpyroPosterior` wraps a hand-written
numpyro model (hierarchical latents, two likelihoods, shared sites);
`BayesianModel.log_likelihood` lets such a model score a compiled model's
targets; `NumpyroPrior` wraps a bare numpyro distribution; `init_point` and
`postprocess_fn` are public. It is step NH2 of the joint TB natural-history
calibration, lands on `feat/calib-posterior-protocol`, closes `CX21`, `CX22`
and `CX35`, and ships `28-calibration-custom-posterior.ipynb`.

### What the previous worker left you

- **This step was inserted on 2026-10-19** for
  `monash-emu/tb-nh-joint-calibration` (step NH2 of its plan, copied here as
  `plans/tb-nh-joint-calibration.plan.md`; its runbook is that repo's
  `docs/roadmap.md`). tbcore's NH4 and that repo's NH5 pin the commit this
  step lands.
- It runs beside Phase L and does not move *Current position*.
- Notebooks 25–27 are reserved by steps 28, 31 and 44, so the gate notebook is
  `28-calibration-custom-posterior.ipynb`.

### Worker

Design spike: **opus** (the orchestrator), committed as
`plans/calib-posterior-protocol.plan.md` before delegating. Implementer:
**sonnet**, delegated to Cursor (`--model claude-sonnet-5-5-high`). Checker:
**opus**. Escalate per
[Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/epi/calibration/{__init__.py,model.py,priors.py,posterior.py}`,
`src/summer4/epi/calibration/workflow/*.py`, `tests/test_calib_posterior.py`
(new), `tests/test_epi_calibration.py`,
`examples/notebooks/28-calibration-custom-posterior.ipynb` (new),
`docs/evaluation/composability.md`, `plans/calib-posterior-protocol.plan.md`
(new step plan).

### Read first

1. `AGENTS.md` (§ *Composability is a design goal*)
2. `plans/tb-nh-joint-calibration.plan.md` §4 and §5 *NH2*
3. `plans/calib-posterior-protocol.plan.md` (the design spike; it wins over §4
   where they differ)
4. {doc}`../evaluation/composability`: rows `CX20`–`CX22`, `CX35`, package `CP3`
5. `src/summer4/epi/calibration/model.py`, `priors.py`, `workflow/*.py`

### Do

Follow the design spike. Add `CX35` to the composability survey (package
`CP3`) in this branch's first commit. Replace the untyped `bm` parameter of
every workflow stage with `post: Posterior` wherever only the protocol's
members are read; `posterior_runs` keeps `BayesianModel`. Write the §4
equivalence test. Ship the gate notebook as an acceptance page: an SIR whose
main data leave a ridge between infection and recovery rates, resolved by
partially pooled "historical outbreaks" that share the recovery rate.

Set `CX21`, `CX22` and `CX35` to `done` in the same commit as the code, then
run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

The checker verifies these items, plus the checklist every step gets (see
[Running a step with tiered workers](#running-a-step-with-tiered-workers)):

- The equivalence test passes: `NumpyroPosterior(bm.numpyro_model())` and `bm`
  agree on `log_density`, `potential_fn`, `constrain` and `unconstrain` at
  random points to 1e-10, and give the same `wf.lhs` and `wf.optimize` results
  for the same seed.
- `mypy --strict` on `src/summer4` is clean.
- No workflow function annotates `bm: BayesianModel` (or an untyped `bm`)
  unless it reads `compiled`, `outputs` or `targets`.
- `NumpyroPosterior` is tested on a model with a `plate` and a non-centred
  latent, including `wf.lhs` falling back to prior predictive draws for the
  plate site.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`
and `pixi run -e docs docs-strict`.
**User gate:** `28-calibration-custom-posterior.ipynb`.

### Handoff

Set step 46 `done`. Leave *Current position* on the Phase L step that is
current (on `main` when this step was cut: step 31 `next`). Step 47 was
inserted after this step on 2026-10-20 and, like it, leaves step 31 current (in the landing
order only: step 47 `next`). Record the commit
tbcore and `tb-nh-joint-calibration` pin in the PR body and in that repo's NH2
handoff, not here.

---

## Step 47 — `feat/nuts-tuning`

**Landed:** feat/nuts-tuning, PR #61, 2026-10-20.

### Summary

A domain-neutral workflow stage that picks NUTS hyperparameters for any
`Posterior` from short pilot runs seeded by `Candidates.init_params`: mass
matrix (diagonal, dense from identity, dense or diagonal primed with a Laplace
metric, Laplace fixed), `max_tree_depth`, `target_accept_prob`, initial step
size and warm-up length (`warmup_until`'s doubling rounds). Each pilot is
scored by effective draws per gradient evaluation and per wall second, with
warm-up cost reported separately, and ranked by the cost of reaching a stated
target ESS. It ships `wf.laplace_metric`, `wf.time_gradient`, `wf.NutsSetting`,
`wf.pilot`, `wf.NutsTuning` and `wf.tune_nuts` on `feat/nuts-tuning`, closes
`CX36`–`CX38` (`sample_until(extra_fields=)`, worst-element R-hat and ESS,
`warmup_until(inverse_mass_matrix=, carry_metric=, on_round=)`) and ships
`29-calibration-nuts-tuning.ipynb`.

### What the previous worker left you

- **This step was inserted on 2026-10-20** at the request of the TB
  natural-history joint calibration (tbcore NH4): there, dense warm-up from an
  identity metric took 54 minutes against 5 for diagonal, and then sampled
  twice as fast. The stage makes that trade-off measurable for any model.
- It runs beside Phase L and does not move *Current position*.
- Notebooks 25–27 are reserved by steps 28, 31 and 44 and 28 is taken, so the
  gate notebook is `29-calibration-nuts-tuning.ipynb`.

### Worker

Design spike and implementation: **opus** (one Claude Code session, at the
user's request from the NH4 session), committed as `plans/nuts-tuning.plan.md`
before the code.

**Done (2026-10-20):** deviations from the plan are in the plan's own
*Deviations found while building* table: ranking defaults to gradient cost,
pilots use `wf.PILOT_WARMUP_RULE`, a `warmup_steps_mean` column was added, and
each sampling chunk still recompiles numpyro's loop
(`futureplans/mcmc-chunk-recompile.md`), so `ess_per_second` understates a
long run for a cheap model. Two notes were written:
`futureplans/nuts-metric-from-draws.md` (warm up from a previous run's draws)
and `futureplans/candidates-to-frame-plate-sites.md` (`Candidates.to_frame`
fails on plate sites).

### Files

`src/summer4/epi/calibration/workflow/{__init__.py,mcmc.py,warmup.py,tune.py}`,
`tests/test_calib_workflow_mcmc.py`, `tests/test_calib_workflow_tune.py` (new),
`tests/gate_nuts_tuning.py` (new),
`examples/notebooks/29-calibration-nuts-tuning.ipynb` (new),
`docs/evaluation/composability.md`, `plans/nuts-tuning.plan.md` (new),
`futureplans/nuts-metric-from-draws.md` and
`futureplans/candidates-to-frame-plate-sites.md` (new).

### Read first

1. `AGENTS.md` (§ *Composability is a design goal*)
2. `plans/nuts-tuning.plan.md`
3. {doc}`../evaluation/composability`: rows `CX25`, `CX36`–`CX38`, package `CP7`
4. `src/summer4/epi/calibration/workflow/mcmc.py`, `warmup.py`

### Do

Follow the plan. Close the three gaps first (each with tests), then the tuning
module. Keep `StopRule`'s default (mean over elements) so existing runs stop
where they did. Set `CX36`–`CX38` to `done` in the same commit as the code,
then run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Sanity check

- `extra_fields` survive `extend`; `StopRule(per_element=True)` refuses a
  run whose plate site has one unconverged element.
- `laplace_metric` recovers a known Gaussian covariance in `ravel_pytree`
  order, for plate and scalar sites, and numpyro accepts it for dense and
  diagonal kernels.
- `tune_nuts` equals its documented expansion.
- `mypy --strict` on `src/summer4` is clean.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`.
**User gate:** `29-calibration-nuts-tuning.ipynb`.

### Handoff

Set step 47 `done`. Leave *Current position* on the Phase L step that is
current (on `main` when this step was cut: step 31 `next`).

---

## Step 48 — `feat/clean-surface`

**Landed:** feat/clean-surface, PR #72, 2026-10-30.

**Worker:** Claude orchestrator (opus); implementers haiku (C1, C3, C7, C8) and sonnet (C2, C4, C5 ×3, C6); attempts 1 each. Checks by the orchestrator, not separate checker agents.

### Summary

A provisional clean surface, cut from `main` after PRs #69–#71. It removes every spelling that
already has a working replacement (`sum_over`, `total()`, `FlowRef.sum()`, `Reduce(sum_over=)`,
`cumulative()`, and the InitialPopulation callables if `defer(f)(Param(...))` reproduces them).
It tags the doors that still lack a replacement (`derived_fn`, `derived_refs`, `SaveFn`,
`ComputedValue`, bare-callable FOI `kind`) as legacy without changing them. It rebuilds the
published docs from scratch in the unified idiom (eight guide pages, migrated textbook chapters,
a reader-facing roadmap page) and publishes them to <https://monash-emu.github.io/summer4/>
through a GitHub Actions workflow.

### What the previous worker left you

- Inserted on 2026-10-30, after #69 (float64 by default), #70 (`cumulative_integral` / `cumsum`)
  and #71 (time-free outputs) merged. `main` was at `516d05f`.
- The plan was written and accepted in one session before any of the gating PRs merged; its gate
  table records them as merged.

### Worker

Orchestrator: Claude (opus). Implementers and checkers per the plan's steps C1–C8.

### Read first

1. `AGENTS.md`
2. `plans/clean-surface.plan.md`, all of it
3. `futureplans/README.md`

### Do

Follow `plans/clean-surface.plan.md` steps C0–C9, one commit each. Where it and this section
disagree, this section wins.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability` and
`pytest tests/test_docs_idiom.py`. **User gate:** the built site, downloaded from the PR's `docs`
CI artifact and read page by page (approved deviation: no new example notebook).

### Handoff

Set step 48 `done`, step 49 `next`. Record which removals C2 made, and the worker-tier tally.

**Done (2026-10-30).**

- **C2 removed every callable form.** It removed base values, per-trait weights (these were
  already rejected) and whole-table weights. `defer` reproduced values and gradients for all three.
- **Legacy tags.** `derived_fn`, `derived_refs`, `SaveFn`, `ComputedValue` and the bare-callable
  FOI `kind` remain, tagged *Legacy* in their docstrings.
- **Guide pages.**
  - The guide lives in `docs/guide/01`–`08`.
  - The summer2 ports are archived, unbuilt, under `docs/guide/_sources/`.
  - The summer2 strain-stratification page is not in the guide, so ledger row
    `examples/08-strain-stratification` is now `partial`.
- **For step 28.**
  - Its notebook may use the Phase L spellings and everything on the guide pages.
  - Its user-facing plots also belong on a guide page or in the textbook, and must pass
    `tests/test_docs_idiom.py`.
- **Sharp edges.** `futureplans/guide-on-ramp-sharp-edges.md` lists 14 that the guide writers
  hit. Step 40 should re-check guide page 03 (plotting a rate over time).
- **Tooling.** The docs environment has no `nbconvert`; workers executed notebooks with
  `nbclient`.
- **On the mini.** `pixi` is at `/opt/homebrew/bin/pixi` and is not on the PATH that
  `mini build` uses. Call it by its full path.

---

## Step 49 — `feat/runtime-defaults`

**Landed:** feat/runtime-defaults, PR #75, 2026-11-11.

**Worker:** Claude orchestrator (opus); implementers sonnet (R0, R2, R3, R4) and haiku (R1); attempts 1 each. The orchestrator moved `summer4/runtime.py` into a subpackage after R2 found it broke the taxonomy jax-free test. Checks by the orchestrator, not separate checker agents.

### Summary

summer4 sets up an accurate solver and every CPU core on import, with nothing for the user to
configure:

- `run()` defaults to Tsit5 with an adaptive `PIDController` (rtol `1e-6`, atol `1e-9`)
  instead of fixed-step Euler.
- On import, JAX gets one host device per CPU core.
- MCMC chains run in parallel when the devices allow.

Each default can be changed or turned off, through an environment variable or a public function,
and `summer4.runtime_info()` reports what was set. A benchmark gate (R0) runs before any default
changes. It lands on `feat/runtime-defaults` and is released as `0.3.0a2` straight after merge.

### What the previous worker left you

- **Euler:** the guide's predator–prey page needs `solver="dopri5"` with tight tolerances to
  keep its orbit closed under the old default.
- **Backend:** importing summer4, `summer4.epi` and `summer4.epi.calibration` does not
  initialise JAX's backend (checked 2026-11-11), so an XLA flag set on import takes effect.
- **On the mini:** `pixi` is `/opt/homebrew/bin/pixi`.

### Worker

Per step in the plan: haiku for R1, sonnet for R0, R2, R3 and R4, with a checker one tier up.

### Read first

1. `AGENTS.md`
2. `plans/runtime-defaults.plan.md`, all of it
3. `src/summer4/_precision/__init__.py`, `src/summer4/solvers/resolve.py`,
   `src/summer4/flows/compiled.py` (`run`)

### Do

Follow `plans/runtime-defaults.plan.md`, steps R0–R5, one commit each. Stop at R0's gate if it
trips, and ask the user.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`. **User gate:**
`examples/notebooks/36-runtime-defaults.ipynb` and `docs/guide/10-runtime.md`.

### Handoff

(Re-sequenced 2026-11-17: step 50 `next` beside step 28. Step 50 was cut from `main` while
step 28 was current and does not move *Current position*.)

Set step 49 `done`, step 28 `next`. Record the R0 numbers, which tests were pinned to Euler, and
the worker-tier tally. Then tag `v0.3.0a2`.

**Done (2026-11-11).**

- **R0 on the mini (12 cores).** The gate passed on every criterion.
  - Time per run, default ÷ Euler: 0.030 (SIR), 0.032 (Lotka–Volterra) and 0.051 (TB-scale).
  - Gradients cost 1.09× Euler's.
  - Forcing 12 devices changed single runs by 0.98–1.02×.
  - Parallel chains took 0.63× the time of vectorized ones.
  - The numbers are in `benchmarks/results/runtime_defaults.json`.
- **Tests and notebooks pinned to `solver="euler"`:**
  - `test_float64_default`'s large-compartment test;
  - `test_results::test_euler_fast_path_matches_final_euler`;
  - notebook 04's step-count cell.
- **One user-visible break.** A legacy `derived_fn` that concretises parameters with `float(...)`
  fails under the adaptive default. It is recorded in the CHANGELOG and the release notes.
- **NUTS-tuning pilots.** `workflow/tune.py` keeps `chain_method="vectorized"` on purpose, because
  its pilots compare per-gradient cost. See `futureplans/euler-backend-slow.md`.
- **For step 28.** Calibration runs now use Tsit5 and parallel chains by default. Its notebook
  should not pin `solver="euler"` unless it needs fixed-step numbers.

---

## Step 50 — `feat/multi-model`

**Landed:** feat/multi-model, PR #79, 2026-11-17.

**Worker:** Claude sonnet; checker opus; attempts 1 (sonnet). The orchestrator (opus) fixed the gate afterwards (solver, MCMC start, centring, convergence assertion; plan *Deviations*). Guide page 11 by a second sonnet worker.

### Summary

Helpers for calibrating several models jointly, where models share local parameter names
(each has a `recovery`) but need different, hierarchically related values. `BayesianModel` gains
`check_params` and `log_likelihood(strict=True)` (no silent fallback to `fixed_params`),
`sample_params(prefix, given=)` and `factor` (prefixed sites, given hierarchical or shared
values), and `local_params` plus `posterior_runs(params_fn=)` (replay any member model from a
joint posterior). It lands on `feat/multi-model`, closes `CX46`, `CX47` and `CX48` (package
`CP9`), and ships `38-calibration-multi-model.ipynb`.

### What the previous worker left you

- **Inserted on 2026-11-17** from a design discussion about multi-model and hierarchical
  calibration. It runs beside step 28 and does not move *Current position*.
- The same branch moved the `latest` (current JAX) test environment from pull-request CI to a
  nightly workflow (`.github/workflows/nightly.yml`), and added
  `futureplans/hierarchical-centring-diagnostics.md` (funnel diagnostics, out of scope here).
- The plan is the full implementation spec, with exact signatures, messages and tests.

### Worker

Spec: **opus** (the orchestrator), committed as `plans/multi-model-helpers.plan.md`.
Implementer: **sonnet**. Checker: **opus**. Escalate per
[Running a step with tiered workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/epi/calibration/{model.py,posterior_runs.py}`, `tests/test_calib_multi_model.py`
(new), `tests/gate_multi_model.py` (new),
`examples/notebooks/38-calibration-multi-model.ipynb` (new),
`docs/evaluation/composability.md`, `CHANGELOG.md`, `plans/multi-model-helpers.plan.md`.

### Read first

1. `AGENTS.md` (§ *Composability is a design goal*, § *Feature acceptance bar*)
2. `plans/multi-model-helpers.plan.md`, all of it
3. {doc}`../evaluation/composability`: rows `CX35`, `CX46`–`CX48`, package `CP9`
4. `src/summer4/epi/calibration/model.py`, `posterior.py`, `posterior_runs.py`
5. `examples/notebooks/28-calibration-custom-posterior.ipynb` and
   `tests/gate_custom_posterior.py` (the pattern the gate notebook follows)

### Do

Follow the plan. Set `CX46`, `CX47` and `CX48` to `done` in the same commit as the code, then
run `pixi run composability-write`.

Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`. **User gate:**
`examples/notebooks/38-calibration-multi-model.ipynb`.

### Handoff

Set step 50 `done`; step 28 `next` stays current. Record deviations from the plan and any
`futureplans/` notes written.

**Done (2026-11-17).**

- **Shipped** as planned: `check_params`, `log_likelihood(strict=)`, `sample_params`, `factor`,
  `local_params`, `posterior_runs(params_fn=)`; `CX46`–`CX48` done. Beyond the plan: guide page
  `docs/guide/11-several-models.ipynb` (linked from 08), and the `latest` test environment moved
  to a nightly workflow.
- **Gate lesson.** A value passed through `given=` bypasses the model's prior, support included.
  The worker's Euler gate let chains reach a cliff at large recovery, and warmup failed while
  the interval assertions passed. Gate tests that run NUTS should assert `warm.converged`.
  Centring was chosen per member: the data-rich cohort is centred.
- **futureplans notes:** `hierarchical-centring-diagnostics.md`,
  `multi-model-stacked-and-declarative.md`.
- **Separate branch:** `docs/api-calibration` adds `summer4.epi`, `summer4.epi.calibration` and
  `summer4.epi.calibration.workflow` to the API reference.
- **Release:** `0.3.0a4` (this step plus PR #78's `Property` fix) is cut after this PR merges.

## Step 51 — `feat/output-requests`

**Landed:** feat/output-requests, 2026-11-19 (PR pending).

**Worker:** the orchestrating session (opus) wrote the plan and implemented it directly, at the
user's request ("plan and implement straight away").

### Summary

summer2-style one-call derived outputs on `OutputSet`, with every existing door kept as an escape
hatch. `compartments`, `flow`, `aggregate`, `cumulative` and `function` are each one `set` call
whose docstring gives the expression; `by=` / `fan_out` add one output per stratum with
summer2-port names; `keep=False`, `kept()`, `subset()` and `evaluate(names=)` replace
`save_results=False` and the Kiribati port's `restrict_outputs`; `CompiledModel.run(outputs=)` is
plan, run and evaluate. Closes `CX49` and `CX50` (package `CP10`) and ships
`39-output-requests.ipynb`.

### What the previous worker left you

- **Inserted on 2026-11-19** from a design discussion comparing summer2's request API with
  `OutputSet`, using `kiribati-tb-summer4/src/kiribati_tb/outputs.py` as the evidence. It runs
  beside step 28 and does not move *Current position*.

### Files

`src/summer4/results/outputset.py`, `src/summer4/flows/compiled.py`,
`src/summer4/epi/calibration/{model.py,posterior_runs.py}`, `tests/test_output_requests.py`
(new), `examples/notebooks/39-output-requests.ipynb` (new), `docs/guide/04-derived-outputs.ipynb`,
`docs/evaluation/{composability.md,coverage-ledger.md}`, `CHANGELOG.md`,
`plans/output-requests.plan.md`.

### Read first

1. `plans/output-requests.plan.md`, all of it
2. {doc}`../evaluation/composability`: rows `CX49`, `CX50`, package `CP10`
3. `src/summer4/results/outputset.py`

### Do

Follow the plan. Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`. **User gate:**
`examples/notebooks/39-output-requests.ipynb`.

### Handoff

Set step 51 `done`; step 28 `next` stays current.

**Done (2026-11-19).**

- **Shipped** as planned, with one correction found by the gate notebook: fan-out does not make
  the traced `evaluate` smaller. Every named output is its own step either way, so it traces the
  same equations per stratum as a hand loop, plus one grouped sum per grouping; its gain is that
  each stratum reads the small grouped array rather than the full save. The plan, test and
  notebook (section E) say so.
- **Corrected on `feat/save-expressions`:** the plan's `out.cumulative(..., method=)` request
  shipped as two requests, `cumulative_integral(name, source, start=)` and `cumsum(...)`,
  mirroring `Output`: the docs ban `.cumulative(` since the old `Output.cumulative()` split.
- **Not done here:** saving a computed value waits for step 40 (`CX32`), after which
  `out.set(name, expr)` does it with no new request;
  porting the Kiribati model's `outputs.py` to requests is downstream work in that repository.

---

## Step 52 — `feat/kiribati-gaps`

**Landed:** feat/kiribati-gaps, PR #84, 2026-11-19.

**Worker:** a session started from the Kiribati port's orchestrating session (opus) wrote the plan
and implemented it directly.

### Summary

Fixes the small summer4 gaps the two Kiribati TB ports found and records the large ones. `Lookup`
indexes a table computed from the parameters; `TraitChain` takes rate-expression rates and is
documented for paired state moves; requests take their own `naming=`; a plain `Capture` keeps its
property map; `defer` explains `jnp` on grouped arguments; `differences(sign=-1)` gives averted
burden; `Optax` passes `value_fn`. Closes `CX51`-`CX56` and `CX58` (package `CP11`), records
`CX57` and `CX59`-`CX62` as deferred, and ships `41-kiribati-gaps.ipynb`.

### What the previous worker left you

- **Inserted on 2026-11-19** from the Kiribati ports' reports (gaps 1-6), gate notebook 40 (gap
  7) and the first port's remaining workarounds (W4, W6-W9, W11). It runs beside step 28 and does
  not move *Current position*.

### Files

`src/summer4/flows/{rates.py,stages.py,compiled.py,join.py,actualize.py}`,
`src/summer4/results/outputset.py`, `src/summer4/epi/calibration/{model.py,posterior_runs.py}`,
`src/summer4/epi/calibration/workflow/optimize.py`, `tests/test_kiribati_gaps.py` (new),
`tests/test_rate_children.py`, `examples/notebooks/41-kiribati-gaps.ipynb` (new),
`docs/evaluation/{composability.md,tb-ports.md}`, `docs/dev/run-stages.md`, `futureplans/`,
`CHANGELOG.md`, `plans/kiribati-gaps.plan.md`.

### Read first

1. `plans/kiribati-gaps.plan.md`, all of it
2. {doc}`../evaluation/composability`: rows `CX51`-`CX62`, package `CP11`

### Do

Follow the plan. Cut from: `main`. Merges into: `main`.

### Exit checks

The [standard checks](#exit-checks-every-step), plus `pixi run composability`. **User gate:**
`examples/notebooks/41-kiribati-gaps.ipynb`.

### Handoff

Set step 52 `done`; step 28 `next` stays current.

**Done (2026-11-19).**

- **Shipped** as planned, with one change of approach: for gap 2, summer4 does not teach JAX to
  unwrap a `GroupedRate` (`__jax_array__`), because JAX's binary operators call that hook too, so
  `p * g` with `p` a traced parameter would drop the grouping silently and break the NumPy
  spelling the Kiribati port uses. A `jnp` call on a grouped argument raises a clear `TypeError`
  instead, and `defer` documents the contract.
- **Recorded, not fixed:** an exact running total of a flow (`CX57`,
  `futureplans/state-ledgers-flow-integral.md`, now with the Kiribati evidence), a forward-mode
  `BayesianModel` (`CX59`), mapping optimise starts other than by `vmap` (`CX60`), `MCMCRun`
  save/load and tail ESS (`CX61`), and a joint coordinate map (`CX62`). W8's `extra_fields` and
  deadline were already on `main` (steps 47 and earlier).

---

## Step 53 — `feat/post-solve-vocabulary`

**Landed:** feat/post-solve-vocabulary, PR #99 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude sonnet; checker opus; attempts 2 (sonnet).

### Summary

The spellings one idiom implies start working: post-ops on any time-dependent expression
(`(Param("b") * Time()).cumulative_integral()`), operators and `np.*` on save specs
(`2 * FlowMass("inf")`), lazy `between` / `reduce_by` / `resample`, and a `defer` that returns
several outputs through `field_refs`. It also writes the `futureplans/` notes for what stays out. It lands on
`feat/post-solve-vocabulary` and finishes what step 39 left.

### What the previous worker left you

Step 38 landed (PR #98): `OutputExpr` is gone; `OutputSet` stores `RateOps` and evaluates with
`eval_post`. What you build on, and what differs from the plan's step 38 text:

- `as_post` (`results/expr.py`) turns every plain value into a `PostValue` as written (no
  `as_rate`). `PostOp` has identity equality (`eq=False`); compare two with `_rate_bytes`.
- `_post_operands` (`flows/rates.py`) is the one coercion rule, used by the operators
  (`_arith`), `_unary`, `_binary`, `clip`, the `defer` wrapper and `algebra._apply_mode`. It
  treats a save spec operand as post-stage already; what is missing for this step is the
  dunders and NumPy protocol **on the save-spec classes themselves** (`results/plan.py`).
- The post-op methods on `RateOps` raise `TypeError` unless the receiver is post-stage. This
  step relaxes that for step-stage receivers (lift on assignment does the rest:
  `OutputSet._lift` already lifts a step-stage `PostOp.arg`, because a `PostOp` over a step
  receiver has stage post and its `arg` is a step subtree).
- `node_stage(node, cache)` in `expr.py` is the identity-memoised stage; `contains_post` in
  `flows/stages.py` finds a post node anywhere in a tree, including under fixed-stage nodes
  (`ForceOfInfection`, `ReduceWeights`). Compile, `eval_closed` and the initial-population
  validators use it.
- `Defer` stores keyword arguments sorted by name, so save keys (`name`, `name__2`) for two
  step-stage keyword arguments follow that order.
- `OutputSet._lifted` holds every node ever assigned (it is what makes the identity memo
  safe). Fine for a set built once; do not rebuild sets in a hot loop.
- Plain `rate_stage` and `_rate_bytes` are unmemoised and exponential on a heavily shared DAG
  (`y = y + y` forty times). Building is not, any more. Not this step's job.

Everything runs on the laptop: `/Users/s/dev/EMU/worktrees/laptop-run.sh <worktree> <pixi task>`.
`pixi run test` takes about 13 minutes there (1319 tests); `test-notebooks` about 8.

### Worker

Implementer: **sonnet** (Claude worker subagent). Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/flows/rates.py`, `src/summer4/results/expr.py`, `outputset.py`, `plan.py`,
`docs/guide/04-derived-outputs.ipynb`, `tests/test_post_vocabulary.py` (new), three new `futureplans/` notes and
`futureplans/README.md`, `plans/post-solve-vocabulary.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 53*
3. `src/summer4/results/expr.py` and `outputset.py`, whole, as step 38 left them
4. `src/summer4/results/output.py`: `between`, `reduce_by`, `resample`
5. `futureplans/README.md`

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 53* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 53 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 53*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 53 `done`, step 54 `next`.

---

## Step 54 — `feat/posterior-runs-non-series`

**Landed:** feat/posterior-runs-non-series, PR #100 (into `integrate/phase-m`), 2026-12-21.
**Worker:** Claude sonnet; checker opus; attempts 1 (sonnet), polish (haiku).

### Summary

`posterior_runs` keeps outputs that are not one time series: a time-free output
(`ref.integrate()`, `ref.at(t)`) and an array-valued one (`ref.scalar()`, or a parameter-only
output such as R0, allowed from step 38). `PosteriorRuns` gains an `arrays` store beside the series
block, which is unchanged. It lands on `feat/posterior-runs-non-series` and closes
`futureplans/posterior-runs-non-series-outputs.md`.

### What the previous worker left you

Step 53 landed (PR #99). What matters for this step:

- `OutputSet.evaluate` returns series and time-free `Output`s in `Result.outputs` and
  array-valued outputs (`.array()`, `.scalar()`, a parameter-only output such as
  `outputs["r0"] = Param("b") / Param("g")`) in `Result.arrays`. A parameter-only output needs
  `params`; with `params=None` it raises "was given params=None".
- An output that evaluates to a tuple, NamedTuple or mapping (a `defer`red bundle) raises
  `TypeError` if it is returned, and is fine as a `keep=False` intermediate read by field.
  `posterior_runs` records `outputs.kept()`, so it never asks for a hidden bundle.
- `between(np.int64(1), 3)` builds but cannot evaluate: `TimeAxis._to_model`
  (`src/summer4/time.py`) accepts `int`, `float` and `np.floating` only. Not this step's job;
  mention it in your handoff if you touch time handling.

Everything runs on the laptop: `/Users/s/dev/EMU/worktrees/laptop-run.sh <worktree> <pixi task>`.
`pixi run test` takes about 13 minutes there (1352 tests). Pass pytest paths explicitly: a
bare `pytest -q` through the helper runs the whole suite.

### Worker

Implementer: **sonnet** (Claude worker subagent). Checker: **opus**. Escalate per [Running a step with tiered
workers](#running-a-step-with-tiered-workers).

### Files

`src/summer4/epi/calibration/posterior_runs.py`, `model.py` only if scoring needs it,
`tests/test_posterior_runs_non_series.py` (new),
`futureplans/posterior-runs-non-series-outputs.md`, `futureplans/README.md`,
`docs/evaluation/composability.md` if a row moves,
`plans/posterior-runs-non-series.plan.md` (new).

### Read first

1. `AGENTS.md`
2. `plans/phase-m-revised.plan.md`: *Why a revision*, *How the steps run*, *Target design*, then § *Step 54*
3. `futureplans/posterior-runs-non-series-outputs.md`
4. `src/summer4/epi/calibration/posterior_runs.py`, whole, and its existing tests

### Do

Follow `plans/phase-m-revised.plan.md` § *Step 54* exactly: its *Do* list, its *Tests* and its
*Sanity check*. `plans/unified-lazy-idiom.plan.md` is history for this step; do not follow it.
Where the revised plan and this section disagree, this section wins, and the correction is
recorded in [Corrections to committed plans](#corrections-to-committed-plans).

Write the step plan named under *Files*: one line saying "Implements Step 54 of
`plans/phase-m-revised.plan.md`; notebook: 27, written in step 44", followed by every deviation and its reason.

Cut from: `integrate/phase-m`. Merges into: `integrate/phase-m`.

### Sanity check

The checker verifies the *Sanity check* list in `plans/phase-m-revised.plan.md` § *Step 54*, plus
the checklist every step gets (see [Running a step with tiered
workers](#running-a-step-with-tiered-workers)), with item (e) dropped: this step ships no
notebook section.

### Exit checks

On the laptop: the test files the step names, `pixi run lint`, `pixi run format-check`,
`pixi run test`, `pixi run roadmap`, `pixi run composability` and `pixi run coverage`.
**No user gate on this step**: the phase has one, notebook 27, in step 44.

### Handoff

Set step 54 `done`, step 42 `next`.

---

## Exit checks, every step

Unless a step says otherwise, run all of these and require all of them to pass:

```bash
pixi run lint && pixi run format-check && pixi run check-notebooks
pixi run test && pixi run check-branch
pixi run coverage && pixi run roadmap
pixi run -e docs docs-strict
pixi run test-all
```

`check-branch` fails a branch that changed `src/summer4` without also changing
`tests/` and `examples/notebooks/`, or a feature branch with no plan under
`plans/`. `coverage` fails if a ledger status is misspelled or a quoted total is
stale. `roadmap` fails if this file's position blocks are inconsistent.

If you are blocked, **record the truth rather than working around it**: leave the
ledger row `partial`, name the real blocker in its `Route today`, write a
`futureplans/<slug>.md` note, and say so in the handoff.
