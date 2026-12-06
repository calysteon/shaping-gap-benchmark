What the Ninja study establishes
================================

**This is a concrete case of transferring a tool-supported procedure into a
reusable adapter.** Ninja supplied intermediate execution evidence. The
adapter recovered local rules, reused them on different build graphs and made
the covered decisions without invoking Ninja. A lookup control matched it.
The result establishes the handoff and reuse for this task. The tested gains
can be explained by the supplied inputs, the typed graph and the acquired
rule library.

What was acquired
-----------------

The harness supplied typed observations about the change, the build graph,
candidate Boolean operations and actual Ninja events. The acquisition
procedure searched over expressions and bound them to the supplied graph.
The resulting program was equivalent to these four rules within the fixture.

.. code-block:: text

   generator_runs = spec_edited
   header_written = generator_runs AND (abi_changed OR NOT restat)
   compile_runs   = source_edited OR (header_written AND depfile_tracks_header)
   link_runs      = left_parent_runs OR right_parent_runs OR output_missing

The rule library grew in two stages. The compiler rule established the use of
OR to combine alternative causes. In the next stage the release fit searched
using the kinds of gates already selected upstream and reused OR with two
compile results and the release artifact state. The gate itself was a supplied
primitive. Reusing it meant binding an established operation to new inputs.
The graph supplied which inputs belonged together.

Ergo read the typed observations through a fitted readout on its frozen final
residual. The adapter computed the rules and wrote each decision into an Ergo
residual before the original Yes/No vocabulary readout. The scheduled
downstream rule consumed the resulting decision. The acquired procedure lived
in the adapter. The original weights served as a reader and output interface.

What transferred
----------------

The balanced two-branch challenge had 16 new build scenarios. The trained
Ergo adapter matched all 16 plans. Keeping the release rule fixed and replacing
the acquired compile decisions with native Ergo's responses reduced the
score to 9 complete plans. That intervention establishes that the retained
compile decisions mattered to the later rule in this system.

I reused the sealed rule library and supplied typed observations on 24 fresh
builds with three new layouts. The graph could contain a chain, two groups
linking in parallel, or a shared compile feeding two intermediate links.
The original fit used one link over two compiles. The audit used the same
release expression at each new link. It matched both the jobs that Ninja ran
and the header timestamp events in all 24 builds. The larger-graph audit
ran the rules directly, so it measures transfer of the rule library through
a supplied graph.

A per-interface table built directly from the same training traces matched
the original challenge and all 24 new builds. Acquisition included all 24
reachable combinations of the five local observation fields. The release
traces contained all eight combinations of its three Boolean inputs. The
new scenarios and graphs tested composition of already covered local
decisions. A direct lookup with the same typed graph achieved identical
coverage in these cases.

I also ran Ninja in dry-run mode before executing each fresh fixture. It
matched the actual job list in 21 of the 24 builds. Its three misses were
revision-only cases where a generator subsequently preserved the header's
timestamp. The learned rules were given the ABI-change field and the
fixture's known generator behavior. The comparison shows the value of that
information for a pre-execution prediction. It leaves the cost of inspecting
an arbitrary generator open.
`Ninja manual on restat <https://ninja-build.org/manual.html#ref_rule>`_

Where the typed interface breaks
--------------------------------

For each new graph, I took a clean case and changed only the compiler recipe
in one copy or removed an object file in another. The adapter received the
same arguments as for the clean case and predicted the same plan. Ninja ran
different jobs in all six copies, and its dry run captured all six changes.
Each pair is a counterexample for the interface itself. Two environments
collapsed into the same input but required different outputs, so no
deterministic learner using that input can be right on both. To resolve the
ambiguity the interface would have to represent the recipe change and object
presence or obtain that information from the tool. The example gives a concrete
limit for functional shaping. A downstream requirement can force a distinction
to be retained at an otherwise valid interface.

Prior work and the novelty claim
--------------------------------

Synthesizing executable procedures from traces is established in program
synthesis. DreamCoder already learns reusable symbolic components and composes
them to solve later tasks. Tool-to-Self also demonstrates a teacher-tool
handoff, in that case by training vision-language models to internalize visual
tool behavior. Build Systems à la Carte discusses early cutoff and build
dependencies as existing build-system mechanisms. The present work combines
these ideas in a bounded Ergo/Ninja case, follows a local rule into a new role,
and uses substitution and paired counterexamples to identify where the
handoff holds.
`Ferreira et al. <https://arxiv.org/abs/2504.14480>`_
`Ellis et al. <https://arxiv.org/abs/2006.08381>`_
`Cui et al. <https://arxiv.org/abs/2611.28564>`_
`Mokhov, Mitchell and Peyton Jones <https://simon.peytonjones.org/assets/pdfs/build-systems-original.pdf>`_

The defensible contribution is a reproducible case study in harness-to-adapter
transfer and a worked example of a testable interface boundary. A stronger
Shaping Gap result would acquire an interface from observations, recover a
reusable operation from the pretrained computation itself, or show an advantage
over compositional lookup at the same trace budget. Each would make a
different advance. The current evidence supports the case study claim.

Reproduce the audit
-------------------

Use the archived intermediate and balanced runs or substitute fresh local
runs. The command writes its plans before invoking Ninja for the new builds.
It checks the frozen source seal and writes both the dry-run and actual job logs.

.. code-block:: sh

   python checkpoints/12-harness-handoff/audit.py \
     --source checkpoints/12-harness-handoff/data/intermediate \
     --challenge checkpoints/12-harness-handoff/data/balanced \
     --ninja /path/to/ninja \
     --out runs/ergo-ninja-audit-new

`Original Ergo evidence <data/EVIDENCE.json>`_
`New graph and paired-case records <data/AUDIT.json>`_
