# Penny Royal release checklist

Use this checklist on the release's existing GitHub Project item. Mark each
item complete with a short result or link. Identify reused checks by source
and date; discuss exceptions rather than silently skipping them. This is a
maintainer checklist, separate from the public release announcement.

An explicitly accepted reuse or exception satisfies the relevant item when
its scope and date are recorded. This checklist does not reopen completed
qualification or reverse John's decision to reuse the 27B checks for 3.0.

## Validation

Validate the currently maintained profile(s); as of 3.2 that is Flash-Next
native NEXTN MTP. Coverage is proportionate to the behaviour a change actually
affects: a reclassification or label-only change to a deprecated profile (27B,
both DFlash2 paths) does not trigger a full legacy requalification — carry its
last dated qualification forward and re-run only if this release changes that
profile's launch path.

- [ ] Maintained profile (Flash-Next native NEXTN MTP): full reasoning, tool, long-context and media suites completed.
- [ ] Maintained profile: prefill/decode speed and time to first token recorded.
- [ ] Maintained profile: cache restore checked, including correct answers and actual cache reuse.
- [ ] Proportionate coverage for behaviour this release changes; a deprecated profile is re-run only when its launch path changed, otherwise its prior dated result is referenced, not reopened.
- [ ] New fixes have focused regression checks and completed review.
- [ ] Results identify the tested source, model and settings. Reused results remain dated; failures are resolved or explicitly discussed.

## Setup and packaging

- [ ] Beta configurator updated for every accepted user-facing change, including defaults, supported combinations and generated startup settings. Record the checked revision on the release item.
- [ ] Every new user setting appears where needed: native instructions, host container startup files, environment examples and configurator.
- [ ] Configurator saves, reloads and passes settings to the launched process.
- [ ] Defaults agree across native launchers, container startup files and generated configurations; 3.2 selects the native-MTP Flash-Next profile with FR-Spec by default, sizes the KV pool automatically, keeps the tiered width policy as the public default on the native-MTP recipes without a new public optimization toggle, and deprecates the 27B and DFlash2 profiles (their fixed-width routing and FlashInfer verification stay in the recipes, but they take no new tuning).
- [ ] The narrowed GPU build is integrated: RTX PRO 6000 Blackwell inference at TP1/TP2, with Ampere/Ada retained for sidecar image processing. Record actual image identity and size; do not invent a size reduction.
- [ ] Fresh-install and upgrade instructions fetch the correct files, including setup updates made after a runtime release.
- [ ] Version references, image defaults and compatibility hashes are updated.
- [ ] Update the user-visible Penny Royal version for the release. Before publication, verify its actual output in both the native release environment and built candidate container; record the commands or endpoints and output on the release item. Identify any upstream SGLang package version separately.
- [ ] Capture the native dependency baseline before the expensive container build: from the actual qualified native release environment, record the interpreter path, source and date, the Python version, and every installed package version, direct and transitive, with exact build identifiers and immutable source identity for locally built packages. A post-build `pip freeze` alone does not satisfy this gate.
- [ ] Pin every shared runtime dependency to its qualified baseline version so the image build installs that version instead of freshly selecting from broad requirements. Deliberate upgrades are accepted and validated natively first, then refresh the baseline and pins before the release build.
- [ ] Identify native-only development tools and container-only build or platform packages separately, with exact versions for container additions, and do not install native-only development tools into the image. Separating them is not permission to silently waive runtime parity.
- [ ] Local diagnostics remain off in the published defaults and are not exposed as a public setup option.

## README and documentation

- [ ] Configuration reference completed after release scope and defaults are agreed: all supported settings and overrides, defaults and recommendations for each profile, where to set them, interactions, and restart/cache effects (see [CONFIGURATION.md](CONFIGURATION.md)). Record the checked revision on the release item.
- [ ] Update the [README](README.md#documentation), `llms.txt`, release notes and machine-readable release JSON together. Follow their links to the current setup and download instructions, including the native and Docker upgrade paths.
- [ ] Check [limitations](LIMITATIONS.md), [memory and persistence](MEMORY-AND-PERSISTENCE.md), [backends](BACKENDS.md) and affected specialist guides against the actual launchers. Check defaults, supported checkpoints, cache locations, units, and what a restart reuses.
- [ ] Separate [community reports](COMMUNITY-RESULTS.md) from [release measurements](RESULTS.md). Label the tested version, hardware, topology and settings. Keep prior measurements with their original conditions. Record the checked revision on the release item.
- [ ] Human-readable wording; no defensive qualification boilerplate. In public copy, call the model’s original FP8 expert scales “default scales” and the losslessly compressed representation “packed scales.”
- [ ] Search terms, descriptive headings and canonical links preserved.
- [ ] Current results shown for the maintained profile; deprecated-profile and earlier results linked as dated history.
- [ ] Penny Royal name, approved logo assets and light/dark presentation are consistent.
- [ ] Native SGLang mean/peak measurements follow `RESULTS.md`; client wall-time rates stay separately labelled.
- [ ] README, setup-guide links and section anchors checked.
- [ ] Release notes follow the agreed format: problem, technical fix, user effect, credits and update instructions.
- [ ] Named platform fixes, such as WSL2, are explicitly mentioned.

## Board, issues and pull requests

- [ ] Board matches what shipped, what remains and what was deferred.
- [ ] Review related issues for replies or closure, and carry out the agreed actions.
- [ ] Every release change has an associated PR. Before submission, each maintainer-submitted PR covers one functional item with its related tests and documentation; record any explicitly approved exception on the release item.
- [ ] Every included PR has a disposition: merged, incorporated with changes, or deferred.
- [ ] Accepted contributor work goes through its original PR wherever possible. Necessary corrections are made there before merge.
- [ ] Release acknowledgements name direct Penny Royal contributors and community interaction; source notices and upstream lineage stay in their existing records.
- [ ] Contributor authorship and credit are preserved. Any adaptation has an agreed explanation and disposition for the original PR.
- [ ] Issue replies link to the actual fix or release.

## Publication

For substantial changes to the loader, GPU build stack, dependencies or
Dockerfile, build the candidate locally from the exact source and recipe first.
Verify package parity and run generation and tool calls on the maintained
profile on the target hardware. Then build that source and recipe in GitHub
Actions and verify the hosted image and digest before publication. For minor
packaging changes, build and smoke-test the candidate image. Record any agreed
exception and its scope and date on the release item. Reuse accepted runtime
qualification and promote the verified digest without rebuilding.

- [ ] Compare the candidate image’s installed versions against the approved native inventory and pins. Missing, extra or mismatched runtime dependencies block publication. Document any differences confined to development, build or platform packages. Record the baseline identity, pin file revision and parity result on the release item.
- [ ] Verify the hosted image by digest on the target hardware. Record the source revision, registry digest, version banner and smoke results. For startup-cache changes check both first use and reuse on the same writable mount.
- [ ] Complete the documentation and configurator checks above. Obtain John’s approval for the final notes and publication.
- [ ] Merge the reviewed source through the original PRs. Compare the release tree with the verified image source and account for any differences before tagging.
- [ ] Use the [container workflow](.github/workflows/pennyroyal-container.yml) with `promote_digest` and `image_tag` to promote the verified digest. Check that the build step was skipped and the version tag resolves to that digest.
- [ ] Tag the approved source and publish the notes. Never move a published tag.
- [ ] Publishing a GitHub release also triggers the container workflow. If the verified image has already been promoted, cancel the duplicate release-triggered build for that tag and confirm the public digest again.
- [ ] Verify the public README, release body, image reference and versioned downloads.

## Return to everyday use

Restore the agreed service after each validation window. Complete the checkout and cleanup steps once the release is published.

- [ ] Bring the normal native checkout to published main and install from it using stable paths. Check the launcher, virtual environment and live worker paths for candidate dependencies. Publication alone does not restart the service.
- [ ] Publish with stall diagnostics off — the public default — and keep any loaded local diagnostic profile as a separate operator preference (it may be on), not a public default and not baked into the published settings.
- [ ] When the operator does relaunch, confirm API readiness and the operator's chosen diagnostic state for that launch; a launcher flag alone is insufficient.
- [ ] Retire completed local release worktrees, candidate environments and temporary build artifacts after checking live references and uncommitted work. Preserve ongoing investigations and deliberate qualification results; name any cleanup still pending.
- [ ] Report publication/build status and any remaining work.
