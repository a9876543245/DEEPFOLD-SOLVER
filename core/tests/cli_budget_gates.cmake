# Budget-gate regressions (review round 2, PR-0R3).
#
# The second Phase-0 review measured three reproducible budget bugs:
#   1. the host HARD gate summed old subtotals while the peak-host model fed
#      only the post-hoc budget_decision diagnostic — a solve could exceed
#      its host budget and still exit 0/success;
#   2. an AUTO GPU→CPU downgrade never rebuilt the footprint — the CPU solve
#      ran gated with cpu_state=0 and reported budget_decision
#      "gpu_oom_likely";
#   3. the VRAM ceiling compared solver STATE only — a dense turn solve
#      measurably exceeded the user's --gpu-memory-mb while reporting "ok".
#
# Each CASE asserts on PARSED JSON VALUES (string(JSON)), not just a
# provenance regex, per the review's test requirements.
#
# Usage: cmake -DEXE=<deepsolver_core> -DCASE=<name> -P cli_budget_gates.cmake

if(NOT EXE OR NOT CASE)
  message(FATAL_ERROR "pass -DEXE=<deepsolver_core path> -DCASE=<case name>")
endif()

set(COMMON --pot 100 --stack 500 --iterations 5 --exploitability 0
    --postsolve none --no-strategy-tree --no-progress)

# ---------------------------------------------------------------------------
if(CASE STREQUAL "host_reject_cpu")
  # 48 MiB host budget is below even the process floor — the peak-host gate
  # must reject BEFORE solving. Pre-fix binaries exit 0 with
  # budget_decision "host_oom_likely" written only as a diagnostic.
  execute_process(
    COMMAND ${EXE} --board AsKd7c --backend cpu --host-memory-mb 48 ${COMMON}
    OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_VARIABLE err)
  if(rc EQUAL 0)
    message(FATAL_ERROR
      "expected hard reject at 48 MiB host budget, got exit 0 "
      "(peak-host model not wired into the hard gate)")
  endif()
  string(FIND "${err}${out}" "peak host RAM" hit)
  if(hit EQUAL -1)
    message(FATAL_ERROR
      "reject fired but not from the peak-host gate. stderr: ${err}")
  endif()
  message(STATUS "host_reject_cpu: peak-host gate rejected as required")

# ---------------------------------------------------------------------------
elseif(CASE STREQUAL "host_reject_gpu")
  # GPU solves still spend host RAM (matchup tables + 2x strategy + CUDA
  # context). A 128 MiB host budget must reject a GPU solve upfront with
  # the "host-side even on a GPU solve" advice.
  execute_process(
    COMMAND ${EXE} --board AsKd7c --backend gpu --host-memory-mb 128 ${COMMON}
    OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_VARIABLE err)
  if(rc EQUAL 0)
    message(FATAL_ERROR
      "expected host reject for GPU solve at 128 MiB, got exit 0")
  endif()
  string(FIND "${err}${out}" "peak host RAM" hit)
  if(hit EQUAL -1)
    message(FATAL_ERROR
      "reject fired but not from the peak-host gate. stderr: ${err}")
  endif()
  message(STATUS "host_reject_gpu: peak-host gate covers GPU solves")

# ---------------------------------------------------------------------------
elseif(CASE STREQUAL "auto_downgrade_refit")
  # AUTO picks GPU for the turn tree at 100 iterations (work = N × iters
  # must clear kGpuAutoMinWork = 150k; at the COMMON 5 iters the heuristic
  # goes straight to CPU and the downgrade path is never exercised); the
  # 20 MiB VRAM budget then forces the downgrade. The FINAL footprint must
  # describe the CPU solve that actually runs: cpu_state > 0,
  # budget_decision "ok" (the GPU shortfall belongs in fallback_reason),
  # backend label CPU. Trailing --iterations overrides COMMON's 5.
  execute_process(
    COMMAND ${EXE} --board AsKd7c2h --backend auto --gpu-memory-mb 20
            ${COMMON} --iterations 100
    OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "AUTO downgrade should still solve; rc=${rc}: ${err}")
  endif()
  string(JSON status GET "${out}" status)
  if(NOT status STREQUAL "success")
    message(FATAL_ERROR "expected status success, got ${status}")
  endif()
  string(JSON backend GET "${out}" backend)
  if(NOT backend MATCHES "^CPU")
    message(FATAL_ERROR "expected CPU backend after downgrade, got ${backend}")
  endif()
  string(JSON cpu_state GET "${out}" resources estimated_cpu_state_bytes)
  if(cpu_state LESS_EQUAL 0)
    message(FATAL_ERROR
      "downgraded CPU solve reports estimated_cpu_state_bytes=${cpu_state} "
      "(footprint not rebuilt after AUTO GPU->CPU)")
  endif()
  string(JSON bd GET "${out}" resources budget_decision)
  if(NOT bd STREQUAL "ok")
    message(FATAL_ERROR
      "budget_decision must describe the FINAL backend; got \"${bd}\" "
      "(gpu_oom_likely belongs in fallback_reason)")
  endif()
  string(JSON fb GET "${out}" resources fallback_reason)
  string(FIND "${fb}" "Auto-downgraded" fbhit)
  if(fbhit EQUAL -1)
    message(FATAL_ERROR "fallback_reason must record the downgrade; got: ${fb}")
  endif()
  message(STATUS "auto_downgrade_refit: footprint rebuilt for the CPU solve")

# ---------------------------------------------------------------------------
elseif(CASE STREQUAL "gpu_device_total_reject")
  # Iso-engaged turn (mono flop + offsuit turn card): the rank-blocker CANNOT
  # activate, so the dense EV/valid upload really happens. 90 MiB sits
  # between the STATE estimate (~41 MiB — the old state-only check passes
  # and the solve then claims 182 MiB of device memory (measured
  # allocated_device_total 190,840,832 B), silently breaching the user's
  # ceiling) and the device TOTAL estimate (183.6 MiB, within 0.9% of
  # measured) — the honest ceiling rejects upfront. NOTE: singleton-iso
  # turns (e.g. AsKd7c2h) skip the dense upload and would make this fixture
  # meaningless — do not swap the board without re-checking iso engagement.
  # --iso fast: iso engagement is the premise, and exact isomorphism keeps a
  # turn board's hands singleton (the rank-blocker then skips the upload).
  execute_process(
    COMMAND ${EXE} --board Ah9h4h2c --backend gpu --gpu-memory-mb 90 --iso fast ${COMMON}
    OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_VARIABLE err)
  if(rc EQUAL 0)
    message(FATAL_ERROR
      "expected device-total reject at 90 MiB VRAM budget, got exit 0 "
      "(ceiling still compares solver state only)")
  endif()
  string(FIND "${err}${out}" "device-total" hit)
  if(hit EQUAL -1)
    message(FATAL_ERROR
      "reject fired but not from the device-total ceiling. stderr: ${err}")
  endif()
  message(STATUS "gpu_device_total_reject: VRAM ceiling gates on device total")

elseif(CASE STREQUAL "singleton_device_estimate")
  # PR-4 TerminalRepresentationPlan: on a singleton-iso board the rank-
  # blocker serves every terminal and NO dense matchup uploads — the
  # device-total estimate must say so. Pre-plan binaries charged the dense
  # upload unconditionally: AsKd7c2h estimated 593 MB device total vs 98 MB
  # measured (6×), which could falsely downgrade AUTO solves under tight
  # VRAM budgets. Honest bound: device_total ≤ 1.5 × state (tree metadata +
  # reserve only on top). Also pins the plan label in the telemetry.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c2h
            --backend gpu --estimate-only
    OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "estimate-only failed rc=${rc}: ${err}")
  endif()
  string(JSON rep GET "${out}" resources terminal_representation)
  if(NOT rep STREQUAL "rank_blocker_only")
    message(FATAL_ERROR
      "expected terminal_representation rank_blocker_only on the singleton "
      "turn, got \"${rep}\"")
  endif()
  string(JSON dev GET "${out}" resources estimated_device_total_bytes)
  string(JSON gstate GET "${out}" resources estimated_gpu_state_bytes)
  math(EXPR bound "(${gstate} * 3) / 2")
  if(dev GREATER ${bound})
    message(FATAL_ERROR
      "device-total estimate ${dev} still prices the dense upload the "
      "rank-blocker skips (state ${gstate}, honest bound ${bound})")
  endif()
  # 2026-09-09 audit: the DENSE upload is still 0 under rank_blocker_only,
  # but the turn's called all-in is a partial-board showdown, so exactly ONE
  # equity table (nc² floats) is uploaded on every plan — the rank blocker
  # cannot settle a hand with a card still to come. The estimate must price
  # that table and nothing else.
  string(JSON gmatch GET "${out}" resources estimated_gpu_matchup_bytes)
  string(JSON eq_tables GET "${out}" resources matchup_equity_tables)
  string(JSON live GET "${out}" resources live_combos)
  if(NOT eq_tables EQUAL 1)
    message(FATAL_ERROR
      "expected exactly one equity table (the turn all-in showdown), got "
      "${eq_tables}")
  endif()
  math(EXPR eq_bytes "${eq_tables} * ${live} * ${live} * 4")
  if(NOT gmatch EQUAL ${eq_bytes})
    message(FATAL_ERROR
      "estimated_gpu_matchup_bytes must equal the equity tables alone "
      "(${eq_bytes}) under rank_blocker_only, got ${gmatch}")
  endif()
  message(STATUS "singleton_device_estimate: plan-aware device estimate OK")

elseif(CASE STREQUAL "postsolve_rb_selfcheck")
  # A4-host inc 1+2: the blocker postsolve must reproduce the dense
  # postsolve numerically. Float summation order differs, so this is a
  # tolerance check, not a bit-exact diff — it is the arbiter for the
  # perspective-sign and payoff conventions of the port. The singleton
  # rainbow flop exercises showdown + both fold types through both BR
  # sweeps (exploitability engages OOP and IP traversers); the EV sweep
  # runs too (default postsolve) so a crash there would fail the run.
  # Increment 2 flipped the default: the PLAN drives the blocker path, so
  # the dense side of this A/B is now the DEEPSOLVER_POSTSOLVE_DENSE=1
  # escape hatch and the blocker side is the plain default.
  # 2026-10-08: float pinned. The dense run's tables change the memory
  # footprint, so under AUTO the two runs could settle on different state
  # precisions — two different solves instead of one solve postsolved twice.
  set(ARGS --pot 100 --stack 500 --board AsKd2c --iterations 60
      --exploitability 0 --backend cpu --no-strategy-tree --no-progress
      --state-precision 32)
  set(ENV{DEEPSOLVER_POSTSOLVE_DENSE} "1")
  execute_process(
    COMMAND ${EXE} ${ARGS}
    OUTPUT_VARIABLE off_out RESULT_VARIABLE off_rc ERROR_VARIABLE off_err)
  unset(ENV{DEEPSOLVER_POSTSOLVE_DENSE})
  if(NOT off_rc EQUAL 0)
    message(FATAL_ERROR "dense postsolve run failed rc=${off_rc}: ${off_err}")
  endif()
  execute_process(
    COMMAND ${EXE} ${ARGS}
    OUTPUT_VARIABLE on_out RESULT_VARIABLE on_rc ERROR_VARIABLE on_err)
  if(NOT on_rc EQUAL 0)
    message(FATAL_ERROR "blocker postsolve run failed rc=${on_rc}: ${on_err}")
  endif()

  string(JSON off_exp GET "${off_out}" exploitability_pct)
  string(JSON on_exp  GET "${on_out}"  exploitability_pct)

  # |on - off| <= 0.05 pct. CMake math() is integer-only, so compare in
  # 1e-4 "micro-pct" units (the JSON prints fixed decimals, no exponents).
  function(to_micro out val)
    string(REGEX MATCH "^([0-9]+)" _ "${val}")
    set(int_part "${CMAKE_MATCH_1}")
    string(REGEX MATCH "\\.([0-9]+)" _ "${val}")
    set(frac "${CMAKE_MATCH_1}0000")
    string(SUBSTRING "${frac}" 0 4 frac)
    math(EXPR u "${int_part} * 10000 + ${frac}")
    set(${out} ${u} PARENT_SCOPE)
  endfunction()
  to_micro(off_u "${off_exp}")
  to_micro(on_u  "${on_exp}")
  math(EXPR diff_u "${on_u} - ${off_u}")
  if(diff_u LESS 0)
    math(EXPR diff_u "0 - ${diff_u}")
  endif()
  if(diff_u GREATER 500)
    message(FATAL_ERROR
      "blocker postsolve diverges from dense: dense=${off_exp} "
      "blocker=${on_exp} (|diff| ${diff_u} micro-pct > 500)")
  endif()
  message(STATUS
    "postsolve_rb_selfcheck: dense=${off_exp} blocker=${on_exp} "
    "(diff ${diff_u} micro-pct <= 500)")

elseif(CASE STREQUAL "host_dense_matchup_skip")
  # A4-host increment 3: on a RankBlockerOnly solve the host must not build
  # the dense nc² EV/valid/category tables at all — nothing reads them, and
  # they are the ~30 GB term on big spots. AsKd7c2h (singleton turn, 49
  # runout tables) priced 535 MB of host matchup tables on v2.4.0 and
  # measured ~1.02 GB peak RSS; after the skip it is 0.12 MB / ~235 MB.
  #
  # The SECOND half of this test is the one that keeps the first honest: the
  # skip is NOT valid whenever a player's range is narrow enough to engage
  # the CPU backends' active-list terminal kernels, which have no blocker
  # route. Such a solve must still report the dense tables as built. A test
  # that only checked the skip would pass just as happily on a build that
  # skipped them unconditionally — and that build reads empty tables.
  #
  # B1b inc 2 moved which fixture can prove that. The old one was the
  # medium_sparse preset — narrow on BOTH sides — and compaction dissolves
  # its premise: dropping the slots neither player holds leaves a space that
  # is 100% dense by construction, so the active-list kernels correctly stop
  # engaging and the tables are correctly skipped. What compaction cannot
  # remove is ASYMMETRY: a player whose range is sparse relative to the
  # UNION of both ranges still engages those kernels. So the guard now runs
  # a wide-IP / 3-combo-OOP solve, and a third case pins the new behaviour
  # (two-sided narrow ⇒ compaction engages ⇒ skip) so a regression that
  # silently stopped compacting would be caught here too.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c2h
            --iterations 5 --exploitability 0 --backend cpu
            --no-strategy-tree --no-progress
    OUTPUT_VARIABLE wide_out RESULT_VARIABLE wide_rc ERROR_VARIABLE wide_err)
  if(NOT wide_rc EQUAL 0)
    message(FATAL_ERROR "wide-range turn solve failed rc=${wide_rc}: ${wide_err}")
  endif()
  string(JSON rep GET "${wide_out}" resources terminal_representation)
  if(NOT rep STREQUAL "rank_blocker_only")
    message(FATAL_ERROR
      "fixture no longer exercises the blocker plan (got \"${rep}\")")
  endif()
  string(JSON dense GET "${wide_out}" resources host_dense_matchup)
  if(dense)
    message(FATAL_ERROR
      "dense host matchup tables were still materialized on a "
      "rank_blocker_only solve (A4-host inc 3 skip did not engage)")
  endif()
  string(JSON mbytes GET "${wide_out}" resources estimated_matchup_bytes)
  # 49 tables × nc² × 9 B is half a gigabyte; the rank tables are ~130 KB.
  # 2026-09-09 audit: the turn all-in showdown adds ONE nc² equity table
  # (built on every plan). Anything above rank tables + that table + 1 MiB
  # means the estimate still prices the dense tables.
  string(JSON eq_tables GET "${wide_out}" resources matchup_equity_tables)
  string(JSON wide_live GET "${wide_out}" resources live_combos)
  if(NOT eq_tables EQUAL 1)
    message(FATAL_ERROR
      "expected exactly one equity table on the turn (its all-in showdown), "
      "got ${eq_tables}")
  endif()
  math(EXPR mbytes_cap "1048576 + ${eq_tables} * ${wide_live} * ${wide_live} * 4")
  if(mbytes GREATER ${mbytes_cap})
    message(FATAL_ERROR
      "estimated_matchup_bytes ${mbytes} still prices dense tables the "
      "solve no longer builds (cap ${mbytes_cap} incl. the equity table)")
  endif()

  # Asymmetric: OOP holds 3 canonical combos, IP holds the full default
  # range. The union is therefore everything IP holds, so compaction cannot
  # engage, OOP stays sparse within it, and the active-list kernels must
  # still force the dense tables.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c2h
            --iterations 5 --exploitability 0 --backend cpu
            --no-strategy-tree --no-progress --oop-range "AA:1"
    OUTPUT_VARIABLE narrow_out RESULT_VARIABLE narrow_rc ERROR_VARIABLE narrow_err)
  if(NOT narrow_rc EQUAL 0)
    message(FATAL_ERROR "asymmetric-range solve failed rc=${narrow_rc}: ${narrow_err}")
  endif()
  string(JSON narrow_rep GET "${narrow_out}" resources terminal_representation)
  string(JSON narrow_dense GET "${narrow_out}" resources host_dense_matchup)
  string(JSON narrow_nc GET "${narrow_out}" resources canonical_combos)
  string(JSON narrow_live GET "${narrow_out}" resources live_combos)
  if(NOT narrow_rep STREQUAL "rank_blocker_only")
    message(FATAL_ERROR
      "asymmetric fixture no longer runs a blocker-plan board (got "
      "\"${narrow_rep}\") - it can no longer prove the guard")
  endif()
  if(NOT narrow_live EQUAL narrow_nc)
    message(FATAL_ERROR
      "asymmetric fixture compacted (${narrow_live} of ${narrow_nc}) - it no "
      "longer holds a player sparse within the union, so it cannot prove "
      "that the active-list kernels still force the dense tables")
  endif()
  if(NOT narrow_dense)
    message(FATAL_ERROR
      "asymmetric-range solve skipped the dense tables, but its active-list "
      "terminal kernels have no blocker route - they would read empty "
      "tables")
  endif()

  # B1b inc 2: narrow on BOTH sides. Compaction must engage, and with it the
  # active-list route retires — the space it would have walked IS the space.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c2h
            --iterations 5 --exploitability 0 --backend cpu
            --no-strategy-tree --no-progress
            --oop-range "AA:1,KK:1,QQ:1,AKs:1" --ip-range "JJ:1,TT:1,99:1,JTs:1"
    OUTPUT_VARIABLE b1b_out RESULT_VARIABLE b1b_rc ERROR_VARIABLE b1b_err)
  if(NOT b1b_rc EQUAL 0)
    message(FATAL_ERROR "two-sided narrow solve failed rc=${b1b_rc}: ${b1b_err}")
  endif()
  # Behaviour first, engagement second: a build that shipped the telemetry but
  # stopped compacting fails with the behavioural message rather than an
  # arithmetic one. (On a pre-B1b binary this case fails earlier still, on the
  # missing live_combos field — also red, just less informative.)
  string(JSON b1b_dense GET "${b1b_out}" resources host_dense_matchup)
  if(b1b_dense)
    message(FATAL_ERROR
      "two-sided narrow solve kept the dense tables: the compacted space is "
      "100% live, so no active-list kernel can engage and nothing reads them")
  endif()
  string(JSON b1b_nc GET "${b1b_out}" resources canonical_combos)
  string(JSON b1b_live GET "${b1b_out}" resources live_combos)
  if(NOT b1b_live LESS b1b_nc)
    message(FATAL_ERROR
      "B1b compaction did not engage on a two-sided narrow range "
      "(live_combos ${b1b_live} of ${b1b_nc})")
  endif()
  message(STATUS
    "host_dense_matchup_skip: wide=skipped (${mbytes} B), asymmetric=kept, "
    "two-sided-narrow=compacted ${b1b_live}/${b1b_nc} and skipped")

elseif(CASE STREQUAL "rainbow_gate_enumerates")
  # A4-host increment 4: the tree builder's runout gate used to charge the
  # DENSE matchup price on every board. On a rainbow flop that is 2303
  # projected leaves × 1176² × 9 B ≈ 28.6 GB, so the gate collapsed the tree
  # at ANY sane budget — even though the solve (rank/fold blockers, inc 3)
  # really needs 6.2 MB of rank tables there. Now the gate prices what
  # precompute will build, and the enumerated tree is decided by the CFR
  # state instead: solver.h's ① check, mirrored here by --estimate-only.
  #
  # Both directions are pinned, because a build that simply never collapses
  # would pass a one-sided test and then OOM:
  #   40 GB budget → enumerates
  #    4 GB budget → still collapses (2026-10-08: 6 GB fits now — the default
  #                  AUTO state precision enumerates it in 16 bits at a
  #                  5.3 GB peak; float would need ~10.5 GB)
  # On v2.4.0 BOTH report the collapsed tree's 216 player nodes.
  #
  # 2026-09-09 audit: the corrected betting tree (stack ownership, raise
  # increments, min-raise) is deeper — the enumerated rainbow flop is now
  # 1,105,818 nodes / 460,058 player nodes, priced at 35.3 GB peak host on
  # the CPU (25.1 GB state + 2× strategy + 50 equity tables). The "big"
  # budget moved from 24 GB to 40 GB accordingly; it is an estimate, nothing
  # is allocated.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c --iterations 200
            --estimate-only --backend cpu --host-memory-mb 40000
    OUTPUT_VARIABLE big_out RESULT_VARIABLE big_rc ERROR_VARIABLE big_err)
  if(NOT big_rc EQUAL 0)
    message(FATAL_ERROR "estimate at 40 GB failed rc=${big_rc}: ${big_err}")
  endif()
  string(JSON big_nodes GET "${big_out}" resources player_nodes)
  if(big_nodes LESS 10000)
    message(FATAL_ERROR
      "rainbow flop still collapses at a 40 GB budget (player_nodes "
      "${big_nodes}) - the builder is still charging the dense matchup "
      "price the blockers never pay")
  endif()

  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c --iterations 200
            --estimate-only --backend cpu --host-memory-mb 4000
    OUTPUT_VARIABLE small_out RESULT_VARIABLE small_rc ERROR_VARIABLE small_err)
  if(NOT small_rc EQUAL 0)
    message(FATAL_ERROR "estimate at 4 GB failed rc=${small_rc}: ${small_err}")
  endif()
  string(JSON small_nodes GET "${small_out}" resources player_nodes)
  if(small_nodes GREATER 10000)
    message(FATAL_ERROR
      "rainbow flop enumerated at a 4 GB budget (player_nodes "
      "${small_nodes}) - it needs ~5.3 GB even in 16 bits, so the state "
      "gate is not holding")
  endif()
  message(STATUS
    "rainbow_gate_enumerates: 40 GB -> ${big_nodes} player nodes, "
    "4 GB -> ${small_nodes}")

elseif(CASE STREQUAL "peak_host_model")
  # Peak-host model recalibration (2026-07-27). Two measured corrections,
  # one assertion each.
  #
  # (a) The fused ev·valid postsolve matrix (tables × nc² × 4 B) is real host
  #     memory precompute builds on every dense-plan solve that will run a
  #     postsolve, and the model never charged it. On AsKsQs that is 211 MB
  #     on top of 503 MB of matchup tables — the whole of that board's -9.6%
  #     under-estimate. v2.4.0 reports ~503 MB here.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKsQs --iso fast --iterations 3
            --exploitability 0 --backend cpu --no-strategy-tree --no-progress
    OUTPUT_VARIABLE dense_out RESULT_VARIABLE dense_rc ERROR_VARIABLE dense_err)
  if(NOT dense_rc EQUAL 0)
    message(FATAL_ERROR "dense-board solve failed rc=${dense_rc}: ${dense_err}")
  endif()
  string(JSON dense_matchup GET "${dense_out}" resources estimated_matchup_bytes)
  # dense tables alone = 446 × 344² × 10 B = 528 MB; + fused = 739 MB.
  if(dense_matchup LESS 629145600)   # 600 MiB
    message(FATAL_ERROR
      "estimated_matchup_bytes ${dense_matchup} does not include the fused "
      "ev/valid postsolve table the solve really builds")
  endif()

  # (b) The finalized strategy is charged 2× on CPU but only ~1.25-1.36× on
  #     GPU (the flat download is released as the nested repack forms). With
  #     the flat 2× the enumerated rainbow priced 8.27 GB and got collapsed
  #     at an 8 GB budget; the honest 1.5× prices 6.96 GB against a 6.19 GB
  #     measured peak, so it must ENUMERATE there.
  #
  #     2026-09-09 audit: the corrected betting tree is 1,105,818 nodes; one
  #     finalized-strategy copy is ~4.8 GB and the GPU peak-host estimate is
  #     17.46 GB (1.5 copies + the probe copy + CUDA host overhead). Under
  #     the old flat 2× it would price ~19.9 GB, so an 18.5 GB budget keeps
  #     the discrimination: enumerate under 1.5×, collapse under 2×. The
  #     device total is 29.8 GB, which a real card's free-VRAM probe would
  #     refuse — pin an explicit VRAM budget so this stays a HOST-model test
  #     (nothing is allocated on an --estimate-only run).
  #
  #     2026-12-24: pinned to the classic kernel, whose model this is: AUTO
  #     takes the street kernel on this flop, which has its own.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c --iterations 200
            --estimate-only --backend gpu --host-memory-mb 18500
            --gpu-memory-mb 40000 --gpu-kernel classic
    OUTPUT_VARIABLE gpu_out RESULT_VARIABLE gpu_rc ERROR_VARIABLE gpu_err)
  if(NOT gpu_rc EQUAL 0)
    message(FATAL_ERROR "gpu estimate failed rc=${gpu_rc}: ${gpu_err}")
  endif()
  string(JSON gpu_nodes GET "${gpu_out}" resources player_nodes)
  if(gpu_nodes LESS 10000)
    message(FATAL_ERROR
      "rainbow flop collapses on GPU at an 18.5 GB budget (player_nodes "
      "${gpu_nodes}) - the host model is still charging a finalized-strategy "
      "copy that a GPU solve never holds")
  endif()
  message(STATUS
    "peak_host_model: matchup ${dense_matchup} B incl. fused, GPU 18.5 GB "
    "budget enumerates ${gpu_nodes} player nodes")

elseif(CASE STREQUAL "gpu_strat_buffer")
  # B1a increment 3: the GPU keeps regrets + strategy_sum and derives the
  # regret-matched / averaged strategy inside each consumer, so a normal solve
  # allocates TWO strat-shaped buffers, not three. Node-LOCKED solves still
  # allocate the third — the lock override is a write into a materialized
  # strategy — so both directions are pinned here; a build that dropped the
  # buffer unconditionally would write locks into a null pointer.
  #
  # Uses allocated_state_bytes (backend truth, not an estimate). On AsKd7c2h
  # the strat term is ~5 MB/buffer against ~62 MB of full-tree buffers:
  # v2.4.0 allocates 91.9 MB, the unlocked solve now takes 76.9 MB.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c2h --iterations 3
            --exploitability 0 --backend gpu --postsolve none
            --no-strategy-tree --no-progress
    OUTPUT_VARIABLE free_out RESULT_VARIABLE free_rc ERROR_VARIABLE free_err)
  if(NOT free_rc EQUAL 0)
    message(FATAL_ERROR "unlocked GPU solve failed rc=${free_rc}: ${free_err}")
  endif()
  string(JSON free_state GET "${free_out}" resources allocated_state_bytes)

  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c2h --iterations 3
            --exploitability 0 --backend gpu --postsolve none
            --no-strategy-tree --no-progress
            --node-locks "[{\"history\":\"\",\"combo\":\"AhKh\",\"strategy\":[1,0,0,0]}]"
    OUTPUT_VARIABLE lock_out RESULT_VARIABLE lock_rc ERROR_VARIABLE lock_err)
  if(NOT lock_rc EQUAL 0)
    message(FATAL_ERROR "locked GPU solve failed rc=${lock_rc}: ${lock_err}")
  endif()
  string(JSON lock_state GET "${lock_out}" resources allocated_state_bytes)

  if(NOT lock_state GREATER free_state)
    message(FATAL_ERROR
      "locked solve (${lock_state} B) does not allocate more device state "
      "than the unlocked one (${free_state} B) - either the unlocked solve "
      "still keeps a current_strategy buffer, or the locked one lost the "
      "buffer its override writes into")
  endif()
  # One strat-shaped buffer is the difference. Anything larger means the two
  # solves differ in more than the strategy buffer and this stopped being a
  # test of increment 3. Since 2026-11-04 the reach buffer is slot-sized too
  # (slots + 2 rows), so the unlocked state holds THREE slot-sized terms
  # (regrets, strategy_sum, reach) plus values: one strat buffer is always
  # under a third of it, two are not (AsKd7c2h: 19.2 MB of 75.1 MB; it was
  # 96.4 MB with two N-row reach buffers, which is what the old /4 assumed).
  math(EXPR delta "${lock_state} - ${free_state}")
  math(EXPR bound "${free_state} / 3")
  if(delta GREATER ${bound})
    message(FATAL_ERROR
      "locked-vs-unlocked device state differs by ${delta} B, more than the "
      "single strat buffer this test is about (state ${free_state} B)")
  endif()
  message(STATUS
    "gpu_strat_buffer: unlocked ${free_state} B, locked ${lock_state} B "
    "(+${delta} B = the materialized strategy)")

# ---------------------------------------------------------------------------
elseif(CASE STREQUAL "gpu_reach_rows")
  # 2026-11-04 (review item 6): GPU reach lives in ONE buffer of slots + 2
  # rows instead of two N-row buffers, which takes 22% off the device total.
  # This enumerated flop (135,996 nodes) needs ~2,568 MiB on the device now
  # and needed ~3,251 MiB before, so a 2,900 MB budget holds it only with the
  # slot-keyed layout: red on c5083ccc / v4.2.1 (the ① gate collapsed it).
  # The real solve must also allocate exactly what the estimate priced
  # (Phase 0 contract), or the gate's verdict above means nothing.
  # 2026-12-24: --gpu-kernel classic, because AUTO would turn to the street
  # kernel when the classic one no longer fits.
  set(r_base --pot 100 --stack 300 --board AsKd7c --flop-sizes 0.75
             --turn-sizes 0.75 --river-sizes 0.75 --iterations 2
             --exploitability 0 --backend gpu --postsolve none
             --no-strategy-tree --no-progress --gpu-kernel classic
             --gpu-memory-mb 2900 --host-memory-mb 40000)
  execute_process(COMMAND ${EXE} ${r_base}
    OUTPUT_VARIABLE r_out RESULT_VARIABLE r_rc ERROR_VARIABLE r_err)
  if(NOT r_rc EQUAL 0)
    message(FATAL_ERROR "GPU solve at 2900 MB failed rc=${r_rc}: ${r_err}")
  endif()
  string(JSON r_approx GET "${r_out}" runout_approximated)
  string(JSON r_nodes GET "${r_out}" resources tree_nodes)
  string(JSON r_alloc GET "${r_out}" resources allocated_state_bytes)
  string(JSON r_est GET "${r_out}" resources estimated_gpu_state_bytes)
  if(r_approx OR NOT r_nodes EQUAL 135996)
    message(FATAL_ERROR
      "AsKd7c at 2900 MB VRAM: runout_approximated=${r_approx} nodes=${r_nodes}, "
      "expected the enumerated 135996-node tree on the GPU (reach rows not "
      "slot-keyed, or the estimator still prices two N-row reach buffers)")
  endif()
  if(NOT r_alloc EQUAL r_est)
    message(FATAL_ERROR
      "GPU state allocated ${r_alloc} B but the estimate priced ${r_est} B - "
      "bytes_for_gpu_state_compact and alloc_solver_state disagree")
  endif()
  message(STATUS
    "gpu_reach_rows: enumerated ${r_nodes} nodes at 2900 MB, state ${r_alloc} B "
    "== estimate")

elseif(CASE STREQUAL "gpu_alloc_rollback")
  # 2026-11-08: a GPU prepare that failed part-way used to keep what it had
  # already allocated: the struct-building helpers (tree, matchup, reach,
  # locks, solver state) only handed their buffers to the backend's rollback
  # once they returned, and upload_vector / alloc_device_zero kept a buffer
  # whose fill failed. The decomposed fallback then ran beside the leak.
  # DEEPSOLVER_GPU_FAIL_ALLOC fails the N-th device allocation (",copy": its
  # fill) and prepare reports what is still held; walk every N until a run
  # no longer hits a fault. Locked, so the lock and current_strategy buffers
  # are among them. Red on a build without the guards (held > 0).
  set(base --board AsKd7c2h --pot 100 --stack 200
           --oop-range AA,KK,AKs,KQs --ip-range QQ,JJ,AQs,KJs
           --turn-sizes 0.5 --river-sizes 0.5 --backend gpu
           --gpu-memory-mb 512 --host-memory-mb 512 --iterations 5
           --exploitability 0 --postsolve none --no-strategy-tree --no-progress
           --decompose-runouts off
           --node-locks "[{\"history\":\"\",\"combo\":\"AcAd\",\"strategy\":[1,0,0]}]")
  foreach(mode "" ",copy")
    set(n 0)
    set(walked FALSE)
    while(NOT walked)
      math(EXPR n "${n} + 1")
      if(n GREATER 200)
        message(FATAL_ERROR "gpu_alloc_rollback: still faulting at allocation 200")
      endif()
      set(ENV{DEEPSOLVER_GPU_FAIL_ALLOC} "${n}${mode}")
      execute_process(COMMAND ${EXE} ${base}
        OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE rc)
      string(REGEX MATCH "still held: (-?[0-9]+)" hit "${err}")
      if(NOT hit)
        if(NOT rc EQUAL 0)
          message(FATAL_ERROR "gpu_alloc_rollback: run ${n}${mode} failed without a fault rc=${rc}: ${err}${out}")
        endif()
        set(walked TRUE)
      else()
        if(NOT CMAKE_MATCH_1 EQUAL 0)
          message(FATAL_ERROR
            "gpu_alloc_rollback: allocation ${n}${mode} failed and ${CMAKE_MATCH_1} "
            "device allocations were still held after prepare's rollback")
        endif()
        if(rc EQUAL 0 OR NOT "${out}${err}" MATCHES "CUDA error")
          message(FATAL_ERROR "gpu_alloc_rollback: allocation ${n}${mode}: the CUDA error did not reach the caller (rc=${rc}): ${out}${err}")
        endif()
      endif()
    endwhile()
    math(EXPR points "${n} - 1")
    if(points LESS 30)
      message(FATAL_ERROR "gpu_alloc_rollback: only ${points} allocation points with mode '${mode}' - the hook is not engaged")
    endif()
    message(STATUS "gpu_alloc_rollback: ${points} allocation points (mode '${mode}'), each rolled back to 0 held")
  endforeach()
  unset(ENV{DEEPSOLVER_GPU_FAIL_ALLOC})

elseif(CASE STREQUAL "peak_host_not_under")
  # The peak-host gate REJECTS solves whose predicted host footprint exceeds
  # the budget. It may be conservative; it must never be materially UNDER, or
  # it waves through solves that then exhaust host RAM.
  #
  # B1b inc 2 broke that property by fixing something else: compaction shrank
  # every nc-scaled term, and the terms that do NOT scale with nc — the flat
  # game tree, the GPU's host-side per-node index tables, and the strategy copy
  # the mid-loop exploitability probe materializes — had been hiding inside the
  # old over-charge. A narrow-range enumerated GPU solve read −17.9%.
  #
  # This runs exactly that shape: real ranges (so compaction engages), a
  # rainbow flop that enumerates, GPU, and the probe ON, then compares the
  # estimate the gate used against the measured peak RSS of the same run.
  # 120 iterations, not 40: the probe cadence means a short run never fires one,
  # and then the estimate's probe charge is compared against a peak that never
  # paid it — the test would pass for the wrong reason (measured at +51% margin
  # while the real regime reads +12%). The engagement assertion below pins it.
  # 2026-12-24: once per GPU kernel (KERNEL), as each has its own model.
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board AsKd7c
            --iterations 120 --backend gpu --gpu-kernel ${KERNEL} --no-progress
            --host-memory-mb 16384
            --oop-range "AA:1,KK:1,QQ:1,JJ:1,TT:1,99:1,88:1,77:1,66:1,55:1,AKs:1,AQs:1,AJs:1,ATs:1,A5s:1,A4s:1,KQs:1,KJs:1,KTs:1,QJs:1,QTs:1,JTs:1,T9s:1,98s:1,AKo:1,AQo:1,AJo:1,KQo:1"
            --ip-range "JJ:1,TT:1,99:1,88:1,77:1,66:1,55:1,44:1,33:1,22:1,AQs:1,AJs:1,ATs:1,A9s:1,A8s:1,KQs:1,KJs:1,KTs:1,QJs:1,QTs:1,JTs:1,J9s:1,T9s:1,98s:1,87s:1,76s:1,AQo:1,AJo:1,KQo:1"
    OUTPUT_VARIABLE ph_out RESULT_VARIABLE ph_rc ERROR_VARIABLE ph_err)
  if(NOT ph_rc EQUAL 0)
    message(FATAL_ERROR "peak-host fixture failed rc=${ph_rc}: ${ph_err}")
  endif()
  string(JSON ph_mode GET "${ph_out}" tree_mode)
  string(JSON ph_nc   GET "${ph_out}" resources canonical_combos)
  string(JSON ph_live GET "${ph_out}" resources live_combos)
  string(JSON ph_est  GET "${ph_out}" resources estimated_peak_host_bytes)
  string(JSON ph_meas GET "${ph_out}" resources measured_peak_rss_bytes)
  # Fixture validity first — every one of these is load-bearing. A collapsed
  # tree, an inert compaction or a missing measurement would each make the
  # comparison below pass without testing anything.
  if(NOT ph_mode STREQUAL "enumerated")
    message(FATAL_ERROR
      "fixture collapsed (tree_mode ${ph_mode}) - the under-estimate needs the "
      "enumerated tree's host terms")
  endif()
  if(NOT ph_live LESS ph_nc)
    message(FATAL_ERROR
      "compaction inert (${ph_live} of ${ph_nc}) - this fixture only exposes "
      "the gap once the nc-scaled over-charge is gone")
  endif()
  if(ph_meas LESS 100000000)
    message(FATAL_ERROR
      "measured peak RSS ${ph_meas} B is implausibly small - telemetry broken?")
  endif()
  # 2026-09-10: GPU probes are device-side (GpuBackend::finalize_for_probe),
  # so the mid-loop probe no longer materializes a host strategy copy and the
  # estimate charges none (Solver::host_probe_copies). Pin that: host RSS must
  # stay flat across the iterations. A host copy sneaking back in would show up
  # here as a jump of a whole strategy-sized allocation.
  string(JSON ph_prep GET "${ph_out}" resources measured_rss_after_prepare_bytes)
  string(JSON ph_iter GET "${ph_out}" resources measured_rss_after_iterations_bytes)
  math(EXPR ph_prep_x15 "(${ph_prep} * 3) / 2")
  if(ph_iter GREATER ph_prep_x15)
    message(FATAL_ERROR
      "host RSS grew during the GPU iterations (after prepare ${ph_prep} B, "
      "after iterations ${ph_iter} B) - the exploitability probe is copying "
      "the strategy to the host again, which the estimate does not charge")
  endif()
  if(ph_est LESS ph_meas)
    math(EXPR ph_short "(${ph_meas} - ${ph_est}) / 1048576")
    message(FATAL_ERROR
      "peak-host estimate is UNDER measured by ${ph_short} MiB "
      "(est ${ph_est} B vs measured ${ph_meas} B). The host gate must never "
      "under-charge - it exists to reject solves that do not fit.")
  endif()
  math(EXPR ph_margin "(${ph_est} - ${ph_meas}) * 100 / ${ph_meas}")
  message(STATUS
    "peak_host_not_under (${KERNEL}): enumerated, live ${ph_live}/${ph_nc}, "
    "estimate +${ph_margin}% over measured peak RSS")

elseif(CASE STREQUAL "cpu_strat_buffer")
  # The CPU port of B1a increment 3. LevelizedCpuBackend derives the
  # regret-matched strategy inside each consumer instead of keeping a third
  # strat-shaped array, so a default solve allocates TWO, not three. Two cases
  # still keep it, and both are pinned here because dropping the buffer
  # unconditionally is silently wrong in each:
  #
  #   - node locks: the override is a WRITE into a materialized row;
  #   - the STANDARD dcfr schedule: it enables compute_strategy()'s block
  #     specialization, which writes only the ACTIVE lanes, while
  #     kEnableBlockTraversal is false so the dense consumers still read the
  #     rest. Only a persistent buffer holds those lanes.
  #
  # Every assertion is on allocated_state_bytes (backend truth) and its
  # estimate. Equality is the real subject: the Phase 0 contract says the CPU
  # state estimate EQUALS the allocation, so Solver::cpu_materializes_strategy()
  # must predict the backend's decision, not bound it.
  #
  # Red on v2.7.0: there the default solve allocates three arrays too, so
  # standard == default and the GREATER check below fails.
  # 2026-09-11: pinned to the level sweeps. The depth-first traversal (the
  # default now) drops the three N x nc flats as well, which would swamp the
  # one-buffer delta this test isolates; the DFS-vs-level delta is pinned
  # separately below.
  set(csb_base --pot 100 --stack 500 --board AsKd7c2h --iterations 3
               --exploitability 0 --backend cpu --postsolve none
               --no-strategy-tree --no-progress)
  set(csb_common ${csb_base} --cpu-traversal level)

  execute_process(
    COMMAND ${EXE} ${csb_common}
    OUTPUT_VARIABLE derived_out RESULT_VARIABLE derived_rc
    ERROR_VARIABLE derived_err)
  if(NOT derived_rc EQUAL 0)
    message(FATAL_ERROR "default CPU solve failed rc=${derived_rc}: ${derived_err}")
  endif()
  string(JSON derived_state GET "${derived_out}" resources allocated_state_bytes)
  string(JSON derived_est   GET "${derived_out}" resources estimated_cpu_state_bytes)

  execute_process(
    COMMAND ${EXE} ${csb_common} --dcfr-schedule standard
    OUTPUT_VARIABLE std_out RESULT_VARIABLE std_rc ERROR_VARIABLE std_err)
  if(NOT std_rc EQUAL 0)
    message(FATAL_ERROR "STANDARD-schedule solve failed rc=${std_rc}: ${std_err}")
  endif()
  string(JSON std_state GET "${std_out}" resources allocated_state_bytes)
  string(JSON std_est   GET "${std_out}" resources estimated_cpu_state_bytes)

  execute_process(
    COMMAND ${EXE} ${csb_common}
            --node-locks "[{\"history\":\"\",\"combo\":\"AhKh\",\"strategy\":[1,0,0,0]}]"
    OUTPUT_VARIABLE lock_out RESULT_VARIABLE lock_rc ERROR_VARIABLE lock_err)
  if(NOT lock_rc EQUAL 0)
    message(FATAL_ERROR "locked CPU solve failed rc=${lock_rc}: ${lock_err}")
  endif()
  string(JSON lock_state GET "${lock_out}" resources allocated_state_bytes)
  string(JSON lock_est   GET "${lock_out}" resources estimated_cpu_state_bytes)

  if(NOT std_state GREATER derived_state)
    message(FATAL_ERROR
      "STANDARD-schedule solve (${std_state} B) does not allocate more CPU "
      "state than the default one (${derived_state} B) - the default solve is "
      "still keeping a current_strategy buffer it no longer reads")
  endif()
  if(NOT lock_state GREATER derived_state)
    message(FATAL_ERROR
      "node-locked solve (${lock_state} B) does not allocate more CPU state "
      "than the unlocked one (${derived_state} B) - the lock override has no "
      "materialized row to write into")
  endif()
  # One strat-shaped array is the whole difference. Anything larger means these
  # solves differ in more than the strategy buffer and this stopped testing it.
  math(EXPR csb_delta "${std_state} - ${derived_state}")
  math(EXPR csb_bound "${derived_state} / 4")
  if(csb_delta GREATER ${csb_bound})
    message(FATAL_ERROR
      "STANDARD-vs-default CPU state differs by ${csb_delta} B, more than the "
      "single strat buffer this test is about (state ${derived_state} B)")
  endif()
  # The contract: estimate == allocation, in BOTH regimes.
  if(NOT derived_est EQUAL derived_state)
    message(FATAL_ERROR
      "derived-path CPU state estimate ${derived_est} B != allocation "
      "${derived_state} B - cpu_materializes_strategy() disagrees with the "
      "backend")
  endif()
  if(NOT std_est EQUAL std_state)
    message(FATAL_ERROR
      "STANDARD-path CPU state estimate ${std_est} B != allocation "
      "${std_state} B")
  endif()
  if(NOT lock_est EQUAL lock_state)
    message(FATAL_ERROR
      "locked-path CPU state estimate ${lock_est} B != allocation "
      "${lock_state} B")
  endif()
  message(STATUS
    "cpu_strat_buffer: derived ${derived_state} B, standard ${std_state} B, "
    "locked ${lock_state} B (+${csb_delta} B = the materialized strategy); "
    "estimate == allocation in all three")

  # 2026-09-11 CPU B3: the default (depth-first) solve keeps reach / value
  # rows on per-thread stacks, so against the level sweeps it must allocate
  # EXACTLY the three N x lane_stride(nc) float flats less — and its estimate
  # must still equal its allocation (Solver::cpu_uses_level_flats()).
  execute_process(
    COMMAND ${EXE} ${csb_base} --cpu-traversal dfs
    OUTPUT_VARIABLE dfs_out RESULT_VARIABLE dfs_rc ERROR_VARIABLE dfs_err)
  if(NOT dfs_rc EQUAL 0)
    message(FATAL_ERROR "DFS CPU solve failed rc=${dfs_rc}: ${dfs_err}")
  endif()
  string(JSON dfs_state GET "${dfs_out}" resources allocated_state_bytes)
  string(JSON dfs_est   GET "${dfs_out}" resources estimated_cpu_state_bytes)
  string(JSON dfs_nodes GET "${dfs_out}" timing tree_nodes)
  string(JSON dfs_live  GET "${dfs_out}" resources live_combos)
  math(EXPR dfs_stride "((${dfs_live} + 7) / 8) * 8")
  math(EXPR dfs_flats "3 * ${dfs_nodes} * ${dfs_stride} * 4")
  math(EXPR dfs_delta "${derived_state} - ${dfs_state}")
  if(NOT dfs_delta EQUAL dfs_flats)
    message(FATAL_ERROR
      "level-vs-DFS CPU state differs by ${dfs_delta} B, expected exactly the "
      "three level-sweep flats (${dfs_flats} B = 3 x ${dfs_nodes} nodes x "
      "${dfs_stride} lanes x 4)")
  endif()
  if(NOT dfs_est EQUAL dfs_state)
    message(FATAL_ERROR
      "DFS-path CPU state estimate ${dfs_est} B != allocation ${dfs_state} B - "
      "cpu_uses_level_flats() disagrees with the backend")
  endif()
  message(STATUS
    "cpu_strat_buffer: dfs ${dfs_state} B = level ${derived_state} B - "
    "${dfs_flats} B of flats; estimate == allocation")

elseif(CASE STREQUAL "gpu_iso_terminal_selfcheck")
  # 2026-09-11: on SignedCount (iso, zero-rake) boards the GPU settles the
  # full-board showdowns with signed_count_showdown_gemm_kernel and the folds
  # with iso_fold_terminal_kernel instead of terminal_level_kernel's per-
  # terminal nc^2 stream (4.6x, then 1.5x, on the 3M-node Td9d6h anchor).
  # DEEPSOLVER_RB_SELFCHECK runs the dense kernel next to the production pass
  # on the same reach and reports the max divergence per traverser; only FP
  # summation order may differ. Two-tone TURN board (three diamonds + a heart:
  # clubs and spades are interchangeable, so the plan is SignedCount) with
  # one bet size per street: it enumerates the 44 rivers, so its showdowns
  # are full-board (a collapsed flop would settle them all on the equity
  # table and never route here). The routing line proves both kernels
  # actually engaged.
  set(ENV{DEEPSOLVER_RB_SELFCHECK} "1")
  set(ENV{DEEPSOLVER_GPU_TERMINAL_STATS} "1")
  execute_process(
    COMMAND ${EXE} --pot 100 --stack 500 --board Td9d6d2h --iso fast
            --flop-sizes 0.5 --turn-sizes 0.5 --river-sizes 0.5
            --iterations 1 --exploitability 0 --backend gpu --postsolve none
            --no-strategy-tree --no-progress --host-memory-mb 16384
    OUTPUT_VARIABLE sc_out RESULT_VARIABLE sc_rc ERROR_VARIABLE sc_err)
  unset(ENV{DEEPSOLVER_RB_SELFCHECK})
  unset(ENV{DEEPSOLVER_GPU_TERMINAL_STATS})
  if(NOT sc_rc EQUAL 0)
    message(FATAL_ERROR "GPU iso self-check run failed rc=${sc_rc}: ${sc_err}")
  endif()
  string(REGEX MATCH "plan=([a-z_]+)" _ "${sc_err}")
  if(NOT CMAKE_MATCH_1 STREQUAL "signed_count")
    message(FATAL_ERROR
      "fixture is not a SignedCount board (plan '${CMAKE_MATCH_1}') - the "
      "two-tone zero-rake flop must route through the signed-count plan")
  endif()
  string(REGEX MATCH "signed_count_gemm=([0-9]+)" _ "${sc_err}")
  set(sc_n "${CMAKE_MATCH_1}")
  string(REGEX MATCH "rb_folds=([0-9]+)" _ "${sc_err}")
  set(fold_n "${CMAKE_MATCH_1}")
  string(REGEX MATCH "plain=([0-9]+)" _ "${sc_err}")
  set(plain_n "${CMAKE_MATCH_1}")
  if(NOT sc_n GREATER 0 OR NOT fold_n GREATER 0 OR NOT plain_n EQUAL 0)
    message(FATAL_ERROR
      "routing did not engage the new kernels (signed_count_gemm=${sc_n} "
      "folds=${fold_n} plain=${plain_n}); stderr: ${sc_err}")
  endif()
  string(REGEX MATCHALL "max_abs_diff_rel=([0-9.e+-]+)" diffs "${sc_err}")
  list(LENGTH diffs n_diffs)
  if(NOT n_diffs EQUAL 2)
    message(FATAL_ERROR
      "expected one self-check line per traverser, found ${n_diffs}: ${sc_err}")
  endif()
  foreach(d IN LISTS diffs)
    string(REGEX REPLACE "max_abs_diff_rel=" "" dv "${d}")
    # Relative to the dense value (floored at one chip). FP summation order
    # measured 7e-6 on this fixture (nc 686, |v| up to 79k) and 6e-7 on the
    # 3M-node anchor; a structural bug is O(1).
    if(dv GREATER 0.0001)
      message(FATAL_ERROR
        "GPU production terminal pass diverges from the dense kernel: "
        "max_abs_diff_rel=${dv} (bound 1e-4); stderr: ${sc_err}")
    endif()
  endforeach()
  message(STATUS
    "gpu_iso_terminal_selfcheck: signed_count_gemm=${sc_n} folds=${fold_n} "
    "plain=${plain_n}; ${diffs}")

elseif(CASE STREQUAL "state_q16")
  # 2026-10-08: 16-bit CFR state (--state-precision). A rainbow flop whose
  # state dominates its footprint (rank-blocker tables, 136k nodes): float
  # peaks ~1.6 GB, 16 bits ~1.06 GB, so a 1300 MB budget fits only 16 bits.
  #   - AUTO there enumerates in 16 bits (preview and solve agree), the state
  #     estimate equals the allocation, and that allocation is exactly half
  #     the float one plus two float scales per node;
  #   - --state-precision 32 at the same budget collapses the runouts;
  #   - AUTO with room keeps float (a solve that fits is unchanged);
  #   - 16 bits where only float runs (node locks, the level sweeps) is an
  #     error, not a silent fall back.
  set(q_base --pot 100 --stack 300 --board AsKd7c --flop-sizes 0.75
             --turn-sizes 0.75 --river-sizes 0.75 --iterations 2
             --exploitability 0 --backend cpu --postsolve none
             --no-strategy-tree --no-progress)

  execute_process(COMMAND ${EXE} ${q_base} --host-memory-mb 1300 --estimate-only
    OUTPUT_VARIABLE pre_out RESULT_VARIABLE pre_rc ERROR_VARIABLE pre_err)
  if(NOT pre_rc EQUAL 0)
    message(FATAL_ERROR "AUTO estimate failed rc=${pre_rc}: ${pre_err}")
  endif()
  string(JSON pre_prec GET "${pre_out}" resources state_precision)
  string(JSON pre_approx GET "${pre_out}" resources runout_approximated)
  if(NOT pre_prec STREQUAL "int16" OR pre_approx)
    message(FATAL_ERROR
      "AUTO preview at 1300 MB: state_precision=${pre_prec} "
      "runout_approximated=${pre_approx}, expected int16 / false")
  endif()

  execute_process(COMMAND ${EXE} ${q_base} --host-memory-mb 1300
    OUTPUT_VARIABLE q_out RESULT_VARIABLE q_rc ERROR_VARIABLE q_err)
  if(NOT q_rc EQUAL 0)
    message(FATAL_ERROR "AUTO solve at 1300 MB failed rc=${q_rc}: ${q_err}")
  endif()
  string(JSON q_prec GET "${q_out}" resources state_precision)
  string(JSON q_approx GET "${q_out}" runout_approximated)
  string(JSON q_state GET "${q_out}" resources allocated_state_bytes)
  string(JSON q_est GET "${q_out}" resources estimated_cpu_state_bytes)
  string(JSON q_nodes GET "${q_out}" timing tree_nodes)
  if(NOT q_prec STREQUAL "int16" OR q_approx)
    message(FATAL_ERROR
      "AUTO solve at 1300 MB: state_precision=${q_prec} "
      "runout_approximated=${q_approx}, expected int16 / false")
  endif()
  if(NOT q_est EQUAL q_state)
    message(FATAL_ERROR
      "16-bit CPU state estimate ${q_est} B != allocation ${q_state} B")
  endif()

  execute_process(COMMAND ${EXE} ${q_base} --host-memory-mb 1300 --state-precision 32
    OUTPUT_VARIABLE f_out RESULT_VARIABLE f_rc ERROR_VARIABLE f_err)
  if(NOT f_rc EQUAL 0)
    message(FATAL_ERROR "float solve at 1300 MB failed rc=${f_rc}: ${f_err}")
  endif()
  string(JSON f_approx GET "${f_out}" runout_approximated)
  if(NOT f_approx)
    message(FATAL_ERROR
      "--state-precision 32 at 1300 MB enumerated - the budget no longer "
      "separates the two precisions, so this test stopped testing AUTO")
  endif()

  execute_process(COMMAND ${EXE} ${q_base} --host-memory-mb 40000
    OUTPUT_VARIABLE w_out RESULT_VARIABLE w_rc ERROR_VARIABLE w_err)
  if(NOT w_rc EQUAL 0)
    message(FATAL_ERROR "AUTO solve at 40 GB failed rc=${w_rc}: ${w_err}")
  endif()
  string(JSON w_prec GET "${w_out}" resources state_precision)
  string(JSON w_state GET "${w_out}" resources allocated_state_bytes)
  if(NOT w_prec STREQUAL "f32")
    message(FATAL_ERROR "AUTO with room chose ${w_prec}, expected f32")
  endif()
  math(EXPR q_expect "${w_state} / 2 + ${q_nodes} * 8")
  if(NOT q_state EQUAL q_expect)
    message(FATAL_ERROR
      "16-bit state ${q_state} B != half the float state + 8 B/node "
      "(${w_state} / 2 + ${q_nodes} x 8 = ${q_expect} B)")
  endif()

  execute_process(COMMAND ${EXE} ${q_base} --host-memory-mb 40000 --state-precision 16
            --node-locks "[{\"history\":\"\",\"combo\":\"AhKh\",\"strategy\":[1,0,0]}]"
    OUTPUT_VARIABLE l_out RESULT_VARIABLE l_rc ERROR_VARIABLE l_err)
  if(l_rc EQUAL 0 OR NOT "${l_out}${l_err}" MATCHES "--state-precision 16 needs")
    message(FATAL_ERROR
      "--state-precision 16 with node locks did not refuse: rc=${l_rc} ${l_err}")
  endif()
  execute_process(COMMAND ${EXE} ${q_base} --host-memory-mb 40000 --state-precision 16
            --cpu-traversal level
    OUTPUT_VARIABLE v_out RESULT_VARIABLE v_rc ERROR_VARIABLE v_err)
  if(v_rc EQUAL 0 OR NOT "${v_out}${v_err}" MATCHES "--state-precision 16 needs")
    message(FATAL_ERROR
      "--state-precision 16 on the level sweeps did not refuse: rc=${v_rc} ${v_err}")
  endif()
  message(STATUS
    "state_q16: AUTO at 1300 MB -> int16 (${q_state} B = ${w_state} / 2 + "
    "${q_nodes} x 8), float collapses there, AUTO at 40 GB -> f32; "
    "16 bits refused with locks and on the level sweeps")

# ---------------------------------------------------------------------------
elseif(CASE STREQUAL "auto_routes_exact_cpu")
  # 2026-10-15: --backend auto picks the GPU by work (136k nodes x 2
  # iterations clears kGpuAutoMinWork). When the enumerated flop does not fit
  # the 200 MB VRAM budget but fits the host, AUTO solves it exactly on the
  # CPU (float, or 16 bits when only they fit) instead of collapsing its
  # runouts; it collapses only when neither fits, and keeps the GPU when the
  # tree fits there. The preview must predict the same backend and tree.
  # Red on v4.2.0: the 200 MB budget collapsed the tree.
  set(a_base --pot 100 --stack 300 --board AsKd7c --flop-sizes 0.75
             --turn-sizes 0.75 --river-sizes 0.75 --iterations 2
             --exploitability 0 --backend auto --postsolve none
             --no-strategy-tree --no-progress)

  foreach(arm "40000;f32" "1300;int16")
    list(GET arm 0 host_mb)
    list(GET arm 1 want_prec)
    execute_process(COMMAND ${EXE} ${a_base} --gpu-memory-mb 200 --host-memory-mb ${host_mb}
      OUTPUT_VARIABLE r_out RESULT_VARIABLE r_rc ERROR_VARIABLE r_err)
    if(NOT r_rc EQUAL 0)
      message(FATAL_ERROR "AUTO at 200 MB VRAM / ${host_mb} MB host failed rc=${r_rc}: ${r_err}")
    endif()
    string(JSON r_backend GET "${r_out}" backend)
    string(JSON r_approx GET "${r_out}" runout_approximated)
    string(JSON r_prec GET "${r_out}" resources state_precision)
    string(JSON r_fb GET "${r_out}" resources fallback_reason)
    if(NOT r_backend MATCHES "^CPU" OR r_approx OR NOT r_prec STREQUAL want_prec)
      message(FATAL_ERROR
        "AUTO at 200 MB VRAM / ${host_mb} MB host: backend=${r_backend} "
        "runout_approximated=${r_approx} state_precision=${r_prec}, "
        "expected CPU / false / ${want_prec}")
    endif()
    string(FIND "${r_fb}" "exactly on the CPU" r_hit)
    if(r_hit EQUAL -1)
      message(FATAL_ERROR "fallback_reason must say why AUTO chose the CPU; got: ${r_fb}")
    endif()

    execute_process(COMMAND ${EXE} ${a_base} --gpu-memory-mb 200 --host-memory-mb ${host_mb}
              --estimate-only
      OUTPUT_VARIABLE e_out RESULT_VARIABLE e_rc ERROR_VARIABLE e_err)
    if(NOT e_rc EQUAL 0)
      message(FATAL_ERROR "AUTO preview at ${host_mb} MB failed rc=${e_rc}: ${e_err}")
    endif()
    string(JSON e_backend GET "${e_out}" resources backend_for_estimate)
    string(JSON e_approx GET "${e_out}" resources runout_approximated)
    string(JSON e_prec GET "${e_out}" resources state_precision)
    if(NOT e_backend MATCHES "^CPU" OR e_approx OR NOT e_prec STREQUAL want_prec)
      message(FATAL_ERROR
        "AUTO preview at 200 MB VRAM / ${host_mb} MB host: backend=${e_backend} "
        "runout_approximated=${e_approx} state_precision=${e_prec}, "
        "expected CPU / false / ${want_prec} like the solve")
    endif()
  endforeach()

  execute_process(COMMAND ${EXE} ${a_base} --gpu-memory-mb 200 --host-memory-mb 900
    OUTPUT_VARIABLE c_out RESULT_VARIABLE c_rc ERROR_VARIABLE c_err)
  if(NOT c_rc EQUAL 0)
    message(FATAL_ERROR "AUTO with neither fitting failed rc=${c_rc}: ${c_err}")
  endif()
  string(JSON c_approx GET "${c_out}" runout_approximated)
  if(NOT c_approx)
    message(FATAL_ERROR "AUTO at 200 MB VRAM / 900 MB host enumerated; expected a collapse")
  endif()

  execute_process(COMMAND ${EXE} ${a_base} --gpu-memory-mb 20000 --host-memory-mb 40000
    OUTPUT_VARIABLE g_out RESULT_VARIABLE g_rc ERROR_VARIABLE g_err)
  if(NOT g_rc EQUAL 0)
    message(FATAL_ERROR "AUTO with VRAM to spare failed rc=${g_rc}: ${g_err}")
  endif()
  string(JSON g_backend GET "${g_out}" backend)
  string(JSON g_approx GET "${g_out}" runout_approximated)
  if(NOT g_backend MATCHES "^CUDA" OR g_approx)
    message(FATAL_ERROR
      "AUTO with VRAM to spare: backend=${g_backend} runout_approximated=${g_approx}, "
      "expected the GPU and the enumerated tree")
  endif()
  message(STATUS
    "auto_routes_exact_cpu: 200 MB VRAM -> exact CPU solve (f32 at 40 GB, "
    "int16 at 1300 MB, preview agrees), collapse at 900 MB, GPU at 20 GB")

else()
  message(FATAL_ERROR "unknown CASE: ${CASE}")
endif()
