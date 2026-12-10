(* edfcheck: validate EEG recordings (EDF) before they enter the SeizureGuard pipeline.

   Exit codes: 0 all files usable (warnings allowed), 1 at least one file failed, 2 bad usage. *)

open Edfcheck

let usage =
  "edfcheck [options] FILE.edf ...\n\
   Checks EDF header integrity, file size, the 18-channel SeizureGuard montage, sample rates,\n\
   calibration ranges, flat (disconnected) leads and amplifier clipping.\n\nOptions:"

let () =
  let json = ref false and verbose = ref false and quick = ref false in
  let rate = ref Checks.default_config.expected_rate in
  let max_flat = ref Checks.default_config.max_flat_s in
  let files = ref [] in
  let spec =
    [ ("--json", Arg.Set json, " Print one JSON object per file (JSON Lines)");
      ("-v", Arg.Set verbose, " Show warnings as well as errors");
      ("--quick", Arg.Set quick, " Header and montage checks only (skip reading the signal)");
      ("--rate", Arg.Set_float rate, "HZ Expected sample rate (default 256)");
      ("--max-flat", Arg.Set_float max_flat, "SEC Longest allowed flat segment (default 5)") ]
  in
  Arg.parse (Arg.align spec) (fun f -> files := f :: !files) usage;
  if !files = [] then (Arg.usage (Arg.align spec) usage; exit 2);
  let cfg = { Checks.default_config with expected_rate = !rate; max_flat_s = !max_flat; scan_signal = not !quick } in
  let reports = List.rev_map (fun f -> Checks.validate ~cfg f) !files in
  List.iter (fun r -> print_string (if !json then Report.to_json r ^ "\n" else Report.to_text ~verbose:!verbose r)) reports;
  let failed = List.length (List.filter (fun r -> Checks.errors r <> []) reports) in
  let warned = List.length (List.filter (fun r -> Checks.errors r = [] && Checks.warnings r <> []) reports) in
  let hours = List.fold_left (fun a r -> a +. r.Checks.duration_s) 0. reports /. 3600. in
  if not !json then
    Printf.printf "\n%d files, %.1f h of EEG: %d passed, %d with warnings, %d failed\n"
      (List.length reports) hours (List.length reports - failed - warned) warned failed;
  exit (if failed > 0 then 1 else 0)
