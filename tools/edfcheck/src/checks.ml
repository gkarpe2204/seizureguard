(* Validation rules. Each finding is an error (the file must not be used) or a warning. *)

type level = Error | Warning | Info
type finding = { level : level; check : string; message : string }

type config = {
  required : string list;        (* channels the pipeline needs, in order *)
  expected_rate : float;         (* Hz *)
  max_flat_s : float;            (* longest allowed run of identical samples *)
  max_clip_fraction : float;     (* share of samples allowed at the digital limits *)
  scan_signal : bool;            (* read data records for quality checks *)
}

(* The 18-channel bipolar montage used by SeizureGuard (CHB-MIT naming). *)
let seizureguard_montage =
  [ "FP1-F7"; "F7-T7"; "T7-P7"; "P7-O1"; "FP1-F3"; "F3-C3"; "C3-P3"; "P3-O1"; "FP2-F4"; "F4-C4";
    "C4-P4"; "P4-O2"; "FP2-F8"; "F8-T8"; "T8-P8"; "P8-O2"; "FZ-CZ"; "CZ-PZ" ]

let default_config =
  { required = seizureguard_montage; expected_rate = 256.0; max_flat_s = 5.0;
    max_clip_fraction = 0.01; scan_signal = true }

type channel_stats = { mutable clipped : int; mutable total : int; mutable run : int;
                       mutable longest_run : int; mutable last : int }

type report = {
  file : string;
  header : Edf.header option;
  duration_s : float;
  findings : finding list;
}

let err check message = { level = Error; check; message }
let warn check message = { level = Warning; check; message }
let info check message = { level = Info; check; message }

let find_index p arr =
  let rec go i = if i >= Array.length arr then None else if p arr.(i) then Some i else go (i + 1) in
  go 0

let header_checks (h : Edf.header) ~file_size =
  let open Edf in
  let ns = Array.length h.signals in
  let fs = ref [] in
  let add f = fs := f :: !fs in
  if h.version <> "0" then add (warn "version" (Printf.sprintf "version field is %S, expected \"0\"" h.version));
  if h.header_bytes <> 256 * (ns + 1) then
    add (err "header size" (Printf.sprintf "header says %d bytes, expected %d for %d signals" h.header_bytes (256 * (ns + 1)) ns));
  if h.n_records <= 0 then add (err "records" (Printf.sprintf "number of data records is %d" h.n_records));
  if h.record_duration <= 0.0 then add (err "record duration" (Printf.sprintf "record duration is %g s" h.record_duration));
  let expected = h.header_bytes + (h.n_records * record_bytes h) in
  if file_size < expected then
    add (err "file size" (Printf.sprintf "file is truncated: %d bytes, header implies %d (%.1f records missing)"
                            file_size expected (float_of_int (expected - file_size) /. float_of_int (max 1 (record_bytes h)))))
  else if file_size > expected then
    add (warn "file size" (Printf.sprintf "%d extra bytes after the last data record" (file_size - expected)));
  Array.iter
    (fun s ->
       if s.phys_max <= s.phys_min || s.dig_max <= s.dig_min then
         add (err "calibration" (Printf.sprintf "%s has an invalid physical or digital range" s.label)))
    h.signals;
  List.rev !fs

let montage_checks cfg (h : Edf.header) =
  let fs = ref [] in
  let add f = fs := f :: !fs in
  let missing = List.filter (fun c -> find_index (fun s -> String.uppercase_ascii s.Edf.label = c) h.signals = None) cfg.required in
  if missing <> [] then
    add (err "montage" (Printf.sprintf "missing %d of %d required channels: %s" (List.length missing)
                          (List.length cfg.required) (String.concat ", " missing)));
  List.iter
    (fun c ->
       match find_index (fun s -> String.uppercase_ascii s.Edf.label = c) h.signals with
       | None -> ()
       | Some i ->
         let r = Edf.sample_rate h h.signals.(i) in
         if Float.abs (r -. cfg.expected_rate) > 1e-6 then
           add (err "sample rate" (Printf.sprintf "%s is sampled at %g Hz, expected %g Hz" c r cfg.expected_rate)))
    cfg.required;
  let seen = Hashtbl.create 32 in
  Array.iter
    (fun s ->
       let l = String.uppercase_ascii s.Edf.label in
       if l <> "-" && l <> "" then begin
         if Hashtbl.mem seen l then add (info "duplicate" (Printf.sprintf "channel %s appears more than once; the first is used" s.Edf.label));
         Hashtbl.replace seen l ()
       end)
    h.signals;
  List.rev !fs

let signal_checks cfg ic (h : Edf.header) =
  let idx = List.filter_map (fun c -> find_index (fun s -> String.uppercase_ascii s.Edf.label = c) h.signals) cfg.required in
  let stats = Hashtbl.create 32 in
  List.iter (fun i -> if not (Hashtbl.mem stats i) then
                Hashtbl.add stats i { clipped = 0; total = 0; run = 0; longest_run = 0; last = min_int }) idx;
  Edf.iter_samples ic h (fun i v ->
      match Hashtbl.find_opt stats i with
      | None -> ()
      | Some st ->
        let s = h.signals.(i) in
        st.total <- st.total + 1;
        if v <= s.dig_min || v >= s.dig_max then st.clipped <- st.clipped + 1;
        if v = st.last then st.run <- st.run + 1 else st.run <- 1;
        if st.run > st.longest_run then st.longest_run <- st.run;
        st.last <- v);
  let fs = ref [] in
  Hashtbl.iter
    (fun i st ->
       let s = h.signals.(i) in
       let rate = Edf.sample_rate h s in
       let flat_s = float_of_int st.longest_run /. rate in
       let clip = if st.total = 0 then 0.0 else float_of_int st.clipped /. float_of_int st.total in
       if flat_s > cfg.max_flat_s then
         fs := warn "flat signal" (Printf.sprintf "%s is flat for %.1f s (lead off or disconnected?)" s.label flat_s) :: !fs;
       if clip > cfg.max_clip_fraction then
         fs := warn "clipping" (Printf.sprintf "%s: %.2f%% of samples at the amplifier limits" s.label (100. *. clip)) :: !fs)
    stats;
  List.sort compare !fs

let validate ?(cfg = default_config) path =
  match open_in_bin path with
  | exception Sys_error e -> { file = path; header = None; duration_s = 0.; findings = [ err "open" e ] }
  | ic ->
    Fun.protect ~finally:(fun () -> close_in_noerr ic) (fun () ->
        let file_size = in_channel_length ic in
        match Edf.read_header ic with
        | exception Edf.Bad_header m -> { file = path; header = None; duration_s = 0.; findings = [ err "header" m ] }
        | h ->
          let base = header_checks h ~file_size @ montage_checks cfg h in
          let fatal = List.exists (fun f -> f.level = Error && f.check <> "montage" && f.check <> "sample rate") base in
          let quality = if cfg.scan_signal && not fatal then signal_checks cfg ic h else [] in
          { file = path; header = Some h; duration_s = float_of_int h.n_records *. h.record_duration;
            findings = base @ quality })

let errors r = List.filter (fun f -> f.level = Error) r.findings
let warnings r = List.filter (fun f -> f.level = Warning) r.findings
