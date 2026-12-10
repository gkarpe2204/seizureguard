(* Builds small synthetic EDF files and checks that each problem is reported. *)

open Edfcheck

let pad n s = let s = if String.length s > n then String.sub s 0 n else s in s ^ String.make (n - String.length s) ' '

(* Write an EDF with the given labels; [spr] samples per 1 s record; [gen ch t] gives each sample. *)
let write_edf ?(spr = 256) ?(records = 10) ?(truncate = 0) path labels gen =
  let ns = List.length labels in
  let b = Buffer.create 4096 in
  let add n s = Buffer.add_string b (pad n s) in
  add 8 "0"; add 80 "test patient"; add 80 "test recording"; add 8 "01.01.26"; add 8 "00.00.00";
  add 8 (string_of_int (256 * (ns + 1))); add 44 ""; add 8 (string_of_int records); add 8 "1"; add 4 (string_of_int ns);
  let each n f = List.iter (fun l -> add n (f l)) labels in
  each 16 Fun.id; each 80 (fun _ -> ""); each 8 (fun _ -> "uV"); each 8 (fun _ -> "-3200"); each 8 (fun _ -> "3200");
  each 8 (fun _ -> "-32768"); each 8 (fun _ -> "32767"); each 80 (fun _ -> ""); each 8 (fun _ -> string_of_int spr);
  each 32 (fun _ -> "");
  for r = 0 to records - 1 do
    List.iteri
      (fun ch _ ->
         for k = 0 to spr - 1 do
           let v = gen ch ((r * spr) + k) land 0xFFFF in
           Buffer.add_char b (Char.chr (v land 0xFF)); Buffer.add_char b (Char.chr (v lsr 8))
         done)
      labels
  done;
  let data = Buffer.contents b in
  let oc = open_out_bin path in
  output_string oc (String.sub data 0 (String.length data - truncate));
  close_out oc

let montage = Checks.seizureguard_montage
let noise ch t = ((t * 7919) + (ch * 104729)) mod 401 - 200

let tmp name = Filename.concat (Filename.get_temp_dir_name ()) ("edfcheck_" ^ name ^ ".edf")
let has check r = List.exists (fun f -> f.Checks.check = check) r.Checks.findings
let failures = ref 0
let expect name cond = if cond then Printf.printf "ok   %s\n" name else (incr failures; Printf.printf "FAIL %s\n" name)

let () =
  let f = tmp "good" in
  write_edf f montage noise;
  let r = Checks.validate f in
  expect "valid file passes" (Checks.errors r = [] && Checks.warnings r = []);
  expect "duration read from header" (r.Checks.duration_s = 10.0);

  let f = tmp "truncated" in
  write_edf ~truncate:1000 f montage noise;
  expect "truncated file is an error" (has "file size" (Checks.validate f) && Checks.errors (Checks.validate f) <> []);

  let f = tmp "missing" in
  write_edf f (List.filter (fun c -> c <> "CZ-PZ") montage) noise;
  expect "missing channel is an error" (has "montage" (Checks.validate f));

  let f = tmp "flat" in
  write_edf f montage (fun ch t -> if ch = 3 then 0 else noise ch t);
  expect "flat lead is a warning" (has "flat signal" (Checks.validate f) && Checks.errors (Checks.validate f) = []);

  let f = tmp "clipped" in
  write_edf f montage (fun ch t -> if ch = 5 && t mod 10 = 0 then 32767 else noise ch t);
  expect "clipping is a warning" (has "clipping" (Checks.validate f));

  let f = tmp "rate" in
  write_edf ~spr:128 f montage noise;
  expect "wrong sample rate is an error" (has "sample rate" (Checks.validate f));

  let f = tmp "duplicate" in
  write_edf f (montage @ [ "T8-P8" ]) noise;
  let r = Checks.validate f in
  expect "duplicate channel is info only" (has "duplicate" r && Checks.errors r = [] && Checks.warnings r = []);

  let f = tmp "garbage" in
  let oc = open_out_bin f in output_string oc "not an edf"; close_out oc;
  expect "garbage file is an error" (has "header" (Checks.validate f));

  expect "missing file is an error" (has "open" (Checks.validate "/nonexistent/file.edf"));
  if !failures > 0 then exit 1
