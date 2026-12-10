(* Text and JSON output. JSON is written by hand so the tool needs only the standard library. *)

open Checks

let json_string s =
  let b = Buffer.create (String.length s + 2) in
  Buffer.add_char b '"';
  String.iter
    (function
      | '"' -> Buffer.add_string b "\\\"" | '\\' -> Buffer.add_string b "\\\\"
      | '\n' -> Buffer.add_string b "\\n"
      | c when Char.code c < 0x20 -> Buffer.add_string b (Printf.sprintf "\\u%04x" (Char.code c))
      | c -> Buffer.add_char b c)
    s;
  Buffer.add_char b '"';
  Buffer.contents b

let status r = if errors r <> [] then "FAIL" else if warnings r <> [] then "WARN" else "PASS"

let to_json r =
  let finding f =
    Printf.sprintf "{\"level\":%s,\"check\":%s,\"message\":%s}"
      (json_string (match f.level with Error -> "error" | Warning -> "warning" | Info -> "info")) (json_string f.check) (json_string f.message)
  in
  let hdr =
    match r.header with
    | None -> "null"
    | Some h ->
      Printf.sprintf "{\"signals\":%d,\"records\":%d,\"record_duration_s\":%g,\"start\":%s}"
        (Array.length h.Edf.signals) h.n_records h.record_duration (json_string (h.start_date ^ " " ^ h.start_time))
  in
  Printf.sprintf "{\"file\":%s,\"status\":%s,\"duration_s\":%g,\"header\":%s,\"findings\":[%s]}"
    (json_string r.file) (json_string (status r)) r.duration_s hdr (String.concat "," (List.map finding r.findings))

let hms s =
  let s = int_of_float s in
  Printf.sprintf "%d:%02d:%02d" (s / 3600) (s / 60 mod 60) (s mod 60)

let to_text ~verbose r =
  let b = Buffer.create 256 in
  let mark = match status r with "PASS" -> "ok  " | "WARN" -> "warn" | _ -> "FAIL" in
  let info =
    match r.header with
    | Some h -> Printf.sprintf "%d ch, %s" (Array.length h.Edf.signals) (hms r.duration_s)
    | None -> "unreadable"
  in
  Buffer.add_string b (Printf.sprintf "[%s] %s  (%s)\n" mark r.file info);
  List.iter
    (fun f ->
       if f.level = Error || verbose then
         Buffer.add_string b (Printf.sprintf "       %s %-13s %s\n" (match f.level with Error -> "x" | Warning -> "!" | Info -> "i") f.check f.message))
    r.findings;
  Buffer.contents b
