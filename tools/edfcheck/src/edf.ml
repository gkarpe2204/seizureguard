(* Reading the European Data Format (EDF) header and data records.

   Layout: a 256-byte fixed header, then 256 bytes per signal (fields stored column by column),
   then data records of little-endian signed 16-bit samples, signal after signal. *)

type signal = {
  label : string;
  phys_dim : string;
  phys_min : float;
  phys_max : float;
  dig_min : int;
  dig_max : int;
  samples_per_record : int;
}

type header = {
  version : string;
  patient : string;
  start_date : string;
  start_time : string;
  header_bytes : int;
  n_records : int;
  record_duration : float;   (* seconds *)
  signals : signal array;
}

exception Bad_header of string

let field s off len = String.trim (String.sub s off len)

let to_int name s =
  match int_of_string_opt s with Some v -> v | None -> raise (Bad_header (name ^ ": not an integer: " ^ s))

let to_float name s =
  match float_of_string_opt s with Some v -> v | None -> raise (Bad_header (name ^ ": not a number: " ^ s))

let read_header ic =
  let fixed = try really_input_string ic 256 with End_of_file -> raise (Bad_header "file shorter than 256 bytes") in
  let ns = to_int "number of signals" (field fixed 252 4) in
  if ns <= 0 || ns > 512 then raise (Bad_header (Printf.sprintf "implausible number of signals: %d" ns));
  let block = try really_input_string ic (256 * ns) with End_of_file -> raise (Bad_header "signal headers truncated") in
  (* Each per-signal field is stored for all signals before the next field starts. *)
  let col = ref 0 in
  let column width =
    let base = !col in
    col := !col + (width * ns);
    Array.init ns (fun i -> field block (base + (i * width)) width)
  in
  let labels = column 16 in
  let _transducer = column 80 in
  let dims = column 8 in
  let pmin = column 8 and pmax = column 8 in
  let dmin = column 8 and dmax = column 8 in
  let _prefilter = column 80 in
  let spr = column 8 in
  let signals =
    Array.init ns (fun i ->
        { label = labels.(i); phys_dim = dims.(i);
          phys_min = to_float "physical minimum" pmin.(i); phys_max = to_float "physical maximum" pmax.(i);
          dig_min = to_int "digital minimum" dmin.(i); dig_max = to_int "digital maximum" dmax.(i);
          samples_per_record = to_int "samples per record" spr.(i) })
  in
  { version = field fixed 0 8; patient = field fixed 8 80; start_date = field fixed 168 8;
    start_time = field fixed 176 8; header_bytes = to_int "header bytes" (field fixed 184 8);
    n_records = to_int "number of data records" (field fixed 236 8);
    record_duration = to_float "record duration" (field fixed 244 8); signals }

let sample_rate h s = float_of_int s.samples_per_record /. h.record_duration

let record_bytes h = 2 * Array.fold_left (fun acc s -> acc + s.samples_per_record) 0 h.signals

(* Decode one little-endian signed 16-bit sample from a record buffer. *)
let sample buf pos =
  let v = Char.code (Bytes.get buf pos) lor (Char.code (Bytes.get buf (pos + 1)) lsl 8) in
  if v >= 32768 then v - 65536 else v

(* Call [f signal_index sample] for every sample of every record, reading one record at a time. *)
let iter_samples ic h f =
  seek_in ic h.header_bytes;
  let rb = record_bytes h in
  let buf = Bytes.create rb in
  let rec loop r =
    if r < h.n_records then
      match really_input ic buf 0 rb with
      | () ->
        let pos = ref 0 in
        Array.iteri
          (fun i s ->
             for _ = 1 to s.samples_per_record do
               f i (sample buf !pos);
               pos := !pos + 2
             done)
          h.signals;
        loop (r + 1)
      | exception End_of_file -> ()
  in
  loop 0
